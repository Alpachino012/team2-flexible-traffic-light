"""Tokenisation (cached on disk), datasets and length-bucketed batching for the transformer models."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from ..eval.hierarchy import TASKS


def special_tokens(tokenizer) -> tuple[list[int], list[int]]:
    """([CLS], [SEP]) for BERT/DeBERTa, (<s>, </s>) for RoBERTa, read from the tokenizer itself."""
    ids = tokenizer("", add_special_tokens=True)["input_ids"]
    if len(ids) < 2:
        raise ValueError(f"unexpected special-token layout for empty input: {ids}")
    return ids[:1], ids[1:]


def encode_texts(texts, tokenizer, max_len: int, truncation: str = "head_tail", head_tokens: int = 128,
                 batch_size: int = 2000) -> list[np.ndarray]:
    """Tokenise without truncation, then cut long narratives.

    head      : keep the first max_len tokens.
    head_tail : keep the first `head_tokens` and the last (budget - head_tokens) tokens; the
                opening usually names the product and the end states what the consumer wants.
    """
    prefix, suffix = special_tokens(tokenizer)
    budget = max_len - len(prefix) - len(suffix)
    if truncation == "head_tail" and not 0 < head_tokens < budget:
        raise ValueError(f"head_tokens must be in (0, {budget})")
    out: list[np.ndarray] = []
    texts = list(texts)
    for s in range(0, len(texts), batch_size):
        for ids in tokenizer(texts[s:s + batch_size], add_special_tokens=False, truncation=False)["input_ids"]:
            if len(ids) > budget:
                ids = ids[:head_tokens] + ids[len(ids) - (budget - head_tokens):] if truncation == "head_tail" \
                    else ids[:budget]
            out.append(np.asarray(prefix + ids + suffix, dtype=np.int32))
    return out


def _text_hash(texts) -> str:
    h = hashlib.sha1()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def cached_encode(df: pd.DataFrame, tokenizer, tok_cfg: dict, cache_path: Path | None, log=None) -> list[np.ndarray]:
    """Token ids for df['text'], cached as a flat array + offsets. The cache is keyed on the
    exact texts, so re-running the data pipeline invalidates it automatically."""
    texts = df["text"].tolist()
    digest = _text_hash(texts)
    if cache_path is not None and cache_path.exists():
        z = np.load(cache_path)
        if str(z["text_sha1"]) == digest:
            flat, off = z["ids"], z["offsets"]
            return [flat[off[i]:off[i + 1]] for i in range(len(off) - 1)]
        if log:
            log.info("token cache %s is stale, re-encoding", cache_path.name)
    seqs = encode_texts(texts, tokenizer, tok_cfg["max_len"], tok_cfg["truncation"], tok_cfg["head_tokens"])
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        off = np.zeros(len(seqs) + 1, dtype=np.int64)
        off[1:] = np.cumsum([len(s) for s in seqs])
        tmp = cache_path.with_name(cache_path.stem + ".tmp.npz")
        np.savez(tmp, ids=np.concatenate(seqs), offsets=off, text_sha1=np.array(digest))
        os.replace(tmp, cache_path)
        if log:
            log.info("wrote token cache %s (%d sequences)", cache_path.name, len(seqs))
    return seqs


class EncodedDataset(Dataset):
    def __init__(self, seqs: list[np.ndarray], df: pd.DataFrame | None = None):
        self.seqs = seqs
        self.lengths = np.array([len(s) for s in seqs], dtype=np.int64)
        self.labels = {t: df[f"{t}_id"].to_numpy(np.int64) for t in TASKS} if df is not None else None

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, i: int) -> int:
        return i  # the collator gathers tokens and labels by index


class Collator:
    """Pads a batch to its own longest sequence (rounded up to a multiple of 8)."""

    def __init__(self, ds: EncodedDataset, pad_id: int):
        self.ds, self.pad_id = ds, pad_id

    def __call__(self, idx: list[int]) -> dict:
        seqs = [self.ds.seqs[i] for i in idx]
        L = max(len(s) for s in seqs)
        L = -(-L // 8) * 8
        ids = np.full((len(seqs), L), self.pad_id, dtype=np.int64)
        mask = np.zeros((len(seqs), L), dtype=np.int64)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = s
            mask[r, :len(s)] = 1
        batch = {"idx": torch.as_tensor(idx), "input_ids": torch.from_numpy(ids), "attention_mask": torch.from_numpy(mask)}
        if self.ds.labels is not None:
            for t, y in self.ds.labels.items():
                batch[t] = torch.from_numpy(y[idx])
        return batch


class BucketBatchSampler(Sampler):
    """Random batches of similar length: shuffle, cut into chunks of `bucket_mult` batches, sort
    each chunk by length, batch it, shuffle the batches. Deterministic given (seed, epoch), so a
    resumed run can skip exactly the batches it already trained on."""

    def __init__(self, lengths: np.ndarray, batch_size: int, seed: int, bucket_mult: int = 50):
        self.lengths, self.batch_size, self.seed, self.bucket_mult = lengths, batch_size, seed, bucket_mult
        self.epoch, self.skip = 0, 0

    def set_epoch(self, epoch: int, skip: int = 0) -> None:
        self.epoch, self.skip = epoch, skip

    def _batches(self) -> list[np.ndarray]:
        rng = np.random.default_rng(self.seed * 1000 + self.epoch)
        idx = rng.permutation(len(self.lengths))
        chunk = self.batch_size * self.bucket_mult
        batches = []
        for s in range(0, len(idx), chunk):
            c = idx[s:s + chunk]
            c = c[np.argsort(-self.lengths[c], kind="stable")]
            batches += [c[j:j + self.batch_size] for j in range(0, len(c), self.batch_size)]
        return [batches[k] for k in rng.permutation(len(batches))]

    def __iter__(self):
        for b in self._batches()[self.skip:]:
            yield b.tolist()

    def __len__(self) -> int:
        return -(-len(self.lengths) // self.batch_size) - self.skip


def eval_batches(lengths: np.ndarray, batch_size: int) -> list[list[int]]:
    """Longest first, so the first batch shows peak memory; outputs are re-ordered by index."""
    order = np.argsort(-lengths, kind="stable")
    return [order[s:s + batch_size].tolist() for s in range(0, len(order), batch_size)]
