"""Compact fine-tuning loop for experiments that train many short models (E9 active learning,
the periodic-retraining study). Same model, loss, optimiser and learning-rate schedule as
src.models.train, but no mid-epoch checkpointing: each call is short and is simply re-run if a
job stops."""
from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import BucketBatchSampler, Collator, EncodedDataset
from .model import ComplaintClassifier, param_groups


def subset(ds: EncodedDataset, idx: np.ndarray) -> EncodedDataset:
    out = EncodedDataset.__new__(EncodedDataset)
    out.seqs = [ds.seqs[i] for i in idx]
    out.lengths = ds.lengths[idx]
    out.labels = {t: y[idx] for t, y in ds.labels.items()} if ds.labels is not None else None
    return out


def concat(parts: list[EncodedDataset]) -> EncodedDataset:
    out = EncodedDataset.__new__(EncodedDataset)
    out.seqs = [s for p in parts for s in p.seqs]
    out.lengths = np.concatenate([p.lengths for p in parts])
    out.labels = {t: np.concatenate([p.labels[t] for p in parts]) for t in parts[0].labels}
    return out


def make_optimizer(model: torch.nn.Module, oc: dict, total_steps: int, device):
    opt = torch.optim.AdamW(param_groups(model, oc), fused=device.type == "cuda")
    warmup = int(oc["warmup_ratio"] * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(1, warmup) if s < warmup else max(0.0, (total_steps - s) / max(1, total_steps - warmup)))
    return opt, sched


def fit(model: ComplaintClassifier, ds: EncodedDataset, cfg: dict, device, bf16: bool, pad_id: int, *,
        epochs: int, seed: int, min_steps: int = 0, log=None) -> dict:
    """Train `model` in place on `ds`. `min_steps` raises the epoch count for small datasets."""
    oc, lc, rt = cfg["optim"], cfg["loss"], cfg["runtime"]
    ga, bs = oc["grad_accum"], oc["batch_size"]
    steps_per_epoch = math.ceil(math.ceil(len(ds) / bs) / ga)
    if min_steps:
        epochs = max(epochs, math.ceil(min_steps / steps_per_epoch))
    total = steps_per_epoch * epochs
    opt, sched = make_optimizer(model, oc, total, device)
    sampler = BucketBatchSampler(ds.lengths, bs, seed)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=Collator(ds, pad_id),
                        num_workers=0 if os.name == "nt" else rt["num_workers"], pin_memory=device.type == "cuda")
    t0, losses = time.time(), []
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        n_micro = len(sampler)
        model.train()
        opt.zero_grad(set_to_none=True)
        run_loss, n_rows = 0.0, 0
        for m, b in enumerate(loader, 1):
            ids = b["input_ids"].to(device, non_blocking=True)
            am = b["attention_mask"].to(device, non_blocking=True)
            y = {t: b[t].to(device, non_blocking=True) for t in b if t in ("product", "issue", "subissue")}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                out = model(ids, am)
            loss, _ = model.compute_loss(out, y, lc, {})
            (loss / ga).backward()
            run_loss += loss.item() * len(ids)
            n_rows += len(ids)
            if m % ga and m != n_micro:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), oc["max_grad_norm"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        losses.append(run_loss / max(1, n_rows))
        if log:
            log.info("  epoch %d/%d: loss %.4f (%d rows, %.0fs)", epoch + 1, epochs, losses[-1], len(ds),
                     time.time() - t0)
    model.eval()
    return {"epochs": epochs, "steps": total, "loss_by_epoch": [round(x, 4) for x in losses],
            "seconds": round(time.time() - t0, 1)}
