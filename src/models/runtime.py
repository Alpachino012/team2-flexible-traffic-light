"""Load a trained run and run inference: shared by predict, explain, active learning, retraining
and the dashboard."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..eval.hierarchy import TASKS, Hierarchy
from ..utils import load_json, resolve
from .data import Collator, EncodedDataset, cached_encode, eval_batches
from .model import ComplaintClassifier


def run_config(run: str) -> dict:
    """Resolved training config of a run (runs/<run>/config.json)."""
    return load_json(resolve("runs") / run / "config.json")["config"]


def checkpoint_path(cfg: dict, run: str):
    return resolve(cfg["paths"]["ckpt_dir"]) / run / "best_model.pt"


def trained_tasks(cfg: dict) -> list[str]:
    return [t for t in TASKS if float(cfg["loss"]["weights"].get(t) or 0) > 0]


def device_and_bf16(cfg: dict | None = None) -> tuple[torch.device, bool]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    want = True if cfg is None else bool(cfg["runtime"]["bf16"])
    return device, want and device.type == "cuda" and torch.cuda.is_bf16_supported()


def build_model(cfg: dict, label_maps: dict, device, state_dict_path=None) -> ComplaintClassifier:
    n_classes = {t: len(label_maps[t]) for t in TASKS}
    model = ComplaintClassifier(cfg["model"], n_classes, trained_tasks(cfg), Hierarchy(label_maps))
    if state_dict_path is not None:
        state = torch.load(state_dict_path, map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.float() for k, v in state.items()})
    return model.to(device)


def load_tokenizer(cfg: dict):
    from transformers import AutoTokenizer
    mc = cfg["model"]
    return AutoTokenizer.from_pretrained(mc.get("tokenizer") or mc["name"])


def token_cache(cfg: dict, set_name: str, smoke: bool):
    if smoke:
        return None
    mc, tc = cfg["model"], cfg["tokens"]
    slug = (mc.get("tokenizer") or mc["name"]).replace("/", "__")
    tag = f"L{tc['max_len']}_{tc['truncation']}{tc['head_tokens'] if tc['truncation'] == 'head_tail' else ''}"
    return resolve(cfg["paths"]["token_cache_dir"]) / f"{slug}_{set_name}_{tag}.npz"


def encode_df(df, tok, cfg: dict, cache_path=None, log=None) -> EncodedDataset:
    return EncodedDataset(cached_encode(df, tok, cfg["tokens"], cache_path, log), df)


def output_sizes(model: ComplaintClassifier) -> dict[str, int]:
    sizes = {t: model.n_classes[t] for t in model.tasks}
    if model.mode == "hierarchical":
        sizes.update(pair=len(model.pair_p), triple=len(model.trip_s))
    return sizes


def _logp(out: dict, key: str) -> torch.Tensor:
    return out["logp"][key] if key in out["logp"] else out["joint_logp"][key]


@torch.no_grad()
def infer(model: ComplaintClassifier, ds: EncodedDataset, pad_id: int, device, bf16: bool, batch_size: int = 64,
          mc_passes: int = 0, embeddings: bool = False, seed: int = 0, num_workers: int = 0) -> dict[str, np.ndarray]:
    """Deterministic pass (dropout off):  probs_<key>, lse_<head>, optional emb (float16).
    MC dropout (dropout on, `mc_passes` stochastic passes): mc_probs_<key> = mean probabilities and
    mc_ent_<key> = mean per-pass entropy, so mutual information = H(mean) - mc_ent."""
    n, sizes = len(ds), output_sizes(model)
    res = {f"probs_{k}": np.zeros((n, c), np.float32) for k, c in sizes.items()}
    lse_keys = list(model.tasks) if model.mode == "flat" else ["product"]
    res.update({f"lse_{t}": np.zeros(n, np.float32) for t in lse_keys if t in model.tasks})
    if embeddings:
        res["emb"] = np.zeros((n, model.encoder.config.hidden_size), np.float16)
    if mc_passes:
        res.update({f"mc_probs_{k}": np.zeros((n, c), np.float32) for k, c in sizes.items()})
        res.update({f"mc_ent_{k}": np.zeros(n, np.float32) for k in sizes if k != "triple"})
        torch.manual_seed(seed)
    loader = DataLoader(ds, batch_sampler=eval_batches(ds.lengths, batch_size), collate_fn=Collator(ds, pad_id),
                        num_workers=num_workers, pin_memory=device.type == "cuda")
    for b in loader:
        ids = b["input_ids"].to(device, non_blocking=True)
        am = b["attention_mask"].to(device, non_blocking=True)
        idx = b["idx"].numpy()
        model.eval()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            out = model(ids, am, return_embedding=embeddings)
        for k in sizes:
            res[f"probs_{k}"][idx] = _logp(out, k).exp().cpu().numpy()
        for t, v in out["lse"].items():
            res[f"lse_{t}"][idx] = v.float().cpu().numpy()
        if embeddings:
            res["emb"][idx] = out["embedding"].cpu().numpy().astype(np.float16)
        if mc_passes:
            model.train()  # no batch-norm anywhere: train() only switches dropout on
            acc = {k: 0.0 for k in sizes}
            ent = {k: 0.0 for k in sizes if k != "triple"}
            for _ in range(mc_passes):
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    o = model(ids, am)
                for k in sizes:
                    p = _logp(o, k).exp()
                    acc[k] = acc[k] + p
                    if k in ent:
                        ent[k] = ent[k] + torch.special.entr(p).sum(-1)
            for k in sizes:
                res[f"mc_probs_{k}"][idx] = (acc[k] / mc_passes).cpu().numpy()
            for k in ent:
                res[f"mc_ent_{k}"][idx] = (ent[k] / mc_passes).cpu().numpy()
            model.eval()
    return res
