"""Fine-tune a transformer on product / issue / sub-issue (E2 BERT/RoBERTa, E3 DeBERTa, E4 hierarchical).

    python -m src.models.train --config configs/e3_deberta_mtl.yaml             # full run
    python -m src.models.train --config configs/e4_deberta_hier.yaml --seed 2   # another seed (E5 ensemble)
    python -m src.models.train --config configs/e3_deberta_mtl.yaml --smoke     # 1 epoch on a small subset
    python -m src.models.train --config ... --set optim.epochs=4 --set model.dropout=0.2

Only train and validation rows are loaded: the best epoch is chosen on validation and the test
split is scored later, once. Re-running the same command resumes from checkpoints/<run>/last.pt.
Under Slurm the script checkpoints shortly before the job's time limit and exits with code 75;
scripts/train.sh then resubmits it and the next job resumes.

Outputs: runs/<run>/ (config, log.jsonl, metrics_val*.json, train_summary.json, preds_val.npz),
a row in runs/leaderboard_val.csv, and checkpoints/<run>/best_model.pt.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..eval.evaluate import evaluate, headline, save_bundle
from ..eval.hierarchy import TASKS, Hierarchy, constrained_marginals
from ..tracking import Run
from ..utils import apply_overrides, get_logger, load_config, load_json, resolve, save_json, set_seed
from .data import BucketBatchSampler, Collator, EncodedDataset, cached_encode, eval_batches
from .model import ComplaintClassifier, param_groups

EXIT_RESUBMIT = 75
COLUMNS = ["complaint_id", "date", "month", "split", "text", "tags", *(f"{t}_id" for t in TASKS),
           *(f"{t}_label" for t in TASKS)]
log = get_logger("train")


# ---- time limit ------------------------------------------------------------------------

def _slurm_seconds_left() -> float | None:
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    try:
        s = subprocess.run(["squeue", "-h", "-j", job, "-o", "%L"], capture_output=True, text=True,
                           timeout=30).stdout.strip()
        days = 0
        if "-" in s:
            d, s = s.split("-", 1)
            days = int(d)
        parts = [int(x) for x in s.split(":")]
        parts = [0] * (3 - len(parts)) + parts
        h, m, sec = parts[-3:]
        return float(((days * 24 + h) * 60 + m) * 60 + sec)
    except Exception:  # squeue missing, UNLIMITED, ...
        return None


def make_deadline(rt: dict) -> float | None:
    now, ends = time.time(), []
    left = _slurm_seconds_left()
    if left is not None:
        ends.append(now + left - 60 * rt["deadline_margin_min"])
    if rt.get("max_minutes"):
        ends.append(now + 60 * rt["max_minutes"])
    return min(ends) if ends else None


# ---- checkpoints -----------------------------------------------------------------------

def save_last(path, model, opt, sched, state) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                "state": state,
                "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}, tmp)
    os.replace(tmp, path)


def load_last(path, model, opt, sched) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])
    sched.load_state_dict(ck["scheduler"])
    rng = ck["rng"]
    torch.set_rng_state(rng["torch"])
    np.random.set_state(rng["numpy"])
    random.setstate(rng["python"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    return ck["state"]


# ---- prediction ------------------------------------------------------------------------

@torch.no_grad()
def predict(model, loader, n: int, device, bf16: bool) -> dict[str, np.ndarray]:
    """Per-task probabilities; hierarchical models also return the joint over valid pairs/triples."""
    model.eval()
    sizes = {t: model.n_classes[t] for t in model.tasks}
    if model.mode == "hierarchical":
        sizes.update(pair=len(model.pair_p), triple=len(model.trip_s))
    probs = {k: np.zeros((n, c), dtype=np.float32) for k, c in sizes.items()}
    for b in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            out = model(b["input_ids"].to(device, non_blocking=True), b["attention_mask"].to(device, non_blocking=True))
        idx = b["idx"].numpy()
        for k in sizes:
            lp = out["logp"][k] if k in out["logp"] else out["joint_logp"][k]
            probs[k][idx] = lp.exp().cpu().numpy()
    return probs


def selection_score(res: dict, tasks: list[str]) -> float:
    """Validation macro-F1 averaged over the trained tasks (macro-F1 also selected E1)."""
    return float(np.mean([res[t]["macro_f1"] for t in tasks]))


# ---- main ------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="overrides the config seed; part of the run name")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on a small subset, no leaderboard entry")
    ap.add_argument("--restart", action="store_true", help="discard checkpoints of this run and start over")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override, repeatable")
    a = ap.parse_args()

    cfg = apply_overrides(load_config(a.config), a.set)
    if a.seed is not None:
        cfg["seed"] = a.seed
    oc, rt, lc, mc, tc = cfg["optim"], cfg["runtime"], cfg["loss"], cfg["model"], cfg["tokens"]
    if a.smoke:
        oc["epochs"] = 1
        rt["log_every"] = min(rt["log_every"], 10)
    tasks = [t for t in TASKS if float(lc["weights"].get(t) or 0) > 0]
    if float(lc.get("consistency_weight") or 0) > 0 and (mc["mode"] != "flat" or len(tasks) < 3):
        raise ValueError("consistency_weight needs mode=flat and all three tasks")
    run_name = f"{cfg['run_name']}_s{cfg['seed']}" + ("_smoke" if a.smoke else "")
    run_dir = resolve(cfg["paths"]["runs_dir"]) / run_name
    ckpt_dir = resolve(cfg["paths"]["ckpt_dir"]) / run_name
    if a.restart:
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path, state_path = ckpt_dir / "last.pt", ckpt_dir / "best_model.pt", ckpt_dir / "train_state.json"

    set_seed(cfg["seed"])
    import transformers
    from transformers import AutoTokenizer
    transformers.logging.set_verbosity_error()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = bool(rt["bf16"]) and device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    log.info("run %s | device %s%s | bf16 %s | tasks %s | mode %s", run_name, device,
             f" ({torch.cuda.get_device_name()})" if device.type == "cuda" else "", bf16, tasks, mc["mode"])

    # data: train and validation only
    dcfg = load_config(cfg["data_config"])
    pdir = resolve(dcfg["paths"]["processed_dir"])
    label_maps = load_json(pdir / "label_maps.json")
    df = pd.read_parquet(pdir / "main.parquet", columns=COLUMNS)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "val"].reset_index(drop=True)
    del df
    if a.smoke:
        tr = tr.sample(n=min(cfg["smoke"]["train_rows"], len(tr)), random_state=cfg["seed"]).reset_index(drop=True)
        va = va.sample(n=min(cfg["smoke"]["val_rows"], len(va)), random_state=cfg["seed"]).reset_index(drop=True)

    tok_name = mc.get("tokenizer") or mc["name"]  # a separate tokenizer only for checkpoints that lack one
    tok = AutoTokenizer.from_pretrained(tok_name)
    slug = tok_name.replace("/", "__")
    tag = f"L{tc['max_len']}_{tc['truncation']}{tc['head_tokens'] if tc['truncation'] == 'head_tail' else ''}"
    cache = (lambda split: None) if a.smoke else \
        (lambda split: resolve(cfg["paths"]["token_cache_dir"]) / f"{slug}_{split}_{tag}.npz")
    t0 = time.time()
    ds_tr = EncodedDataset(cached_encode(tr, tok, tc, cache("train"), log), tr)
    ds_va = EncodedDataset(cached_encode(va, tok, tc, cache("val"), log), va)
    log.info("tokens ready in %.0fs: train %d (mean len %.0f, %.1f%% truncated), val %d", time.time() - t0,
             len(ds_tr), ds_tr.lengths.mean(), 100 * (ds_tr.lengths >= tc["max_len"]).mean(), len(ds_va))

    hierarchy = Hierarchy(label_maps)
    n_classes = {t: len(label_maps[t]) for t in TASKS}
    model = ComplaintClassifier(mc, n_classes, tasks, hierarchy).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    class_weights = {}
    if lc["class_weight"] not in (None, "none"):
        power = {"sqrt_inv": -0.5, "inv": -1.0}[lc["class_weight"]]
        for t in tasks:
            cnt = np.bincount(tr[f"{t}_id"], minlength=n_classes[t]).astype(float)
            w = np.where(cnt > 0, (np.maximum(cnt, 1) / cnt.sum()) ** power, 0.0)
            w *= cnt.sum() / (w * cnt).sum()  # average weight over training rows = 1
            class_weights[t] = torch.tensor(w, dtype=torch.float32, device=device)

    nw = 0 if os.name == "nt" else rt["num_workers"]
    pin = device.type == "cuda"
    sampler = BucketBatchSampler(ds_tr.lengths, oc["batch_size"], cfg["seed"])
    train_loader = DataLoader(ds_tr, batch_sampler=sampler, collate_fn=Collator(ds_tr, tok.pad_token_id),
                              num_workers=nw, pin_memory=pin)
    val_loader = DataLoader(ds_va, batch_sampler=eval_batches(ds_va.lengths, rt["eval_batch_size"]),
                            collate_fn=Collator(ds_va, tok.pad_token_id), num_workers=nw, pin_memory=pin)

    ga = oc["grad_accum"]
    steps_per_epoch = math.ceil(math.ceil(len(ds_tr) / oc["batch_size"]) / ga)
    total_steps = steps_per_epoch * oc["epochs"]
    warmup = int(oc["warmup_ratio"] * total_steps)
    opt = torch.optim.AdamW(param_groups(model, oc), fused=device.type == "cuda")
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(1, warmup) if s < warmup else max(0.0, (total_steps - s) / max(1, total_steps - warmup)))

    state = {"epoch": 0, "step_in_epoch": 0, "global_step": 0, "best_score": None, "best_epoch": None,
             "history": [], "finished": False, "train_seconds": 0.0, "peak_mem_gb": 0.0}
    resumed = False
    if state_path.exists() and load_json(state_path).get("finished") and best_path.exists():
        state = load_json(state_path)
        log.info("training already finished (best epoch %s); re-running the final evaluation", state["best_epoch"])
    elif last_path.exists():
        state = load_last(last_path, model, opt, sched)
        resumed = True
        log.info("resumed from %s: epoch %d, step %d", last_path, state["epoch"], state["step_in_epoch"])

    run = Run(run_dir, run_name, cfg)
    run.log(event="start", resumed=resumed, device=str(device), bf16=bf16, n_params=n_params, n_train=len(ds_tr),
            n_val=len(ds_va), steps_per_epoch=steps_per_epoch, total_steps=total_steps,
            slurm_job=os.environ.get("SLURM_JOB_ID"))
    deadline = make_deadline(rt)
    if deadline:
        log.info("will checkpoint and stop at %s", time.strftime("%H:%M:%S", time.localtime(deadline)))

    def checkpoint(seg_start: float) -> float:
        state["train_seconds"] += time.time() - seg_start
        save_last(last_path, model, opt, sched, state)
        return time.time()

    # ---- training ----
    if not state["finished"]:
        seg = last_ckpt = time.time()
        stop = False
        for epoch in range(state["epoch"], oc["epochs"]):
            sampler.set_epoch(epoch, skip=state["step_in_epoch"] * ga)
            n_micro = len(sampler)
            model.train()
            opt.zero_grad(set_to_none=True)
            agg, n_rows, n_tok, t_log = defaultdict(float), 0, 0, time.time()
            for m, b in enumerate(train_loader, 1):
                ids = b["input_ids"].to(device, non_blocking=True)
                am = b["attention_mask"].to(device, non_blocking=True)
                y = {t: b[t].to(device, non_blocking=True) for t in TASKS}
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    out = model(ids, am)
                loss, parts = model.compute_loss(out, y, lc, class_weights)
                (loss / ga).backward()
                agg["loss"] += loss.item() * len(ids)
                for k, v in parts.items():
                    agg[k] += v.item() * len(ids)
                n_rows += len(ids)
                n_tok += int(am.sum())
                if m % ga and m != n_micro:
                    continue
                torch.nn.utils.clip_grad_norm_(model.parameters(), oc["max_grad_norm"])
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                state["step_in_epoch"] += 1
                state["global_step"] += 1
                if state["global_step"] % rt["log_every"] == 0 or m == n_micro:
                    dt = time.time() - t_log
                    mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
                    state["peak_mem_gb"] = max(state["peak_mem_gb"], mem)
                    eta = (steps_per_epoch - state["step_in_epoch"]) * dt / max(1, rt["log_every"]) / 60
                    row = {k: round(v / n_rows, 4) for k, v in agg.items()}
                    log.info("ep %d step %d/%d | %s | lr %.2e | %.0f rows/s | mem %.1f GB | ~%.0f min left in epoch",
                             epoch + 1, state["step_in_epoch"], steps_per_epoch,
                             " ".join(f"{k} {v:.3f}" for k, v in row.items()), sched.get_last_lr()[0],
                             n_rows / dt, mem, eta)
                    run.log(event="train", epoch=epoch + 1, step=state["global_step"], lr=sched.get_last_lr()[0],
                            rows_per_s=round(n_rows / dt, 1), tokens_per_s=round(n_tok / dt), mem_gb=round(mem, 2), **row)
                    agg, n_rows, n_tok, t_log = defaultdict(float), 0, 0, time.time()
                now = time.time()
                if deadline and now > deadline:
                    stop = True
                    break
                if now - last_ckpt > 60 * rt["ckpt_minutes"]:
                    seg = last_ckpt = checkpoint(seg)
            if stop:
                break

            # end of epoch: validation decides the best epoch
            t_ev = time.time()
            res = evaluate(va, predict(model, val_loader, len(ds_va), device, bf16), label_maps,
                           by_month=False, by_group=False, curves=False)
            score = selection_score(res, tasks)
            head = headline(res)
            state["history"].append({"epoch": epoch + 1, "score": score, **head})
            run.log(event="epoch", epoch=epoch + 1, score=score, eval_sec=round(time.time() - t_ev), **head)
            log.info("epoch %d validation: mean macro-F1 %.4f | %s", epoch + 1, score, head)
            if state["best_score"] is None or score > state["best_score"]:
                state["best_score"], state["best_epoch"] = score, epoch + 1
                torch.save(model.state_dict(), best_path)
                log.info("new best epoch %d saved to %s", epoch + 1, best_path)
            state["epoch"], state["step_in_epoch"] = epoch + 1, 0
            patience = rt.get("early_stop_patience")
            if patience and state["epoch"] - state["best_epoch"] >= patience:
                log.info("early stop: no improvement for %d epoch(s)", patience)
                break
            if state["epoch"] < oc["epochs"]:
                seg = last_ckpt = checkpoint(seg)
                if deadline and time.time() > deadline:
                    stop = True
                    break

        if stop:
            checkpoint(seg)
            log.info("time limit near: checkpoint saved at epoch %d step %d; exiting with code %d to resubmit",
                     state["epoch"] + 1, state["step_in_epoch"], EXIT_RESUBMIT)
            run.log(event="stopped_for_time", epoch=state["epoch"] + 1, step=state["step_in_epoch"])
            sys.exit(EXIT_RESUBMIT)
        state["train_seconds"] += time.time() - seg
        state["finished"] = True
        save_json(state, state_path)
        if not rt.get("keep_last_checkpoint"):
            last_path.unlink(missing_ok=True)

    # ---- final validation evaluation with the best epoch ----
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    probs = predict(model, val_loader, len(ds_va), device, bf16)
    res = evaluate(va, probs, label_maps)
    summary = {"run": run_name, "best_epoch": state["best_epoch"], "best_score": state["best_score"],
               "history": state["history"], "train_minutes": round(state["train_seconds"] / 60, 1),
               "peak_mem_gb": round(state["peak_mem_gb"], 2), "n_params": n_params, "model": mc["name"],
               "mode": mc["mode"], "tasks": tasks, "n_train": len(ds_tr), "n_val": len(ds_va),
               "torch": torch.__version__, "transformers": transformers.__version__,
               "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None}
    res["training"] = summary
    head = headline(res)
    run.save_metrics("val", res, None if a.smoke else head)
    save_bundle(run_dir / "preds_val.npz", va["complaint_id"].to_numpy(), probs)
    if mc["mode"] == "flat" and len(tasks) == 3:  # ablation: same model + hierarchy-constrained decoding
        res_h = evaluate(va, constrained_marginals(probs, hierarchy), label_maps)
        run.save_metrics("val", res_h, None if a.smoke else headline(res_h), variant="hdec")
        summary["val_headline_hdec"] = headline(res_h)
    summary["val_headline"] = head
    save_json(summary, run_dir / "train_summary.json")
    run.log(event="done", **head)
    log.info("best epoch %s | validation: %s", state["best_epoch"], head)


if __name__ == "__main__":
    main()
