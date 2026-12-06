"""Temporal drift: does periodic retraining help? (guide 6.1)

    python -m src.analysis.retraining --run e4_deberta_hier_s42 --final

Production simulation over the four test months. Before month m the complaints of all earlier
months (December = validation, then each finished test month) have been reviewed, so their labels
are available. Two models are scored on every test month:
  static   the deployed model, trained on April-November 2017 only;
  updated  the deployed model fine-tuned for one more epoch on every labelled month before m, mixed
           with an equal-sized random replay sample of the original training data (against forgetting).
Each update starts again from the deployed weights. Nothing is tuned on these numbers; they report
classification quality only (calibration would need fresh held-out data after every update).
Results: runs/retraining_<run>/results.json, resumable per month.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from ..data.splits import load_set, processed_dir
from ..eval.evaluate import evaluate, headline
from ..models.finetune import concat, fit, subset
from ..models.runtime import (
    build_model,
    checkpoint_path,
    device_and_bf16,
    encode_df,
    infer,
    load_tokenizer,
    run_config,
    token_cache,
)
from ..models.train import EXIT_RESUBMIT, make_deadline
from ..utils import apply_overrides, get_logger, load_json, resolve, set_seed

log = get_logger("retraining")
DEFAULTS = {"epochs": 1, "replay_ratio": 1.0, "lr_encoder": 1.0e-5, "lr_head": 5.0e-5}


def _probs(res: dict) -> dict:
    return {k[6:]: v for k, v in res.items() if k.startswith("probs_")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--final", action="store_true", help="the study is scored on the test months")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="epochs / replay_ratio / lr_encoder / lr_head")
    a = ap.parse_args()
    opts = apply_overrides(dict(DEFAULTS), a.set)
    smoke = a.run.endswith("_smoke")
    import transformers
    transformers.logging.set_verbosity_error()
    cfg = run_config(a.run)
    cfg["optim"].update(lr_encoder=float(opts["lr_encoder"]), lr_head=float(opts["lr_head"]))
    out_dir = resolve("runs") / f"retraining_{a.run}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "results.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"settings": opts, "months": {}}
    label_maps = load_json(processed_dir(cfg["data_config"]) / "label_maps.json")
    device, bf16 = device_and_bf16(cfg)
    tok = load_tokenizer(cfg)
    deadline = make_deadline(cfg["runtime"])
    ckpt = checkpoint_path(cfg, a.run)

    test = load_set("test", cfg["data_config"], final=a.final, smoke=smoke)
    val = load_set("val", cfg["data_config"], smoke=smoke)
    train = load_set("train", cfg["data_config"], smoke=smoke, smoke_rows=1024)
    ds_test = encode_df(test, tok, cfg, token_cache(cfg, "test", smoke), log)
    ds_val = encode_df(val, tok, cfg, token_cache(cfg, "val", smoke), log)
    ds_train = encode_df(train, tok, cfg, token_cache(cfg, "train", smoke), log)
    months = sorted(test["month"].unique())
    bs = cfg["runtime"]["eval_batch_size"]

    static = None
    for k, m in enumerate(months):
        if m in results["months"]:
            continue
        if deadline and results["months"]:
            last = max(r["seconds"] for r in results["months"].values())
            if time.time() + 1.5 * last > deadline:
                log.info("not enough time for month %s: exiting to resubmit", m)
                sys.exit(EXIT_RESUBMIT)
        t0 = time.time()
        idx_m = np.flatnonzero(test["month"].to_numpy() == m)
        df_m = test.iloc[idx_m].reset_index(drop=True)
        if static is None:
            model = build_model(cfg, label_maps, device, ckpt)
            static = _probs(infer(model, ds_test, tok.pad_token_id, device, bf16, bs))
            del model
        res_static = evaluate(df_m, {kk: v[idx_m] for kk, v in static.items()}, label_maps,
                              by_month=False, by_group=False, curves=False)
        earlier = np.flatnonzero(test["month"].to_numpy() < m)
        new = concat([ds_val, subset(ds_test, earlier)]) if len(earlier) else ds_val
        rng = np.random.default_rng([cfg["seed"], k])
        n_replay = min(int(round(float(opts["replay_ratio"]) * len(new))), len(ds_train))
        replay = subset(ds_train, np.sort(rng.choice(len(ds_train), n_replay, replace=False)))
        set_seed(cfg["seed"] + k)
        model = build_model(cfg, label_maps, device, ckpt)
        stats = fit(model, concat([new, replay]), cfg, device, bf16, tok.pad_token_id,
                    epochs=int(opts["epochs"]), seed=cfg["seed"] + k, log=log)
        upd = _probs(infer(model, subset(ds_test, idx_m), tok.pad_token_id, device, bf16, bs))
        del model
        res_upd = evaluate(df_m, upd, label_maps, by_month=False, by_group=False, curves=False)
        results["months"][m] = {"n": int(len(idx_m)), "n_new_labelled": int(len(new)), "n_replay": n_replay,
                                "static": headline(res_static), "updated": headline(res_upd),
                                "fit": stats, "seconds": round(time.time() - t0, 1)}
        tmp = path.with_name("results.json.tmp")
        tmp.write_text(json.dumps(results, indent=1), encoding="utf-8")
        os.replace(tmp, path)
        log.info("%s: static %s | updated %s", m, results["months"][m]["static"].get("routing_acc"),
                 results["months"][m]["updated"].get("routing_acc"))
    log.info("retraining study finished: %s", path)
    pd.DataFrame({m: {"static": r["static"].get("routing_acc"), "updated": r["updated"].get("routing_acc")}
                  for m, r in results["months"].items()}).T.pipe(lambda d: log.info("routing accuracy:\n%s", d))


if __name__ == "__main__":
    main()
