"""E9: pool-based active learning, random vs uncertainty sampling (guide 6.4 / 7.1).

    python -m src.analysis.active_learning --config configs/e9_active_learning.yaml
    python -m src.analysis.active_learning --config ... --smoke --set model.name=<tiny model>

Simulation: the training split is the unlabelled pool and its labels act as the human reviewer.
For each (strategy, seed): start from the same random labelled set, then per round
  1. fine-tune a fresh pretrained encoder on the labelled set,
  2. score validation (the learning curve; validation is never added to the pool),
  3. acquire the next batch: random, or the most uncertain candidates by the entropy (or margin)
     of p(product, issue), the routing decision.
State is saved after every round in runs/e9_active_learning/<strategy>_s<seed>.json; a stopped job
resumes at the first unfinished round. Under Slurm the script exits with code 75 before a round
that would not fit in the remaining time (scripts/pipeline.sh resubmits).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from ..data.splits import load_set, processed_dir
from ..eval.evaluate import evaluate, headline
from ..eval.hierarchy import Hierarchy, constrained_marginals
from ..eval.metrics import entropy
from ..models.finetune import fit, subset
from ..models.runtime import build_model, device_and_bf16, encode_df, infer, load_tokenizer, token_cache
from ..models.train import EXIT_RESUBMIT, make_deadline
from ..tracking import Run
from ..utils import apply_overrides, get_logger, load_config, load_json, resolve, set_seed

log = get_logger("active_learning")


def routing_dist(probs: dict, h: Hierarchy) -> np.ndarray:
    """p(product, issue) over the valid pairs; flat models get it by constrained decoding."""
    return probs["pair"] if "pair" in probs else constrained_marginals(probs, h)["pair"]


def uncertainty(probs: dict, h: Hierarchy, kind: str) -> np.ndarray:
    p = routing_dist(probs, h)
    if kind == "pair_entropy":
        return entropy(p)
    if kind == "margin":
        top2 = np.sort(p, 1)[:, -2:]
        return 1.0 - (top2[:, 1] - top2[:, 0])
    raise ValueError(f"unknown uncertainty {kind!r}")


def _save_state(path, state) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/e9_active_learning.yaml")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()
    cfg = apply_overrides(load_config(a.config), a.set)
    al = dict(cfg["al"])
    if a.smoke:
        al.update({k: v for k, v in cfg["smoke"].items() if k in al})
    import transformers
    transformers.logging.set_verbosity_error()
    name = cfg["run_name"] + ("_smoke" if a.smoke else "")
    run = Run(resolve(cfg["paths"]["runs_dir"]) / name, name, cfg)
    label_maps = load_json(processed_dir(cfg["data_config"]) / "label_maps.json")
    h = Hierarchy(label_maps)
    device, bf16 = device_and_bf16(cfg)
    tok = load_tokenizer(cfg)
    deadline = make_deadline(cfg["runtime"])

    tr = load_set("train", cfg["data_config"])
    va = load_set("val", cfg["data_config"])
    if a.smoke:
        tr = tr.sample(n=min(cfg["smoke"]["train_rows"], len(tr)), random_state=0).reset_index(drop=True)
        va = va.sample(n=min(cfg["smoke"]["val_rows"], len(va)), random_state=0).reset_index(drop=True)
    pool = encode_df(tr, tok, cfg, token_cache(cfg, "train", a.smoke), log)
    val = encode_df(va, tok, cfg, token_cache(cfg, "val", a.smoke), log)
    budgets = [int(b) for b in al["budgets"]]
    if budgets[-1] > len(tr):
        raise ValueError(f"largest budget {budgets[-1]} exceeds the pool ({len(tr)})")
    bs = cfg["runtime"]["eval_batch_size"]

    for seed in al["seeds"]:
        init = np.sort(np.random.default_rng(seed).choice(len(tr), budgets[0], replace=False))
        for strategy in al["strategies"]:
            path = run.dir / f"{strategy}_s{seed}.json"
            state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else \
                {"strategy": strategy, "seed": seed, "uncertainty": al["uncertainty"], "budgets": budgets,
                 "labeled": {"0": init.tolist()}, "rounds": []}
            for r in range(len(state["rounds"]), len(budgets)):
                labeled = np.asarray(state["labeled"][str(r)])
                if deadline and state["rounds"]:
                    prev = state["rounds"][-1]["seconds"] * budgets[r] / budgets[r - 1]
                    if time.time() + prev > deadline:
                        log.info("not enough time for round %d of %s seed %d: exiting to resubmit", r, strategy, seed)
                        sys.exit(EXIT_RESUBMIT)
                t0 = time.time()
                set_seed(seed * 100 + r)
                log.info("%s seed %d round %d: %d labelled", strategy, seed, r, len(labeled))
                model = build_model(cfg, label_maps, device)
                stats = fit(model, subset(pool, labeled), cfg, device, bf16, tok.pad_token_id,
                            epochs=cfg["optim"]["epochs"], seed=seed * 100 + r, min_steps=al["min_steps"], log=log)
                probs_val = {k[6:]: v for k, v in infer(model, val, tok.pad_token_id, device, bf16, bs).items()
                             if k.startswith("probs_")}
                res = evaluate(va, probs_val, label_maps, by_month=False, by_group=False, curves=False)
                head = headline(res)
                if r + 1 < len(budgets):
                    rng = np.random.default_rng([seed, r, 7])
                    unl = np.setdiff1d(np.arange(len(tr)), labeled)
                    k = budgets[r + 1] - len(labeled)
                    if strategy == "random":
                        new = rng.choice(unl, k, replace=False)
                    else:
                        cand = rng.choice(unl, min(int(al["pool_candidates"]), len(unl)), replace=False)
                        pc = {k_[6:]: v for k_, v in infer(model, subset(pool, cand), tok.pad_token_id, device, bf16,
                                                           bs).items() if k_.startswith("probs_")}
                        new = cand[np.argsort(-uncertainty(pc, h, al["uncertainty"]), kind="stable")[:k]]
                    state["labeled"][str(r + 1)] = np.sort(np.concatenate([labeled, new])).tolist()
                row = {"round": r, "n_labeled": int(len(labeled)), **head, "seconds": round(time.time() - t0, 1),
                       "fit": stats,
                       "label_counts_product": np.bincount(tr["product_id"].to_numpy()[labeled],
                                                           minlength=len(label_maps["product"])).tolist()}
                state["rounds"].append(row)
                _save_state(path, state)
                run.log(event="al_round", strategy=strategy, seed=seed, **{k: v for k, v in row.items() if k != "fit"})
                log.info("%s seed %d round %d done: %s", strategy, seed, r, head)
                del model
    log.info("active learning finished: %s", run.dir)


if __name__ == "__main__":
    main()
