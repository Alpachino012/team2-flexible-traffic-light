"""End-to-end pipeline: data -> E1 -> E2-E5 training -> predictions -> E9 / retraining / explanations ->
final analysis, tables and figures.

    python -m src.pipeline                 # everything, skipping finished steps (on the cluster: scripts/pipeline.sh)
    python -m src.pipeline --list          # the steps and whether each is done
    python -m src.pipeline --only predict  # one stage: data e1 train predict explain al retraining analysis deploy
    python -m src.pipeline --smoke         # the whole chain with tiny random encoders on small samples (CPU)

Every step runs as a subprocess and is skipped when its outputs exist, so the pipeline can be
re-run at any time and continues where it stopped. A step that stops for the Slurm time limit exits
with code 75; the pipeline then exits with 75 and scripts/pipeline.sh resubmits it.
Ordering is the protocol: every model is trained and selected on validation before any test-period
set is scored ('predict' runs the --final sets after all non-final ones, E1 --final runs last).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from .models.train import EXIT_RESUBMIT, _slurm_seconds_left
from .utils import get_logger, load_config, resolve

log = get_logger("pipeline")
STAGES = ("data", "e1", "train", "predict", "explain",
          "al", "retraining", "analysis", "deploy")
PY = [sys.executable, "-m"]


@dataclass
class Step:
    stage: str
    name: str
    cmd: list[str]
    done: Callable[[], bool]


def _bundle_ok(run: str, s: str, keys: list[str]) -> bool:
    from .models.predict import bundle_has
    return bundle_has(resolve("runs") / run / f"preds_{s}.npz", keys)


def _finished(run: str, ckpt_dir: str = "checkpoints") -> bool:
    p = resolve(ckpt_dir) / run / "train_state.json"
    return p.exists() and json.loads(p.read_text())["finished"] and (resolve("runs") / run / "train_summary.json").exists()


def build_steps(P: dict, smoke: bool) -> list[Step]:
    sfx = "_smoke" if smoke else ""
    steps: list[Step] = []
    pdir = resolve(load_config(P["data_config"])["paths"]["processed_dir"])
    steps.append(Step("data", "prepare", PY + ["src.data.prepare", "--config", P["data_config"]],
                      lambda: (pdir / "main.parquet").exists() and (pdir / "label_maps.json").exists()))
    fig_dir = resolve(load_config(P["data_config"])["paths"]["figures_dir"])
    steps.append(Step("data", "eda", PY + ["src.analysis.eda", "--config", P["data_config"]],
                      lambda: (fig_dir / "eda_timeline_splits.pdf").exists()))
    e1 = load_config(P["e1_config"])
    e1_dir = resolve(e1["run_dir"])
    if not smoke:
        steps.append(Step("e1", "tfidf-grid", PY + ["src.baselines.tfidf", "--config", P["e1_config"]],
                          lambda: (e1_dir / "best_params.json").exists() and (e1_dir / "metrics_val.json").exists()))

    def tiny(cfg_path: str) -> list[str]:
        if not smoke:
            return []
        name = load_config(cfg_path)["model"]["name"]
        # tiny test encoders have 512 positions (RoBERTa's offset needs 514): short smoke sequences
        return ["--smoke", "--set", f"model.name={P['smoke']['models'].get(name, name)}",
                "--set", "tokens.max_len=128", "--set", "tokens.head_tokens=32"]

    # training: E2-E4 at their config seed, then the extra E5 seeds of the main config
    runs: dict[str, tuple[str, int]] = {}
    for c in P["transformer_configs"]:
        cfg = load_config(c)
        runs[f"{cfg['run_name']}_s{cfg['seed']}{sfx}"] = (c, cfg["seed"])
    main_cfg = load_config(P["main_config"])
    seeds = P["smoke"]["ensemble_seeds"] if smoke else P["ensemble_seeds"]
    members = [f"{main_cfg['run_name']}_s{s}{sfx}" for s in seeds]
    for s, r in zip(seeds, members):
        runs.setdefault(r, (P["main_config"], s))
    for run, (c, seed) in runs.items():
        steps.append(Step("train", run, PY + ["src.models.train", "--config", c, "--seed", str(seed)] + tiny(c),
                          lambda run=run: _finished(run)))

    # predictions: validation-period sets for every run, then the test period
    main = members[0]
    T = P["smoke"]["mc_dropout_passes"] if smoke else P["mc_dropout_passes"]
    std, emb, mc = ["probs", "lse"], ["probs", "lse", "emb"], [
        "probs", "lse", "emb", "mc_probs"]

    def pred(run: str, sets: list[str], keys: list[str], extra: list[str]) -> Step:
        return Step("predict", f"{run}:{'+'.join(sets)}",
                    PY + ["src.models.predict", "--run", run,
                          "--sets", *sets, "--skip-existing", *extra],
                    lambda: all(_bundle_ok(run, s, keys) for s in sets))

    steps.append(pred(main, ["train", "old_era"], emb, ["--embeddings"]))
    steps.append(pred(main, ["val", "ood_val"], mc,
                 ["--embeddings", "--mc", str(T)]))
    for run in runs:
        if run != main:
            steps.append(pred(run, ["val", "ood_val"]
                         if run in members else ["val"], std, []))
    steps.append(pred(main, ["test", "ood_test"], mc, [
                 "--embeddings", "--mc", str(T), "--final"]))
    for run in runs:
        if run != main:
            steps.append(pred(run, ["test", "ood_test"] if run in members else [
                         "test"], std, ["--final"]))
    if not smoke:
        steps.append(Step("predict", "e1-final", PY + ["src.baselines.tfidf", "--config", P["e1_config"], "--final"],
                          lambda: (e1_dir / "metrics_test.json").exists()))

    # experiments that reuse the trained main model
    ex = P["explain"]
    n, st = (P["smoke"]["explain_n"], P["smoke"]["explain_steps"]
             ) if smoke else (ex["n"], ex["steps"])
    steps.append(Step("explain", "faithfulness",
                      PY + ["src.analysis.explain", "--run", main, "--set",
                            ex["set"], "--n", str(n), "--steps", str(st)],
                      lambda: (resolve("runs") / f"explain_{main}" / "faithfulness.json").exists()))
    al_cfg = load_config(P["al_config"])
    al_opts = {**al_cfg["al"], **({k: v for k, v in al_cfg["smoke"].items()
                                  if k in al_cfg["al"]} if smoke else {})}

    def al_done() -> bool:
        d = resolve("runs") / (al_cfg["run_name"] + sfx)
        for s in al_opts["seeds"]:
            for strat in al_opts["strategies"]:
                p = d / f"{strat}_s{s}.json"
                if not p.exists() or len(json.loads(p.read_text())["rounds"]) < len(al_opts["budgets"]):
                    return False
        return True
    steps.append(Step("al", "active-learning",
                      PY + ["src.analysis.active_learning", "--config", P["al_config"]] + tiny(P["al_config"]), al_done))
    rt = P["retraining"]

    def rt_done() -> bool:
        p = resolve("runs") / f"retraining_{main}" / "results.json"
        if not p.exists():
            return False
        months = pd.read_parquet(
            pdir / "main.parquet", columns=["split", "month"])
        want = months.loc[months["split"] == (
            "train" if smoke else "test"), "month"].nunique()
        return len(json.loads(p.read_text())["months"]) >= (4 if smoke else want)
    steps.append(Step("retraining", "monthly-updates",
                      PY + ["src.analysis.retraining",
                            "--run", main, "--final"]
                      + sum((["--set", f"{k}={v}"] for k, v in rt.items()), []), rt_done))
    analysis = PY + ["src.reproduce"] + (["--smoke"] if smoke else [])
    steps.append(Step("analysis", "reproduce", analysis, lambda: False))
    # deployment note: export the dashboard bundle, time it on CPU, then refresh results with those numbers
    final_dir = resolve(P["analysis"]["out_dir"] + sfx)
    bundle = "deploy/smoke_bundle" if smoke else "deploy/bundle"
    steps.append(Step("deploy", "export", PY + ["src.app.export", "--out", bundle] + (["--smoke"] if smoke else []),
                      lambda: (resolve(bundle) / "system.json").exists()))
    steps.append(Step("deploy", "benchmark", PY + ["src.app.benchmark", "--bundle", bundle, "--n", "5" if smoke else "50",
                                                   "--out", str((final_dir / "deployment.json").relative_to(resolve(".")))],
                      lambda: (final_dir / "deployment.json").exists()))
    steps.append(Step("analysis", "final-report", analysis, lambda: False))
    return steps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", choices=STAGES, action="append")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--min-minutes", type=float, default=15,
                    help="under Slurm: do not start a step with less time left")
    a = ap.parse_args()
    P = load_config(a.config)
    steps = [s for s in build_steps(
        P, a.smoke) if not a.only or s.stage in a.only]
    if a.list:
        for s in steps:
            print(f"{'done' if s.done() else 'todo':5s} {s.stage:10s} {s.name}")
        return
    t_start = time.time()
    for s in steps:
        if s.done():
            log.info("[%s] %s: done, skipping", s.stage, s.name)
            continue
        left = _slurm_seconds_left()
        if left is not None and left < 60 * a.min_minutes:
            log.info(
                "%.0f min left in this job: stopping before %s to resubmit", left / 60, s.name)
            sys.exit(EXIT_RESUBMIT)
        log.info("[%s] %s: %s", s.stage, s.name, " ".join(s.cmd[2:]))
        t0 = time.time()
        rc = subprocess.call(s.cmd)
        if rc == EXIT_RESUBMIT:
            log.info("%s stopped for the time limit: exiting to resubmit", s.name)
            sys.exit(EXIT_RESUBMIT)
        if rc != 0:
            log.error("%s failed with exit code %d", s.name, rc)
            sys.exit(rc)
        log.info("[%s] %s finished in %.1f min", s.stage,
                 s.name, (time.time() - t0) / 60)
    log.info("pipeline complete in %.1f min", (time.time() - t_start) / 60)


if __name__ == "__main__":
    main()
