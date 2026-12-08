"""Re-score a saved prediction bundle with hierarchy-constrained decoding ("+hdec" variant),
without re-running the model. Rows are aligned by complaint_id.

    python -m src.eval.rescore runs/e1_tfidf_logreg               # validation
    python -m src.eval.rescore runs/e1_tfidf_logreg --split test  # only after the final test run
"""
from __future__ import annotations

import argparse

import pandas as pd

from ..tracking import Run
from ..utils import get_logger, load_config, load_json, resolve
from .evaluate import bundle_probs, evaluate, headline, load_bundle
from .hierarchy import TASKS, Hierarchy, constrained_marginals

log = get_logger("rescore")


def main(run_dir: str, split: str) -> None:
    run = Run.open(resolve(run_dir))
    cfg = load_json(run.dir / "config.json")["config"]
    dcfg = load_config(cfg["data_config"])
    pdir = resolve(dcfg["paths"]["processed_dir"])
    label_maps = load_json(pdir / "label_maps.json")
    bundle = load_bundle(run.dir / f"preds_{split}.npz")
    df = pd.read_parquet(pdir / "main.parquet")
    ev = df.set_index("complaint_id").loc[bundle["complaint_id"]].reset_index()
    probs = {t: p for t, p in bundle_probs(bundle).items() if t in TASKS}
    if len(probs) < len(TASKS):
        raise SystemExit("constrained decoding needs product, issue and sub-issue probabilities")
    res = evaluate(ev, constrained_marginals(probs, Hierarchy(label_maps)), label_maps)
    head = headline(res)
    run.save_metrics(split, res, head, variant="hdec")
    log.info("%s+hdec %s: %s", run.name, split, head)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    main(a.run_dir, a.split)
