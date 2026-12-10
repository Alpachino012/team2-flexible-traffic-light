"""E1 baseline: TF-IDF + multinomial logistic regression, independently per task.

    python -m src.baselines.tfidf                 # grid-search on validation, report val
    python -m src.baselines.tfidf --final         # refit chosen params, report TEST (run once)

The vectoriser and all hyperparameters are fitted/selected on train/val only.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from ..data.splits import log_test_access
from ..eval.evaluate import TASKS, evaluate, headline, save_bundle
from ..eval.hierarchy import Hierarchy, constrained_marginals
from ..tracking import Run
from ..utils import get_logger, load_config, load_json, resolve, save_json, set_seed

log = get_logger("e1_tfidf")


def _fit_predict(X_tr, y_tr, X_ev, n_classes, C, class_weight, lr_cfg, seed):
    t = time.time()
    m = LogisticRegression(C=C, class_weight=class_weight, solver=lr_cfg["solver"], max_iter=lr_cfg["max_iter"],
                           tol=lr_cfg["tol"], random_state=seed)
    m.fit(X_tr, y_tr)
    probs = np.zeros((X_ev.shape[0], n_classes), dtype=np.float32)
    probs[:, m.classes_] = m.predict_proba(X_ev)  # classes absent from train keep probability 0
    return probs, time.time() - t


def main(config_path: str, final: bool) -> None:
    cfg = load_config(config_path)
    dcfg = load_config(resolve(cfg["data_config"]))
    set_seed(cfg["seed"])
    pdir = resolve(dcfg["paths"]["processed_dir"])
    label_maps = load_json(pdir / "label_maps.json")
    df = pd.read_parquet(pdir / "main.parquet")
    eval_split = "test" if final else "val"
    tr, ev = df[df["split"] == "train"], df[df["split"] == eval_split].reset_index(drop=True)
    if final:
        log_test_access("test", len(ev), "E1 tfidf --final")

    run = Run(resolve(cfg["run_dir"]), cfg["run_name"], cfg)
    tf = cfg["tfidf"]
    vec = TfidfVectorizer(ngram_range=tuple(tf["ngram_range"]), min_df=tf["min_df"], max_df=tf["max_df"],
                          max_features=tf["max_features"], sublinear_tf=tf["sublinear_tf"], dtype=np.float32)
    X_tr = vec.fit_transform(tr["text"])
    X_ev = vec.transform(ev["text"])
    log.info("tfidf: train %s, %s %s", X_tr.shape, eval_split, X_ev.shape)

    best_path = run.dir / "best_params.json"
    if final:
        best = load_json(best_path)  # chosen on validation; test is only scored here
        jobs = [(t, best[t]["C"], best[t]["class_weight"]) for t in TASKS]
    else:
        jobs = [(t, C, cw) for t in TASKS for C in cfg["grid"]["C"] for cw in cfg["grid"]["class_weight"]]
    results = Parallel(n_jobs=cfg["n_jobs"])(
        delayed(_fit_predict)(X_tr, tr[f"{t}_id"].to_numpy(), X_ev, len(label_maps[t]), C, cw, cfg["logreg"],
                              cfg["seed"]) for t, C, cw in jobs)

    probs, best = {}, {}
    for (t, C, cw), (P, secs) in zip(jobs, results):
        f1 = f1_score(ev[f"{t}_id"], P.argmax(1), average="macro")
        run.log(event="grid", split=eval_split, task=t, C=C, class_weight=cw, macro_f1=f1,
                accuracy=float((P.argmax(1) == ev[f"{t}_id"]).mean()), fit_sec=round(secs, 1))
        log.info("%-8s C=%-5s cw=%-8s macroF1=%.4f (%.0fs)", t, C, cw, f1, secs)
        if t not in best or f1 > best[t]["macro_f1"]:
            best[t] = {"C": C, "class_weight": cw, "macro_f1": f1}
            probs[t] = P
    if not final:
        save_json(best, best_path)

    res = evaluate(ev, probs, label_maps)
    res["selected_params"] = best
    head = headline(res)
    run.save_metrics(eval_split, res, head)
    save_bundle(run.dir / f"preds_{eval_split}.npz", ev["complaint_id"].to_numpy(), probs)
    log.info("%s headline: %s", eval_split, head)
    # ablation: the same probabilities decoded under the train hierarchy
    res_h = evaluate(ev, constrained_marginals(probs, Hierarchy(label_maps)), label_maps)
    res_h["selected_params"] = best
    run.save_metrics(eval_split, res_h, headline(res_h), variant="hdec")
    log.info("%s headline (+hdec): %s", eval_split, headline(res_h))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/e1_tfidf.yaml")
    ap.add_argument("--final", action="store_true", help="score the held-out TEST split (do this once)")
    a = ap.parse_args()
    main(a.config, a.final)
