"""Evaluate a prediction bundle the same way for every model (baseline, transformers, ensembles).

A bundle is a dict with `complaint_id` (n,) and `probs_<key>` arrays aligned with the rows of
the evaluated split:
  probs_product / probs_issue / probs_subissue   per-task (marginal) probabilities, (n, C_task)
  probs_pair    optional joint p(product, issue) over the valid pairs of Hierarchy.pairs
  probs_triple  optional joint p(product, issue, sub-issue) over Hierarchy.triples
Single-task models provide one task; routing and hierarchy metrics need the tasks they use.

Per-task metrics always use the per-task probabilities. The decision the system commits to
(routing = product + issue, and the full triple) is:
  - with joint probabilities (hierarchical model, "+hdec" decoding): the most probable VALID
    pair / triple, confidence = its joint probability;
  - otherwise (independent heads): the per-task argmaxes, confidence = p(product) * p(issue).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M
from .hierarchy import TASKS, Hierarchy


def save_bundle(path, complaint_id, probs: dict[str, np.ndarray], **extra) -> None:
    np.savez_compressed(path, complaint_id=np.asarray(complaint_id),
                        **{f"probs_{k}": v.astype(np.float32) for k, v in probs.items()}, **extra)


def bundle_probs(bundle: dict) -> dict[str, np.ndarray]:
    return {k[len("probs_"):]: v for k, v in bundle.items() if k.startswith("probs_")}


def load_bundle(path) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def decisions(probs: dict, h: Hierarchy) -> dict:
    """Predicted product, issue (+ routing confidence) and the full predicted triple."""
    d: dict = {}
    if "pair" in probs:
        k = probs["pair"].argmax(1)
        d["product"], d["issue"] = h.pairs[k, 0], h.pairs[k, 1]
        d["route_conf"] = probs["pair"].max(1)
    elif "product" in probs and "issue" in probs:
        d["product"], d["issue"] = probs["product"].argmax(1), probs["issue"].argmax(1)
        d["route_conf"] = probs["product"].max(1) * probs["issue"].max(1)
    if "triple" in probs:
        d["triple"] = h.triples[probs["triple"].argmax(1)]
    elif all(t in probs for t in TASKS):
        d["triple"] = np.stack([probs[t].argmax(1) for t in TASKS], 1)
    return d


def hierarchy_consistency(triple: np.ndarray, h: Hierarchy) -> dict:
    """Share of predicted triples whose (product, issue) pair / full triple was seen in train."""
    pair = h.pair_lookup[triple[:, 0], triple[:, 1]]
    valid_triple = (pair >= 0) & h.sub_mask[np.maximum(pair, 0), triple[:, 2]]
    return {"valid_product_issue": float((pair >= 0).mean()), "valid_triple": float(valid_triple.mean())}


def _routing_correct(df: pd.DataFrame, d: dict) -> np.ndarray:
    return (d["product"] == df["product_id"].to_numpy()) & (d["issue"] == df["issue_id"].to_numpy())


def evaluate(df: pd.DataFrame, probs: dict[str, np.ndarray], label_maps: dict,
             by_month: bool = True, by_group: bool = True, curves: bool = True) -> dict:
    h = Hierarchy(label_maps)
    out: dict = {}
    for t in (t for t in TASKS if t in probs):
        y, P = df[f"{t}_id"].to_numpy(), probs[t]
        correct = P.argmax(1) == y
        out[t] = {**M.classification(y, P, label_maps[t]), **M.calibration(y, P),
                  "selective": M.selective(P.max(1), correct)}
        if t == "subissue":  # the __none__ class is near-deterministic given the issue
            mask = df["subissue_label"].to_numpy() != label_maps["none_label"]
            out[t]["accuracy_excluding_none"] = float(correct[mask].mean())
        if curves:
            out[t]["reliability"] = M.reliability_bins(y, P)
            out[t]["risk_coverage_curve"] = M.downsample_curve(*M.risk_coverage_curve(P.max(1), correct))

    d = decisions(probs, h)
    if "route_conf" in d:
        correct = _routing_correct(df, d)
        out["routing"] = {"decision": "joint" if "pair" in probs else "independent",
                          "accuracy_product_and_issue": float(correct.mean()),
                          "selective": M.selective(d["route_conf"], correct)}
        if curves:
            out["routing"]["risk_coverage_curve"] = M.downsample_curve(*M.risk_coverage_curve(d["route_conf"], correct))
    if "triple" in d:
        y3 = df[[f"{t}_id" for t in TASKS]].to_numpy()
        out.setdefault("routing", {})["accuracy_all_three"] = float((d["triple"] == y3).all(1).mean())
        out["hierarchy_consistency"] = hierarchy_consistency(d["triple"], h)

    if by_month:
        out["by_month"] = _by(df, probs, df["month"].to_numpy(), h)
    if by_group:
        out["by_group"] = _by(df, probs, df["tags"].fillna("None").to_numpy(), h)
    return out


def _by(df: pd.DataFrame, probs: dict, keys: np.ndarray, h: Hierarchy) -> dict:
    res = {}
    for k in sorted(set(keys)):
        m = keys == k
        sub = df[m]
        sp = {key: v[m] for key, v in probs.items()}
        row = {"n": int(m.sum())}
        for t in (t for t in TASKS if t in sp):
            y, P = sub[f"{t}_id"].to_numpy(), sp[t]
            row[t] = {"accuracy": float((P.argmax(1) == y).mean()),
                      "macro_f1": M.classification(y, P)["macro_f1"],
                      "ece": M.ece(y, P), "mean_entropy": float(M.entropy(P).mean())}
        d = decisions(sp, h)
        if "route_conf" in d:
            correct = _routing_correct(sub, d)
            row["routing"] = {"accuracy": float(correct.mean()), "aurc": M.selective(d["route_conf"], correct)["aurc"]}
        res[str(k)] = row
    return res


def headline(res: dict) -> dict:
    """Compact table row for logs/README."""
    row = {}
    for t in (t for t in TASKS if t in res):
        row[f"{t}_acc"] = round(res[t]["accuracy"], 4)
        row[f"{t}_macroF1"] = round(res[t]["macro_f1"], 4)
        row[f"{t}_ece"] = round(res[t]["ece"], 4)
    r = res.get("routing", {})
    if "selective" in r:
        row["routing_acc"] = round(r["accuracy_product_and_issue"], 4)
        row["routing_aurc"] = round(r["selective"]["aurc"], 4)
        row["routing_cov@3%risk"] = round(r["selective"]["coverage_at_risk"]["0.03"], 4)
        row["routing_cov@5%risk"] = round(r["selective"]["coverage_at_risk"]["0.05"], 4)
    if "hierarchy_consistency" in res:
        row["valid_triple"] = round(res["hierarchy_consistency"]["valid_triple"], 4)
    return row
