"""Turn saved prediction bundles into the systems compared in the paper, with their uncertainty.

  single     one model, dropout off
  mc         the same model, mean over T MC-dropout passes (Gal & Ghahramani, 2016)
  ensemble   mean over M independently trained seeds (E5, Lakshminarayanan et al., 2017)

Uncertainty per distribution (product, issue, sub-issue, and pair = the routing decision):
  total      H(mean p)                          predictive entropy (guide 4.1)
  aleatoric  mean over members/passes of H(p)   expected entropy
  epistemic  total - aleatoric                  mutual information (guide 4.2)
A single deterministic model has no epistemic estimate (reported as 0).
Members without joint (pair/triple) outputs (flat heads) are first decoded under the hierarchy, so
every system makes valid routing decisions and has a routing distribution.
"""
from __future__ import annotations

import numpy as np

from ..eval.evaluate import bundle_probs
from ..eval.hierarchy import TASKS, Hierarchy, constrained_marginals
from ..eval.metrics import entropy

UNC_KEYS = ("product", "issue", "subissue", "pair")


def with_joint(probs: dict, h: Hierarchy) -> dict:
    if "pair" in probs or not all(t in probs for t in TASKS):
        return probs
    return constrained_marginals(probs, h)


def single(bundle: dict, h: Hierarchy, hdec: bool = True) -> tuple[dict, dict]:
    probs = bundle_probs(bundle)
    probs = with_joint(probs, h) if hdec else probs
    unc = {}
    for k in UNC_KEYS:
        if k in probs:
            H = entropy(probs[k])
            unc[k] = {"total": H, "aleatoric": H, "epistemic": np.zeros_like(H)}
    return probs, unc


def mc(bundle: dict) -> tuple[dict, dict]:
    probs = {k[len("mc_probs_"):]: v for k, v in bundle.items() if k.startswith("mc_probs_")}
    if not probs:
        raise KeyError("bundle has no MC-dropout outputs (predict --mc T)")
    unc = {}
    for k in UNC_KEYS:
        if k in probs and f"mc_ent_{k}" in bundle:
            H, A = entropy(probs[k]), bundle[f"mc_ent_{k}"].astype(np.float64)
            unc[k] = {"total": H, "aleatoric": A, "epistemic": np.maximum(H - A, 0.0)}
    return probs, unc


def ensemble(bundles: list[dict], h: Hierarchy) -> tuple[dict, dict]:
    ids = bundles[0]["complaint_id"]
    for b in bundles[1:]:
        if not np.array_equal(b["complaint_id"], ids):
            raise ValueError("ensemble members were scored on different rows")
    members = [with_joint(bundle_probs(b), h) for b in bundles]
    keys = set.intersection(*(set(m) for m in members))
    probs = {k: np.mean([m[k] for m in members], axis=0) for k in keys}
    unc = {}
    for k in UNC_KEYS:
        if k in probs:
            H = entropy(probs[k])
            A = np.mean([entropy(m[k]) for m in members], axis=0)
            dis = np.mean([m[k].argmax(1) != probs[k].argmax(1) for m in members], axis=0)
            unc[k] = {"total": H, "aleatoric": A, "epistemic": np.maximum(H - A, 0.0), "disagreement": dis}
    return probs, unc
