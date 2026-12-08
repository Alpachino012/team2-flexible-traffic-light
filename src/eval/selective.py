"""E7: selective classification. Thresholds are chosen on validation and applied unchanged to test.

Decision rule (guide 5): route automatically iff confidence >= tau, otherwise send to a human.
  global        one tau for every complaint
  per-product   tau_c for each predicted product, each meeting the same risk target on validation
  cost-aware    per-product tau_c with stricter risk targets where errors cost more (config)
`method="ucb"` picks the largest validation coverage whose one-sided Clopper-Pearson upper bound on
the selective risk is <= the target (in the spirit of Geifman & El-Yaniv, 2017), instead of the
plug-in validation risk; on a later, drifting test period it is the safer choice.

Two automation levels are reported: "product" (department routing: the product is right) and
"routing" (product and issue both right).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta

from .evaluate import decisions
from .hierarchy import Hierarchy

LEVELS = ("product", "routing")


def level_view(probs: dict, df, h: Hierarchy, level: str) -> dict:
    """Confidence, predicted product and correctness of the decision at one automation level."""
    if level == "product":
        P = probs["product"]
        pred = P.argmax(1)
        return {"conf": P.max(1).astype(np.float64), "pred_product": pred,
                "correct": pred == df["product_id"].to_numpy()}
    d = decisions(probs, h)
    return {"conf": np.asarray(d["route_conf"], np.float64), "pred_product": d["product"],
            "correct": (d["product"] == df["product_id"].to_numpy()) & (d["issue"] == df["issue_id"].to_numpy())}


def risk_upper(errors: np.ndarray, n: np.ndarray, delta: float) -> np.ndarray:
    """One-sided (1 - delta) Clopper-Pearson upper bound on an error rate."""
    ub = beta.ppf(1 - delta, errors + 1, np.maximum(n - errors, 1e-12))
    return np.where(errors >= n, 1.0, ub)


def choose_threshold(conf: np.ndarray, correct: np.ndarray, target: float, method: str = "ucb",
                     delta: float = 0.05) -> float:
    """Smallest tau whose accepted set (conf >= tau) meets the risk target; inf if none does."""
    if len(conf) == 0:
        return float("inf")
    order = np.argsort(-conf, kind="stable")
    c, ok = conf[order], correct[order].astype(float)
    k = np.arange(1, len(c) + 1)
    err = k - np.cumsum(ok)
    risk = risk_upper(err, k, delta) if method == "ucb" else err / k
    cut = np.r_[c[1:] < c[:-1], True]  # accept whole groups of tied confidences
    feasible = np.flatnonzero((risk <= target) & cut)
    return float(c[feasible.max()]) if len(feasible) else float("inf")


def fit_policy(view: dict, kind: str, target: float, n_products: int, method: str, delta: float,
               min_count: int = 50, class_targets: dict[int, float] | None = None) -> dict:
    tau_global = choose_threshold(view["conf"], view["correct"], target, method, delta)
    pol = {"kind": kind, "target": target, "method": method, "global": tau_global}
    if kind == "global":
        return pol
    taus, targ = {}, {}
    for c in range(n_products):
        r = (class_targets or {}).get(c, target)
        m = view["pred_product"] == c
        targ[c] = r
        if m.sum() >= min_count:
            taus[c] = choose_threshold(view["conf"][m], view["correct"][m], r, method, delta)
        else:  # too few validation cases to set a class threshold: the stricter of global and nothing
            taus[c] = tau_global if r >= target else float("inf")
    pol.update(per_product=taus, per_product_target=targ)
    return pol


def accept(view: dict, pol: dict) -> np.ndarray:
    if "per_product" not in pol:
        return view["conf"] >= pol["global"]
    tau = np.array([pol["per_product"][c] for c in range(len(pol["per_product"]))])
    return view["conf"] >= tau[view["pred_product"]]


def outcome(view: dict, acc: np.ndarray, product_names: list[str] | None = None) -> dict:
    n, na = len(acc), int(acc.sum())
    wrong = acc & ~view["correct"]
    out = {"n": n, "coverage": na / n if n else 0.0, "n_auto": na, "n_review": n - na,
           "selective_risk": float(wrong.sum() / na) if na else 0.0,
           "selective_accuracy": float(1 - wrong.sum() / na) if na else float("nan"),
           "auto_error_rate_overall": float(wrong.sum() / n) if n else 0.0,
           "accuracy_without_abstention": float(view["correct"].mean()) if n else float("nan")}
    if product_names is not None:
        out["per_product"] = {}
        for c, name in enumerate(product_names):
            m = view["pred_product"] == c
            a = acc & m
            out["per_product"][name] = {"n_pred": int(m.sum()), "coverage": float(a.sum() / m.sum()) if m.any() else 0.0,
                                        "selective_risk": float((a & ~view["correct"]).sum() / a.sum()) if a.any() else 0.0}
    return out


def per_10k(o: dict) -> dict:
    """The business-impact table of guide 5.1, scaled to 10,000 complaints."""
    s = 10000 / o["n"] if o["n"] else 0.0
    return {"total": 10000, "auto_routed": round(o["n_auto"] * s), "human_review": round(o["n_review"] * s),
            "wrong_auto_routes": round(o["auto_error_rate_overall"] * 10000),
            "selective_accuracy": o["selective_accuracy"], "manual_review_reduction": o["coverage"]}
