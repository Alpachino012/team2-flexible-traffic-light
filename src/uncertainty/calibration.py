"""E6: temperature scaling (Guo et al., 2017), fitted on validation only.

p_T = softmax(log p / T). For a softmax head this is exactly softmax(z / T) on the logits, since
log p differs from z by a per-row constant, so calibration can run on saved probabilities. For the
hierarchical model the same map is applied to each distribution the system reports: the per-task
marginals and the joint p(product, issue) used for routing. One temperature per distribution,
chosen by minimising validation negative log-likelihood; ranking within a row is unchanged.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from ..eval.hierarchy import TASKS, Hierarchy

CALIBRATED_KEYS = ("product", "issue", "subissue", "pair")


def _log(P: np.ndarray) -> np.ndarray:
    return np.log(np.clip(P.astype(np.float64), 1e-30, 1.0))


def scale(P: np.ndarray, T: float) -> np.ndarray:
    z = _log(P) / T
    return np.exp(z - logsumexp(z, axis=1, keepdims=True)).astype(np.float32)


def nll_at(L: np.ndarray, y: np.ndarray, T: float) -> float:
    z = L / T
    return float(-(z[np.arange(len(y)), y] - logsumexp(z, axis=1)).mean())


def fit_temperature(P: np.ndarray, y: np.ndarray, bounds=(0.05, 20.0)) -> float:
    keep = y >= 0
    L, yk = _log(P[keep]), y[keep]
    r = minimize_scalar(lambda lt: nll_at(L, yk, float(np.exp(lt))), bounds=tuple(np.log(bounds)),
                        method="bounded", options={"xatol": 1e-4})
    return float(np.exp(r.x))


def targets(df, h: Hierarchy) -> dict[str, np.ndarray]:
    """Gold index per distribution; -1 where the gold (product, issue) pair is not a valid pair."""
    y = {t: df[f"{t}_id"].to_numpy() for t in TASKS}
    ok = (y["product"] >= 0) & (y["issue"] >= 0)
    pair = np.full(len(df), -1)
    pair[ok] = h.pair_lookup[y["product"][ok], y["issue"][ok]]
    return {**y, "pair": pair}


def fit(probs: dict[str, np.ndarray], df, h: Hierarchy) -> dict[str, float]:
    y = targets(df, h)
    return {k: fit_temperature(probs[k], y[k]) for k in CALIBRATED_KEYS if k in probs}


def apply(probs: dict[str, np.ndarray], temps: dict[str, float]) -> dict[str, np.ndarray]:
    """Calibrated copy. The triple joint (not used for decisions) is left as it is."""
    return {k: scale(v, temps[k]) if k in temps else v for k, v in probs.items()}
