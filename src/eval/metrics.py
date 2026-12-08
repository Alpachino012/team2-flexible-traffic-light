"""Metric primitives: classification quality, calibration, selective prediction.

All functions take integer labels `y` (n,) and probabilities `probs` (n, C).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


def classification(y: np.ndarray, probs: np.ndarray, class_names: list[str] | None = None) -> dict:
    n_classes = probs.shape[1]
    pred = probs.argmax(1)
    labels = np.arange(n_classes)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    present = s > 0  # macro-F1 over classes that occur in this split
    out = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f[present].mean()) if present.any() else 0.0,
        "weighted_f1": float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0)),
    }
    if class_names is not None:
        out["per_class"] = {
            class_names[c]: {"precision": float(p[c]), "recall": float(r[c]), "f1": float(f[c]), "support": int(s[c])}
            for c in labels
        }
    return out


def entropy(probs: np.ndarray) -> np.ndarray:
    return -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(1)


def ece_conf(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error of any confidence score against 0/1 correctness, equal-width bins."""
    idx = np.clip(np.digitize(conf, np.linspace(0, 1, n_bins + 1)[1:-1], right=True), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def ece(y: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Top-label expected calibration error with equal-width confidence bins."""
    return ece_conf(probs.max(1), probs.argmax(1) == y, n_bins)


def brier_conf(conf: np.ndarray, correct: np.ndarray) -> float:
    """Brier score of a binary 'this decision is right' forecast."""
    return float(((conf - correct.astype(float)) ** 2).mean())


def reliability_bins(y: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> dict:
    return reliability_conf(probs.max(1), probs.argmax(1) == y, n_bins)


def reliability_conf(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> dict:
    idx = np.clip(np.digitize(conf, np.linspace(0, 1, n_bins + 1)[1:-1], right=True), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append({"bin": b, "count": int(m.sum()),
                     "confidence": float(conf[m].mean()) if m.any() else None,
                     "accuracy": float(correct[m].mean()) if m.any() else None})
    return {"n_bins": n_bins, "bins": rows}


def brier(y: np.ndarray, probs: np.ndarray) -> float:
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((probs - onehot) ** 2).sum(1).mean())


def nll(y: np.ndarray, probs: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def calibration(y: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> dict:
    return {"ece": ece(y, probs, n_bins), "brier": brier(y, probs), "nll": nll(y, probs),
            "mean_confidence": float(probs.max(1).mean()), "mean_entropy": float(entropy(probs).mean())}


# ---- selective prediction ---------------------------------------------------------

def risk_coverage_curve(confidence: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Accept the k most confident cases, k = 1..n. Returns (coverage, selective risk)."""
    order = np.argsort(-confidence, kind="stable")
    c = correct[order].astype(float)
    k = np.arange(1, len(c) + 1)
    return k / len(c), 1.0 - np.cumsum(c) / k


def selective(confidence: np.ndarray, correct: np.ndarray,
              coverages=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0), max_risks=(0.01, 0.02, 0.03, 0.05, 0.10)) -> dict:
    cov, risk = risk_coverage_curve(confidence, correct)
    n = len(cov)
    err = 1.0 - correct.mean()
    # AURC of a perfect ranking (all errors last): used for excess-AURC
    aurc_opt = err + (1 - err) * np.log(1 - err) if 0 < err < 1 else 0.0
    aurc = float(risk.mean())
    return {
        "aurc": aurc,
        "e_aurc": float(aurc - aurc_opt),
        "risk_at_coverage": {str(c): float(risk[max(int(np.ceil(c * n)) - 1, 0)]) for c in coverages},
        # largest automation coverage whose selective error stays <= r
        "coverage_at_risk": {str(r): float(cov[risk <= r].max()) if (risk <= r).any() else 0.0 for r in max_risks},
    }


def downsample_curve(cov: np.ndarray, risk: np.ndarray, points: int = 200) -> dict:
    idx = np.unique(np.linspace(0, len(cov) - 1, points).astype(int))
    return {"coverage": cov[idx].round(5).tolist(), "risk": risk[idx].round(5).tolist()}
