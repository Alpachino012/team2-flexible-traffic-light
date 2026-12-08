"""E8: out-of-distribution scores and detection metrics. Every score is "higher = more unusual".

  msp_product / msp_routing   1 - max probability (Hendrycks & Gimpel, 2017)
  energy                      -logsumexp(product logits) (Liu et al., 2020)
  mahalanobis                 min over products of the Mahalanobis distance of the pooled embedding
                              to the class mean, tied covariance fitted on train (Lee et al., 2018)
  rel_mahalanobis             the same minus the distance under one background Gaussian
                              (Ren et al., 2021), aimed at near-OOD inputs
  entropy_routing             predictive entropy of p(product, issue)
  mi_routing                  mutual information (ensemble or MC dropout disagreement)
The held-out product ("Money transfer, virtual currency, or money service") is the OOD set. The
score used by the deployed review gate is chosen on the December rows (validation period), and its
threshold is a quantile of validation in-distribution scores; the test period only reports.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


class Mahalanobis:
    def __init__(self, emb: np.ndarray, y: np.ndarray, n_classes: int, ridge: float = 1e-6):
        X = emb.astype(np.float64)
        self.mu = np.stack([X[y == c].mean(0) if (y == c).any() else X.mean(0) for c in range(n_classes)])
        R = X - self.mu[y]
        cov = R.T @ R / len(X)
        self.P = np.linalg.inv(cov + ridge * np.trace(cov) / len(cov) * np.eye(len(cov)))
        self.mu0 = X.mean(0)
        R0 = X - self.mu0
        cov0 = R0.T @ R0 / len(X)
        self.P0 = np.linalg.inv(cov0 + ridge * np.trace(cov0) / len(cov0) * np.eye(len(cov0)))

    @staticmethod
    def _dist(X: np.ndarray, mu: np.ndarray, P: np.ndarray) -> np.ndarray:
        XP = X @ P
        return (XP * X).sum(1)[:, None] - 2 * XP @ mu.T + ((mu @ P) * mu).sum(1)[None]

    def score(self, emb: np.ndarray, chunk: int = 8192) -> dict[str, np.ndarray]:
        md, rmd = [], []
        for s in range(0, len(emb), chunk):
            X = emb[s:s + chunk].astype(np.float64)
            d = self._dist(X, self.mu, self.P)
            d0 = self._dist(X, self.mu0[None], self.P0)[:, 0]
            md.append(d.min(1))
            rmd.append((d - d0[:, None]).min(1))
        return {"mahalanobis": np.concatenate(md), "rel_mahalanobis": np.concatenate(rmd)}

    def state(self) -> dict[str, np.ndarray]:
        return {"mu": self.mu.astype(np.float32), "P": self.P.astype(np.float32),
                "mu0": self.mu0.astype(np.float32), "P0": self.P0.astype(np.float32)}

    @classmethod
    def from_state(cls, st: dict) -> Mahalanobis:
        self = cls.__new__(cls)
        self.mu, self.P = st["mu"].astype(np.float64), st["P"].astype(np.float64)
        self.mu0, self.P0 = st["mu0"].astype(np.float64), st["P0"].astype(np.float64)
        return self


def detection(id_scores: np.ndarray, ood_scores: np.ndarray, tpr: float = 0.95) -> dict:
    """OOD = positive class. AUROC, AUPR and the false-positive rate at `tpr` recall of OOD."""
    y = np.r_[np.zeros(len(id_scores)), np.ones(len(ood_scores))]
    s = np.r_[id_scores, ood_scores]
    thr = np.quantile(ood_scores, 1 - tpr)
    return {"auroc": float(roc_auc_score(y, s)), "aupr": float(average_precision_score(y, s)),
            f"fpr@{int(tpr * 100)}tpr": float((id_scores >= thr).mean()),
            "n_id": int(len(id_scores)), "n_ood": int(len(ood_scores))}


def roc_points(id_scores: np.ndarray, ood_scores: np.ndarray, points: int = 200) -> dict:
    y = np.r_[np.zeros(len(id_scores)), np.ones(len(ood_scores))]
    fpr, tpr, _ = roc_curve(y, np.r_[id_scores, ood_scores])
    idx = np.unique(np.linspace(0, len(fpr) - 1, points).astype(int))
    return {"fpr": fpr[idx].round(5).tolist(), "tpr": tpr[idx].round(5).tolist()}
