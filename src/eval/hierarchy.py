"""The product -> issue -> sub-issue hierarchy as index arrays, and hierarchy-constrained decoding.

The hierarchy is the set of (product, issue, sub-issue) combinations observed in TRAIN
(label_maps["hierarchy"], written by src.data.prepare).
"""
from __future__ import annotations

import numpy as np

TASKS = ("product", "issue", "subissue")


class Hierarchy:
    def __init__(self, label_maps: dict):
        idx = {t: {name: i for i, name in enumerate(label_maps[t])} for t in TASKS}
        self.n = {t: len(label_maps[t]) for t in TASKS}
        pairs = sorted({(idx["product"][p], idx["issue"][i]) for p, i, _ in label_maps["hierarchy"]["product_issue"]})
        triples = sorted({(idx["product"][p], idx["issue"][i], idx["subissue"][s])
                          for p, i, s, _ in label_maps["hierarchy"]["product_issue_subissue"]})
        pair_index = {pr: k for k, pr in enumerate(pairs)}
        missing = {(p, i) for p, i, _ in triples} - set(pairs)
        if missing:
            raise ValueError(f"{len(missing)} triples have a (product, issue) pair missing from the pair list")

        self.pairs = np.array(pairs, dtype=np.int64)                     # (n_pairs, 2)
        self.triples = np.array(triples, dtype=np.int64)                 # (n_triples, 3)
        self.triple_pair = np.array([pair_index[(p, i)] for p, i, _ in triples], dtype=np.int64)
        self.pair_lookup = np.full((self.n["product"], self.n["issue"]), -1, dtype=np.int64)
        self.pair_lookup[self.pairs[:, 0], self.pairs[:, 1]] = np.arange(len(pairs))
        self.issue_mask = self.pair_lookup >= 0                          # (n_product, n_issue)
        self.sub_mask = np.zeros((len(pairs), self.n["subissue"]), dtype=bool)
        self.sub_mask[self.triple_pair, self.triples[:, 2]] = True       # (n_pairs, n_subissue)


def constrained_marginals(probs: dict[str, np.ndarray], h: Hierarchy, chunk: int = 4096) -> dict[str, np.ndarray]:
    """Post-hoc hierarchy-constrained decoding for models with independent heads.

    Joint score of a valid triple = p(product) * p(issue) * p(sub-issue), renormalised over the
    valid triples only. Returns the per-task marginals plus the joint over valid pairs ("pair")
    and triples ("triple"), which the evaluator uses for the routing decision. Rows where every
    valid triple has zero score fall back to a uniform joint.
    """
    tp, ti, ts = h.triples.T
    n = len(probs["product"])
    out = {t: np.zeros((n, h.n[t]), dtype=np.float32) for t in TASKS}
    out["pair"] = np.zeros((n, len(h.pairs)), dtype=np.float32)
    out["triple"] = np.zeros((n, len(h.triples)), dtype=np.float32)
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        joint = (probs["product"][sl, tp].astype(np.float64) * probs["issue"][sl, ti] * probs["subissue"][sl, ts])
        z = joint.sum(1, keepdims=True)
        joint = np.divide(joint, z, out=np.full_like(joint, 1.0 / joint.shape[1]), where=z > 0)
        out["triple"][sl] = joint
        for key, col, size in [(t, c, h.n[t]) for t, c in zip(TASKS, (tp, ti, ts))] + \
                              [("pair", h.triple_pair, len(h.pairs))]:
            m = np.zeros((joint.shape[0], size))
            np.add.at(m.T, col, joint.T)  # sum the joint mass per class / per pair
            out[key][sl] = m
    return out
