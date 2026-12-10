"""Exact + near-duplicate clustering of complaint narratives.

Many complaints are filed with identical or lightly edited text against several
companies (typically all three credit bureaus on the same day), and some templates
recur hundreds of times. Left in place they inflate scores when a copy lands in
both training and test.
"""
from __future__ import annotations

import numpy as np
from datasketch import LeanMinHash, MinHash, MinHashLSH

from .clean import dedup_key


class _UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)

    def find(self, i: int) -> int:
        root = i
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[i] != root:  # path compression
            self.parent[i], i = root, self.parent[i]
        return int(root)

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # keep the smaller index as root so the root is the earliest document
            # when the input is sorted chronologically
            lo, hi = (ra, rb) if ra < rb else (rb, ra)
            self.parent[hi] = lo


def duplicate_clusters(
    texts: list[str],
    threshold: float = 0.8,
    num_perm: int = 128,
    shingle_size: int = 5,
    seed: int = 1,
    log_every: int = 50_000,
    logger=None,
) -> tuple[np.ndarray, dict]:
    """Cluster documents that are exact (normalised) or near (MinHash Jaccard) duplicates.

    Returns an array of cluster roots, one per document. If `texts` is sorted
    chronologically, each root is the index of the earliest member of its cluster.
    """
    n = len(texts)
    keys = [dedup_key(t) for t in texts]
    uf = _UnionFind(n)

    # 1) exact duplicates of the normalised key (also covers very short texts)
    first_of_key: dict[str, int] = {}
    n_exact = 0
    for i, k in enumerate(keys):
        j = first_of_key.get(k)
        if j is None:
            first_of_key[k] = i
        else:
            uf.union(j, i)
            n_exact += 1

    # 2) near duplicates among the distinct keys, via MinHash LSH on word shingles
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    sigs: dict[int, LeanMinHash] = {}
    n_near_pairs = 0
    for c, i in enumerate(sorted(first_of_key.values())):
        words = keys[i].split()
        if len(words) < shingle_size:
            continue  # too short for shingles: exact match only
        shingles = {" ".join(words[j : j + shingle_size]) for j in range(len(words) - shingle_size + 1)}
        m = MinHash(num_perm=num_perm, seed=seed)
        m.update_batch([s.encode("utf-8") for s in shingles])
        lm = LeanMinHash(m)
        for j in lsh.query(lm):
            if lm.jaccard(sigs[j]) >= threshold:  # verify LSH candidates
                uf.union(j, i)
                n_near_pairs += 1
        lsh.insert(i, lm)
        sigs[i] = lm
        if logger and log_every and (c + 1) % log_every == 0:
            logger.info("minhash: %d / %d distinct texts", c + 1, len(first_of_key))

    roots = np.array([uf.find(i) for i in range(n)])
    info = {
        "n_docs": n,
        "n_distinct_normalised": len(first_of_key),
        "n_exact_duplicate_rows": n_exact,
        "n_near_duplicate_pairs_verified": n_near_pairs,
        "n_clusters": int(len(np.unique(roots))),
    }
    return roots, info
