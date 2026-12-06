"""Deployment note numbers: CPU latency per complaint and bundle size.

    python -m src.app.benchmark --bundle deploy/bundle --n 50     # -> runs/final/deployment.json

Times TriageSystem.analyze() (decision without and with the explanation) on validation narratives,
after one warm-up call, single-threaded settings left at the PyTorch default.
"""
from __future__ import annotations

import argparse
import platform
import time

import numpy as np
import torch

from ..data.splits import load_set
from ..utils import get_logger, resolve, save_json
from .system import TriageSystem

log = get_logger("benchmark")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="deploy/bundle")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--explain-n", type=int, default=5)
    ap.add_argument("--out", default="runs/final/deployment.json")
    a = ap.parse_args()
    t0 = time.perf_counter()
    ts = TriageSystem(a.bundle)
    load_s = time.perf_counter() - t0
    texts = load_set("val").sample(n=a.n, random_state=0)["text"].tolist()
    ts.analyze(texts[0])
    lat = [ts.analyze(t)["latency_ms"] for t in texts]
    ex = [ts.analyze(t, explain=True)["explanation_ms"] for t in texts[:a.explain_n]]
    d = resolve(a.bundle)
    size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 2**20
    params = sum(p.numel() for p in ts.models[0].parameters())
    res = {"system": ts.meta["system"], "members": len(ts.models), "params_per_member_m": round(params / 1e6, 1),
           "bundle_mb": round(size, 1), "load_seconds": round(load_s, 1),
           "latency_ms_median": float(np.median(lat)), "latency_ms_p95": float(np.percentile(lat, 95)),
           "explanation_ms_median": float(np.median(ex)) if ex else None, "n": len(lat),
           "cpu": platform.processor() or platform.machine(), "threads": torch.get_num_threads(),
           "torch": torch.__version__}
    save_json(res, resolve(a.out))
    log.info("%s", res)


if __name__ == "__main__":
    main()
