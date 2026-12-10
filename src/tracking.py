"""Minimal file-based experiment tracking (committed under runs/ as the tracked-runs record).

Each run directory gets:
  config.json        resolved config + environment info
  log.jsonl          one JSON line per logged event (grid points, epochs, ...)
  metrics_<split>.json
and a headline row is appended to runs/leaderboard_<split>.csv.
"""
from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from .utils import ROOT, save_json


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


class Run:
    def __init__(self, run_dir: str | Path, name: str, config: dict):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        save_json({"name": name, "config": config, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "python": sys.version.split()[0], "platform": platform.platform(),
                   "git_commit": _git_commit()}, self.dir / "config.json")

    @classmethod
    def open(cls, run_dir: str | Path) -> Run:
        """Attach to an existing run (e.g. to add a re-scored variant) without rewriting its config."""
        self = cls.__new__(cls)
        self.dir = Path(run_dir)
        with open(self.dir / "config.json", encoding="utf-8") as f:
            self.name = json.load(f)["name"]
        return self

    def log(self, **event) -> None:
        with open(self.dir / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.strftime("%H:%M:%S"), **event}, default=float) + "\n")

    def save_metrics(self, split: str, metrics: dict, headline: dict | None = None, variant: str | None = None) -> None:
        """`variant` names a re-scoring of the same model (e.g. "hdec" = hierarchy-constrained
        decoding): metrics_<split>_<variant>.json and leaderboard row "<run>+<variant>"."""
        save_json(metrics, self.dir / f"metrics_{split}{'_' + variant if variant else ''}.json")
        if headline:
            name = f"{self.name}+{variant}" if variant else self.name
            path = ROOT / "runs" / f"leaderboard_{split}.csv"
            row = {"run": name, "time": time.strftime("%Y-%m-%d %H:%M"), **headline}
            rows = []
            if path.exists():
                with open(path, newline="", encoding="utf-8") as f:
                    rows = [r for r in csv.DictReader(f) if r["run"] != name]  # latest wins
            rows.append(row)
            fields = list(dict.fromkeys(k for r in rows for k in r))
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
