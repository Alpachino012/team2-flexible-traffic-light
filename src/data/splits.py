"""Evaluation sets as DataFrames, plus the test-access guard.

    name       source                                          labels
    train      main.parquet, split == train                    product / issue / sub-issue
    val        main.parquet, split == val (Dec 2017)           product / issue / sub-issue
    test       main.parquet, split == test (Jan-Apr 2018)      product / issue / sub-issue   needs final=True
    ood_val    ood.parquet,  split == val                      none (product held out of training)
    ood_test   ood.parquet,  split == test                     none                          needs final=True
    old_era    old_era.parquet (2015-03 .. 2017-04)            product only (harmonised to the new names)

Every read of a test-period set is appended to runs/test_access.log, so the record shows the
test split was scored once, at the end. Smoke mode (pipeline tests on a laptop) never reads the
test months: "test" becomes a sample of the last four training months and "ood_test" a sample
of training-period OOD rows.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from ..eval.hierarchy import TASKS
from ..utils import ROOT, load_config, load_json, resolve

TEST_SETS = ("test", "ood_test")
EVAL_SETS = ("train", "val", "test", "ood_val", "ood_test", "old_era")
MAIN_COLS = ["complaint_id", "date", "month", "split", "text", "tags", *(f"{t}_id" for t in TASKS),
             *(f"{t}_label" for t in TASKS)]


def processed_dir(data_config: str = "configs/data.yaml"):
    return resolve(load_config(data_config)["paths"]["processed_dir"])


def log_test_access(name: str, n: int, note: str = "") -> None:
    path = ROOT / "runs" / "test_access.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{name}\t{n} rows\t{note}\t{' '.join(sys.argv)}\n")


def _sample(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    if n is None or len(df) <= n:
        return df.reset_index(drop=True)
    return df.sample(n=n, random_state=seed).sort_values("date").reset_index(drop=True)


def load_set(name: str, data_config: str = "configs/data.yaml", final: bool = False, smoke: bool = False,
             smoke_rows: int = 256, seed: int = 0, columns: list[str] | None = None) -> pd.DataFrame:
    """Rows of one evaluation set, sorted by date. Label-id columns are -1 where unknown."""
    if name not in EVAL_SETS:
        raise ValueError(f"unknown set {name!r}; choose from {EVAL_SETS}")
    if name in TEST_SETS and not (final or smoke):
        raise PermissionError(f"{name} is the held-out test period: pass --final (score it once, at the end)")
    pdir = processed_dir(data_config)
    label_maps = load_json(pdir / "label_maps.json")
    n = smoke_rows if smoke else None

    if name in ("train", "val", "test"):
        df = pd.read_parquet(pdir / "main.parquet", columns=columns or MAIN_COLS)
        if smoke and name == "test":  # stand-in: the last four training months
            months = sorted(df.loc[df["split"] == "train", "month"].unique())[-4:]
            df = df[(df["split"] == "train") & df["month"].isin(months)]
        else:
            df = df[df["split"] == name]
        out = _sample(df, n, seed)
    elif name in ("ood_val", "ood_test"):
        df = pd.read_parquet(pdir / "ood.parquet", columns=["complaint_id", "date", "month", "split", "text", "tags"])
        want = "train" if (smoke and name == "ood_test") else name.split("_")[1]
        out = _sample(df[df["split"] == want], n, seed)
        for t in TASKS:
            out[f"{t}_id"] = -1
    else:  # old_era
        df = pd.read_parquet(pdir / "old_era.parquet",
                             columns=["complaint_id", "date", "month", "text", "tags", "product_h"])
        out = _sample(df, n * 4 if n else None, seed)
        pid = {p: i for i, p in enumerate(label_maps["product"])}
        out["product_id"] = out["product_h"].map(pid).fillna(-1).astype(np.int64)
        out["issue_id"] = -1
        out["subissue_id"] = -1
    if name in TEST_SETS and not smoke:
        log_test_access(name, len(out))
    return out


def labels_table(data_config: str = "configs/data.yaml") -> pd.DataFrame:
    """Labels and metadata (no text) for every complaint in every set, indexed by complaint_id."""
    pdir = processed_dir(data_config)
    label_maps = load_json(pdir / "label_maps.json")
    main = pd.read_parquet(pdir / "main.parquet", columns=[c for c in MAIN_COLS if c != "text"])
    main["set"] = main["split"]
    ood = pd.read_parquet(pdir / "ood.parquet", columns=["complaint_id", "date", "month", "split", "tags"])
    ood["set"] = "ood_" + ood["split"]
    old = pd.read_parquet(pdir / "old_era.parquet", columns=["complaint_id", "date", "month", "tags", "product_h"])
    pid = {p: i for i, p in enumerate(label_maps["product"])}
    old["product_id"] = old["product_h"].map(pid).fillna(-1).astype(np.int64)
    old["set"] = "old_era"
    old["is_ood_product"] = old["product_h"].isin(label_maps["ood_products"])
    tab = pd.concat([main, ood, old.drop(columns="product_h")], ignore_index=True)
    for t in TASKS:
        tab[f"{t}_id"] = tab[f"{t}_id"].fillna(-1).astype(np.int64)
    tab["is_ood_product"] = tab["is_ood_product"].fillna(False).astype(bool) | tab["set"].str.startswith("ood_")
    if tab["complaint_id"].duplicated().any():
        raise ValueError("complaint_id is not unique across main / ood / old_era")
    return tab.set_index("complaint_id")


def align(table: pd.DataFrame, complaint_id: np.ndarray) -> pd.DataFrame:
    """Rows of `labels_table` in the order of a prediction bundle."""
    return table.loc[complaint_id].reset_index()
