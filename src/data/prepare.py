"""Build the processed datasets from the raw CFPB CSV.

    python -m src.data.prepare --config configs/data.yaml

Outputs (paths.processed_dir):
  main.parquet      new-taxonomy era, in-distribution products, deduplicated, with `split`
  ood.parquet       new-taxonomy era, held-out product(s): near-OOD evaluation set
  old_era.parquet   pre-taxonomy-change narratives with harmonised product (drift extension)
  label_maps.json   label spaces + hierarchy pairs/triples (all fitted on train only)
and paths.stats_dir/prepare_stats.json with every count the report needs.

Leakage guard: post-outcome fields (company response, timely response, public
response, date sent to company) are never loaded. "Consumer disputed?" is not
present in this export.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from ..utils import get_logger, load_config, resolve, save_json, set_seed
from .clean import clean_text
from .dedup import duplicate_clusters
from .labels import apply_label_space, build_label_space, harmonize_product, hierarchy_from_train

log = get_logger("prepare")

# Only fields available when a complaint first arrives are loaded.
RAW_COLS = {
    "Date received": "date",
    "Product": "product",
    "Sub-product": "sub_product",
    "Issue": "issue",
    "Sub-issue": "sub_issue",
    "Consumer complaint narrative": "narrative",
    "Company": "company",
    "State": "state",
    "Tags": "tags",
    "Complaint ID": "complaint_id",
}
EXCLUDED_POST_OUTCOME = [
    "Company public response",
    "Company response to consumer",
    "Timely response?",
    "Date sent to company",
]


def load_raw(path, stats: dict) -> pd.DataFrame:
    chunks, n_total, by_year_all = [], 0, pd.Series(dtype="int64")
    for ch in pd.read_csv(
        path, usecols=list(RAW_COLS), dtype=str, keep_default_na=False, na_values=[""], chunksize=200_000
    ):
        n_total += len(ch)
        by_year_all = by_year_all.add(ch["Date received"].str[:4].value_counts(), fill_value=0)
        chunks.append(ch[ch["Consumer complaint narrative"].notna()])
    df = pd.concat(chunks, ignore_index=True).rename(columns=RAW_COLS)
    df["date"] = pd.to_datetime(df["date"])
    df["complaint_id"] = df["complaint_id"].astype("int64")
    by_year_narr = df["date"].dt.year.astype(str).value_counts()
    stats["raw"] = {
        "n_rows": n_total,
        "n_with_narrative": len(df),
        "n_without_narrative_excluded": n_total - len(df),
        "first_narrative_date": str(df["date"].min().date()),
        "last_date": str(df["date"].max().date()),
        "rows_by_year": {y: {"all": int(by_year_all[y]), "with_narrative": int(by_year_narr.get(y, 0))}
                         for y in sorted(by_year_all.index)},
        "excluded_post_outcome_columns": EXCLUDED_POST_OUTCOME,
    }
    return df


def assign_split(dates: pd.Series, cfg: dict) -> np.ndarray:
    s = cfg["splits"]
    return np.select(
        [dates <= s["train_end"], dates <= s["val_end"], dates <= s["test_end"]],
        ["train", "val", "test"],
        default="unused",
    )


def dedup_era(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the chronologically first member of each duplicate cluster (d must be sorted)."""
    rank = d.groupby("cluster_id").cumcount()
    return d[rank == 0].copy(), d[rank > 0].copy()


def main(config_path: str) -> None:
    t0 = time.time()
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    out_dir = resolve(cfg["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict = {"config": cfg}

    # ---- load ---------------------------------------------------------------
    df = load_raw(resolve(cfg["paths"]["raw_csv"]), stats)
    log.info("loaded %d rows, %d with narrative", stats["raw"]["n_rows"], len(df))
    df = df.sort_values(["date", "complaint_id"], kind="stable").reset_index(drop=True)

    # ---- clean --------------------------------------------------------------
    df["text"] = df["narrative"].map(clean_text)
    df["n_words"] = df["text"].str.split().str.len().astype("int32")
    short = df["n_words"] < cfg["text"]["min_words"]
    stats["clean"] = {"dropped_too_short": int(short.sum()), "min_words": cfg["text"]["min_words"]}
    df = df[~short].reset_index(drop=True).drop(columns="narrative")
    log.info("cleaned text; dropped %d very short narratives", short.sum())

    # ---- duplicate clusters (over all narratives, chronological order) -------
    dc = cfg["dedup"]
    roots, info = duplicate_clusters(
        df["text"].tolist(), threshold=dc["minhash_threshold"], num_perm=dc["num_perm"],
        shingle_size=dc["shingle_size"], seed=cfg["seed"], logger=log,
    )
    df["cluster_id"] = df["complaint_id"].to_numpy()[roots]  # id of the earliest member
    stats["dedup_clusters"] = info
    log.info("dedup clusters: %s", info)

    cut = pd.Timestamp(cfg["taxonomy"]["new_taxonomy_start"])
    df["era"] = np.where(df["date"] >= cut, "new", "old")
    old_clusters = set(df.loc[df["era"] == "old", "cluster_id"])

    # ---- new-taxonomy era: split, dedup, OOD hold-out ------------------------
    new = df[df["era"] == "new"].copy()
    new["split"] = assign_split(new["date"], cfg)
    new = new[new["split"] != "unused"]
    new["month"] = new["date"].dt.strftime("%Y-%m")
    new["seen_in_old_era"] = new["cluster_id"].isin(old_clusters)
    n_before = new["split"].value_counts()
    new, dropped = dedup_era(new)
    first_split = new.set_index("cluster_id")["split"]
    dropped["first_split"] = dropped["cluster_id"].map(first_split)
    stats["dedup_new_era"] = {
        "rows_before": {k: int(v) for k, v in n_before.items()},
        "rows_dropped": len(dropped),
        "dropped_by_split": {
            s: {"within_split": int(((g["first_split"] == s)).sum()),
                "copy_of_earlier_split": int((g["first_split"] != s).sum())}
            for s, g in dropped.groupby("split")
        },
        "dropped_with_label_conflict_vs_kept": int(
            (dropped["issue"] != dropped["cluster_id"].map(new.set_index("cluster_id")["issue"])).sum()
        ),
    }
    log.info("new era dedup: dropped %d rows", len(dropped))

    ood_products = cfg["ood"]["holdout_products"]
    is_ood = new["product"].isin(ood_products)
    ood, main_df = new[is_ood].copy(), new[~is_ood].copy()

    # ---- labels (fitted on train only) --------------------------------------
    lc = cfg["labels"]
    other, none = lc["other_label"], lc["none_label"]
    for d in (main_df, ood):
        d["sub_issue_filled"] = d["sub_issue"].fillna(none)
    train = main_df[main_df["split"] == "train"]
    classes = {
        "product": build_label_space(train["product"]),
        "issue": build_label_space(train["issue"], lc["min_count_issue"], other),
        "subissue": build_label_space(train["sub_issue_filled"], lc["min_count_subissue"], other),
    }
    src_col = {"product": "product", "issue": "issue", "subissue": "sub_issue_filled"}
    for task, cl in classes.items():
        lab = apply_label_space(main_df[src_col[task]], cl, other)
        if lab.isna().any():
            raise ValueError(f"{task}: {lab.isna().sum()} val/test labels unseen in train and no '{other}' class")
        main_df[f"{task}_label"] = lab
        main_df[f"{task}_id"] = lab.map({c: i for i, c in enumerate(cl)}).astype("int16")
    main_df = main_df.drop(columns="sub_issue_filled")

    hierarchy = hierarchy_from_train(main_df[main_df["split"] == "train"])
    valid_pi = {(p, i) for p, i, _ in hierarchy["product_issue"]}
    valid_pis = {(p, i, s) for p, i, s, _ in hierarchy["product_issue_subissue"]}

    label_stats = {}
    for task, cl in classes.items():
        col = f"{task}_label"
        label_stats[task] = {
            "n_classes": len(cl),
            "rows_mapped_to_other": {s: int((g[col] == other).sum()) for s, g in main_df.groupby("split")},
            "counts_by_split": {s: g[col].value_counts().to_dict() for s, g in main_df.groupby("split")},
        }
    coverage = {}
    for s, g in main_df.groupby("split"):
        pi = list(zip(g["product_label"], g["issue_label"]))
        pis = list(zip(g["product_label"], g["issue_label"], g["subissue_label"]))
        coverage[s] = {
            "product_issue_pair_seen_in_train": float(np.mean([x in valid_pi for x in pi])),
            "full_triple_seen_in_train": float(np.mean([x in valid_pis for x in pis])),
        }
    stats["labels"] = label_stats
    stats["hierarchy"] = {
        "n_valid_product_issue_pairs": len(valid_pi),
        "n_valid_triples": len(valid_pis),
        "coverage_of_true_labels": coverage,
    }

    # ---- old era (product-level, harmonised) --------------------------------
    old = df[df["era"] == "old"].copy()
    old["product_h"] = [harmonize_product(p, s) for p, s in zip(old["product"], old["sub_product"])]
    n_unmapped = int(old["product_h"].isna().sum())
    old = old[old["product_h"].notna()]
    old, old_dropped = dedup_era(old)
    old["month"] = old["date"].dt.strftime("%Y-%m")
    stats["old_era"] = {
        "rows_kept": len(old),
        "rows_unmapped_product_excluded": n_unmapped,
        "rows_dropped_duplicates": len(old_dropped),
        "product_h_counts": old["product_h"].value_counts().to_dict(),
    }

    # ---- write ----------------------------------------------------------------
    meta_cols = ["company", "state", "tags", "cluster_id", "seen_in_old_era"]
    main_cols = ["complaint_id", "date", "month", "split", "text", "n_words",
                 "product", "sub_product", "issue", "sub_issue",
                 "product_label", "issue_label", "subissue_label",
                 "product_id", "issue_id", "subissue_id", *meta_cols]
    main_df[main_cols].to_parquet(out_dir / "main.parquet", index=False)
    ood[["complaint_id", "date", "month", "split", "text", "n_words", "product", "sub_product",
         "issue", "sub_issue", *meta_cols]].to_parquet(out_dir / "ood.parquet", index=False)
    old[["complaint_id", "date", "month", "text", "n_words", "product", "sub_product", "product_h",
         "issue", "sub_issue", "company", "state", "tags", "cluster_id"]].to_parquet(
        out_dir / "old_era.parquet", index=False)
    save_json({**classes, "other_label": other, "none_label": none, "hierarchy": hierarchy,
               "ood_products": ood_products, "splits": cfg["splits"]}, out_dir / "label_maps.json")

    stats["final"] = {
        "main_split_sizes": main_df["split"].value_counts().to_dict(),
        "main_rows_by_month": main_df.groupby(["month", "split"]).size().rename("n").reset_index()
                                     .to_dict(orient="records"),
        "ood_split_sizes": ood["split"].value_counts().to_dict(),
        "old_era_rows": len(old),
        "words_quantiles_main": main_df["n_words"].quantile([.5, .75, .9, .95, .99]).round(0).to_dict(),
        "runtime_sec": round(time.time() - t0, 1),
    }
    save_json(stats, resolve(cfg["paths"]["stats_dir"]) / "prepare_stats.json")
    log.info("main splits: %s", stats["final"]["main_split_sizes"])
    log.info("ood: %s | old era: %d | classes: %s", stats["final"]["ood_split_sizes"], len(old),
             {k: len(v) for k, v in classes.items()})
    log.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    main(ap.parse_args().config)
