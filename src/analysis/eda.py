"""Exploratory analysis: report figures + Markdown tables (the figures' table view).

    python -m src.analysis.eda

Reads data/processed/* and runs/data/*.json written by `src.data.prepare`.
Writes report/figures/eda_*.{pdf,png} and runs/data/eda_summary.md.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..utils import get_logger, load_config, load_json, resolve

log = get_logger("eda")

# Reference data-viz palette (light mode, fixed slot order; validated set).
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#b5b5b5"  # de-emphasised data (not a categorical slot)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

SHORT = {
    "Credit reporting, credit repair services, or other personal consumer reports": "Credit reporting",
    "Debt collection": "Debt collection",
    "Mortgage": "Mortgage",
    "Credit card or prepaid card": "Credit/prepaid card",
    "Checking or savings account": "Checking/savings",
    "Student loan": "Student loan",
    "Vehicle loan or lease": "Vehicle loan/lease",
    "Payday loan, title loan, or personal loan": "Payday/personal loan",
    "Money transfer, virtual currency, or money service": "Money transfer (OOD)",
}


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 7, "figure.dpi": 150, "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })


def _save(fig, out_dir, name):
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    log.info("wrote %s", name)


def fig_timeline(main, old, cut, out_dir):
    """Monthly narrative volume after dedup, coloured by the role each month plays."""
    old_m = old.groupby("month").size()
    new_m = main.groupby(["month", "split"]).size().unstack(fill_value=0)
    months = sorted(set(old_m.index) | set(new_m.index))
    x = np.arange(len(months))
    fig, ax = plt.subplots(figsize=(7.16, 2.3))
    bottom = np.zeros(len(months))
    series = [("old", "Pre-2017-04-24 taxonomy (drift extension only)", NEUTRAL)] + [
        (s, lab, SLOT[k]) for k, (s, lab) in enumerate([("train", "Train"), ("val", "Validation"), ("test", "Test")])
    ]
    for key, label, color in series:
        vals = old_m.reindex(months, fill_value=0).to_numpy() if key == "old" else \
            new_m.get(key, pd.Series(dtype=int)).reindex(months, fill_value=0).to_numpy()
        ax.bar(x, vals, bottom=bottom, color=color, width=0.82, label=label, edgecolor="white", linewidth=0.5)
        bottom += vals
    k = months.index(cut.strftime("%Y-%m"))
    ax.axvline(k - 0.5, color=INK2, linewidth=0.8)
    ax.text(k - 0.8, bottom.max() * 1.0, "CFPB taxonomy change\n(2017-04-24)", fontsize=7, color=INK2,
            va="top", ha="right")
    ax.set_ylim(0, bottom.max() * 1.08)
    ticks = [i for i, m in enumerate(months) if m.endswith(("-01", "-07"))]
    ax.set_xticks(ticks, [months[i] for i in ticks])
    ax.set_xlim(-0.7, len(months) - 0.3)
    ax.set_ylabel("Narratives per month")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, borderaxespad=0.2)
    ax.set_title("Complaint narratives over time and the chronological split (after de-duplication)",
                 loc="left", pad=18)
    _save(fig, out_dir, "eda_timeline_splits")


def fig_labels(main, out_dir):
    train = main[main["split"] == "train"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.4), gridspec_kw={"width_ratios": [1, 1.1]})
    pc = train["product_label"].value_counts().sort_values()
    a.barh([SHORT.get(p, p) for p in pc.index], pc.to_numpy(), color=SLOT[0], height=0.7)
    a.set_xlabel("Training narratives")
    a.grid(axis="y", visible=False)
    a.set_title("(a) Product (8 classes)", loc="left")
    for k, (col, name) in enumerate([("issue_label", "Issue"), ("subissue_label", "Sub-issue")]):
        vc = train[col].value_counts().to_numpy()
        r = np.arange(1, len(vc) + 1)
        b.plot(r, vc, color=SLOT[k], linewidth=1.6, label=f"{name} ({len(vc)} classes)")
        b.text(r[-1] + 1.5, vc[-1], name, color=INK2, fontsize=7, va="center")
    b.set_yscale("log")
    b.set_xlabel("Class rank (by training frequency)")
    b.set_ylabel("Training narratives (log)")
    b.set_xlim(0, 125)
    b.legend(loc="upper right")
    b.set_title("(b) Long tail of issue and sub-issue labels", loc="left")
    fig.tight_layout(w_pad=2)
    _save(fig, out_dir, "eda_label_distribution")


def fig_lengths(main, tok_stats, out_dir):
    w = main.loc[main["split"] == "train", "n_words"].clip(upper=1000)
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ax.hist(w, bins=np.arange(0, 1001, 20), color=SLOT[0], edgecolor="white", linewidth=0.4)
    ratio = (tok_stats or {}).get("roberta-base", {}).get("tokens_per_word")
    if ratio:
        top = ax.get_ylim()[1]
        for t, y in ((256, 0.97), (512, 0.80)):
            ax.axvline(t / ratio, color=INK, linewidth=0.8)
            ax.text(t / ratio + 8, top * y, f"≈{t} tokens", fontsize=7, color=INK2, va="top")
    ax.set_xlabel("Words per narrative (clipped at 1,000)")
    ax.set_ylabel("Training narratives")
    ax.grid(axis="x", visible=False)
    ax.set_title("Narrative length (train)", loc="left")
    _save(fig, out_dir, "eda_length")


def fig_product_share(main, ood, old, cut, out_dir):
    """Quarterly product share 2015-2018 on the harmonised product axis (prior shift)."""
    a = pd.concat([
        old[["date", "product_h"]],
        main[["date", "product"]].rename(columns={"product": "product_h"}),
        ood[["date", "product"]].rename(columns={"product": "product_h"}),
    ], ignore_index=True)
    a["q"] = a["date"].dt.to_period("Q")
    a = a[a["q"] >= pd.Period("2015Q2")]  # 2015Q1 has only 2 weeks of narratives
    share = pd.crosstab(a["q"], a["product_h"], normalize="index")
    top = share.mean().sort_values(ascending=False).index[:4].tolist()
    share["Other products"] = share.drop(columns=top).sum(axis=1)
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    x = np.arange(len(share))
    for k, col in enumerate(top + ["Other products"]):
        ax.plot(x, share[col].to_numpy() * 100, color=SLOT[k], linewidth=1.6, marker="o", markersize=2.5,
                label=SHORT.get(col, col))
    k = list(share.index).index(pd.Period(cut, "Q"))
    ax.axvline(k, color=INK2, linewidth=0.8)
    ax.text(k + 0.15, 1, "taxonomy\nchange", fontsize=7, color=INK2, va="bottom")
    ax.set_xticks(x[::2], [str(q) for q in share.index[::2]], rotation=0, fontsize=6.5)
    ax.set_ylabel("Share of narratives (%)")
    ax.set_ylim(0, None)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=6.5)
    ax.set_title("Product mix drifts over time (harmonised products)", loc="left")
    _save(fig, out_dir, "eda_product_share")


def _md_table(df: pd.DataFrame) -> str:
    df = df.reset_index()
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)) + "\n"


def summary_md(main, ood, old, st, tok) -> str:
    r, dn = st["raw"], st["dedup_new_era"]
    lines = ["# EDA summary (generated by `python -m src.analysis.eda`)\n", "## Dataset funnel\n"]
    funnel = [
        ("Rows in CCDB export (Dec 2011 - Apr 2018)", r["n_rows"]),
        ("... with a consumer narrative (narratives published from 2015-03-19)", r["n_with_narrative"]),
        (f"... dropped: fewer than {st['clean']['min_words']} words", -st["clean"]["dropped_too_short"]),
        ("New-taxonomy era (>= 2017-04-24), before de-duplication", sum(dn["rows_before"].values())),
        ("... dropped: duplicate / near-duplicate of an earlier complaint", -dn["rows_dropped"]),
        ("... held out as OOD product(s)", -sum(st["final"]["ood_split_sizes"].values())),
        ("Main in-distribution dataset", sum(st["final"]["main_split_sizes"].values())),
        ("Old-era narratives kept for drift extension (harmonised product)", st["old_era"]["rows_kept"]),
    ]
    lines.append(_md_table(pd.DataFrame(funnel, columns=["step", "rows"]).set_index("step")))
    lines.append("\nDuplicates dropped by split (within split / copy of a complaint in an earlier split): "
                 + ", ".join(f"{s}: {v['within_split']} / {v['copy_of_earlier_split']}"
                             for s, v in dn["dropped_by_split"].items()) + "\n")

    lines.append("\n## Split sizes and date ranges\n")
    g = main.groupby("split").agg(rows=("text", "size"), first=("date", "min"), last=("date", "max"))
    g["first"], g["last"] = g["first"].dt.date, g["last"].dt.date
    g["ood_rows"] = ood.groupby("split").size()
    lines.append(_md_table(g.loc[["train", "val", "test"]]))

    lines.append("\n## Product counts by split\n")
    pc = pd.crosstab(main["product_label"].map(SHORT), main["split"])[["train", "val", "test"]]
    pc["train_share_%"] = (pc["train"] / pc["train"].sum() * 100).round(1)
    lines.append(_md_table(pc.sort_values("train", ascending=False)))

    lines.append("\n## Sub-issue availability (share of rows with no sub-issue in the taxonomy)\n")
    na = main.assign(none=main["subissue_label"] == "__none__").groupby("product_label")["none"].mean().round(3)
    lines.append(_md_table(na.rename(index=SHORT).to_frame("share_none")))
    lines.append("\nSub-issue missingness is fully determined by the (product, issue) pair "
                 "(no pair is partially missing), so `__none__` is a deterministic class.\n")

    lines.append("\n## Label spaces (fitted on train)\n")
    for t in ("product", "issue", "subissue"):
        ls = st["labels"][t]
        lines.append(f"- **{t}**: {ls['n_classes']} classes; rows mapped to `__other__`: {ls['rows_mapped_to_other']}\n")
    h = st["hierarchy"]
    lines.append(f"- valid (product, issue) pairs in train: {h['n_valid_product_issue_pairs']}; "
                 f"valid triples: {h['n_valid_triples']}\n")
    lines.append(f"- share of true test triples seen in train: "
                 f"{h['coverage_of_true_labels']['test']['full_triple_seen_in_train']:.4f}\n")

    lines.append("\n## Monthly rows (main dataset)\n")
    lines.append(_md_table(pd.crosstab(main["month"], main["split"])[["train", "val", "test"]]))

    lines.append("\n## Consumer groups (Tags) by split, for per-group evaluation\n")
    lines.append(_md_table(pd.crosstab(main["tags"].fillna("None"), main["split"])[["train", "val", "test"]]))

    lines.append("\n## Length\n")
    lines.append(f"- words (main): {st['final']['words_quantiles_main']}\n")
    for m, v in (tok or {}).items():
        if isinstance(v, dict) and "quantiles" in v:
            lines.append(f"- {m}: token quantiles {v['quantiles']}; <=256: {v['share_le_256']:.1%}, "
                         f"<=512: {v['share_le_512']:.1%}; mean len truncated at 512: "
                         f"{v['mean_len_if_truncated_512']:.0f}\n")
    return "".join(lines)


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    pdir, sdir = resolve(cfg["paths"]["processed_dir"]), resolve(cfg["paths"]["stats_dir"])
    fdir = resolve(cfg["paths"]["figures_dir"])
    fdir.mkdir(parents=True, exist_ok=True)
    main_df = pd.read_parquet(pdir / "main.parquet")
    ood = pd.read_parquet(pdir / "ood.parquet")
    old = pd.read_parquet(pdir / "old_era.parquet")
    st = load_json(sdir / "prepare_stats.json")
    tok_path = sdir / "token_lengths.json"
    tok = load_json(tok_path) if tok_path.exists() else None
    cut = pd.Timestamp(cfg["taxonomy"]["new_taxonomy_start"])

    _style()
    fig_timeline(main_df, old, cut, fdir)
    fig_labels(main_df, fdir)
    fig_lengths(main_df, tok, fdir)
    fig_product_share(main_df, ood, old, cut, fdir)
    (sdir / "eda_summary.md").write_text(summary_md(main_df, ood, old, st, tok), encoding="utf-8")
    log.info("wrote %s", sdir / "eda_summary.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    main(ap.parse_args().config)
