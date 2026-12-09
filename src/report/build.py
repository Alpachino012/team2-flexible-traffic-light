"""Render runs/final/results.json into the paper's tables, number macros and figures.

    python -m src.report.build            # from the committed runs/final/results.json (no GPU, no data needed)
    python -m src.report.build --pdf      # also compile report.pdf / presentation.pdf (needs latexmk or tectonic)

Writes report/generated/{numbers.tex, tab_*.tex}, report/figures/fig_*.{pdf,png} and
runs/final/summary.md. The paper and slides only \\input these files, so every number in the text
comes from the tracked results; anything not computed yet renders as a red [pending] marker.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..analysis.eda import INK2, NEUTRAL, SHORT, SLOT, _style  # noqa: E402
from ..utils import ROOT, get_logger, resolve  # noqa: E402

log = get_logger("report")
PENDING = r"\pending{}"
COLOR = {"E1": NEUTRAL,
         "E3": SLOT[0], "single": SLOT[1], "ensemble": SLOT[2], "mc": SLOT[3]}


# ---- formatting ------------------------------------------------------------------------------

def get(d, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or p not in d or d[p] is None:
            return default
        d = d[p]
    return d


def pct(x, nd: int = 1) -> str | None:
    return None if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f}"


def num(x, nd: int = 3) -> str | None:
    return None if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def cell(s) -> str:
    return "--" if s is None else str(s)


def tex_escape(s: str) -> str:
    """Escape & % _ # unless already escaped (a header may contain a ready-made percent sign)."""
    return re.sub(r"(?<!\\)([&%_#])", r"\\\1", s)


class Table:
    def __init__(self, name: str, caption: str, header: list[str], rows: list[list], wide: bool = False,
                 align: str | None = None, note: str | None = None):
        self.name, self.caption, self.header, self.rows, self.wide, self.note = name, caption, header, rows, wide, note
        self.align = align or ("l" + "r" * (len(header) - 1))

    def latex(self) -> str:
        env = "table*" if self.wide else "table"
        body = [" & ".join(tex_escape(h)
                           for h in self.header) + r" \\ \midrule"]
        for r in self.rows:
            if r == "---":
                body.append(r"\midrule")
            else:
                body.append(" & ".join(tex_escape(cell(c)) if i ==
                            0 else cell(c) for i, c in enumerate(r)) + r" \\")
        note = f"\n\\par\\smallskip{{\\footnotesize {self.note}}}" if self.note else ""
        return (f"\\begin{{{env}}}[t]\n\\centering\\footnotesize\n\\caption{{{self.caption}}}\\label{{tab:{self.name}}}\n"
                f"\\setlength{{\\tabcolsep}}{{4pt}}\n\\begin{{adjustbox}}{{max width=\\linewidth}}\n"
                f"\\begin{{tabular}}{{{self.align}}}\n\\toprule\n"
                + "\n".join(body) + f"\n\\bottomrule\n\\end{{tabular}}\n\\end{{adjustbox}}{note}\n\\end{{{env}}}\n")

    def markdown(self) -> str:
        def plain(s: str) -> str:
            return (s.replace(r"\%", "%").replace("\\ ", " ").replace(r"\pm", "±").replace("$", "")
                    .replace("--", "–").replace(r"\tau", "τ"))
        lines = ["| " + " | ".join(plain(h) for h in self.header) + " |",
                 "|" + "|".join("---" for _ in self.header) + "|"]
        lines += ["| " + " | ".join(plain(cell(c)) if c is not None else "–" for c in r) + " |"
                  for r in self.rows if r != "---"]
        return f"**{plain(self.caption)}**\n\n" + "\n".join(lines) + "\n"


# ---- tables ------------------------------------------------------------------------------------

def t_data(R) -> Table:
    d, s = R["data"], R["data"]["sizes"]
    sp = d["splits"]
    rows = [["Train", f"2017-04-24 -- {sp['train_end']}", f"{s.get('train', 0):,}", "fit all models"],
            ["Validation", f"2017-12-01 -- {sp['val_end']}",
                f"{s.get('val', 0):,}", "selection, $T$, $\\tau$, gate"],
            ["Test (4 months)", f"2018-01-01 -- {sp['test_end']}",
             f"{s.get('test', 0):,}", "scored once"],
            ["OOD, test period", "2018-01 -- 2018-04",
                f"{s.get('ood_test', 0):,}", "held-out product"],
            ["OOD, val period", "2017-12",
                f"{s.get('ood_val', 0):,}", "OOD score choice"],
            ["Old taxonomy", "2015-03 -- 2017-04", f"{s.get('old_era', 0):,}", "product drift"]]
    return Table("data", "Chronological splits after cleaning and de-duplication.",
                 ["Set", "Dates", "Rows", "Used for"], rows, align="llrl")


COMP_COLS = [("product_acc", "Prod.\\ acc"), ("product_f1", "Prod.\\ F1"), ("issue_acc", "Issue acc"),
             ("issue_f1", "Issue F1"), ("subissue_f1",
                                        "Sub F1"), ("routing_acc", "Route acc"),
             ("all3_acc", "All-3 acc"), ("valid_triple", "Valid"), ("issue_ece", "Issue ECE")]


def t_comparison(R, split: str) -> Table:
    c = get(R, "comparison", split, default={})
    rows = []
    for name, r in get(c, "rows", default={}).items():
        rows.append([name] + [pct(r.get(k)) if k !=
                    "issue_ece" else num(r.get(k)) for k, _ in COMP_COLS])
    sp = get(c, "single_seed_spread", default={})
    if sp:
        rows.append("---")
        rows.append([f"Main model, one seed: mean $\\pm$ sd over {c['n_seeds']}"] + [
            (f"{100 * sp[k]['mean']:.1f}$\\pm${100 * sp[k]['std']:.1f}" if k != "issue_ece"
             else f"{sp[k]['mean']:.3f}") if k in sp else None for k, _ in COMP_COLS])
    what = "test (Jan--Apr 2018)" if split == "test" else "validation (Dec 2017)"
    return Table(f"comparison_{split}", f"Classification on {what}. Accuracy and macro-F1 in \\%; "
                 "Route = product and issue both correct; Valid = predicted triples seen in train.",
                 ["Model"] + [h for _, h in COMP_COLS], rows, wide=True)


def t_calibration(R) -> Table:
    rows = []
    names = {"single": "Single model",
             "mc": "MC dropout", "ensemble": "Deep ensemble"}
    for key, label in names.items():
        e = get(R, "calibration", key)
        if not e:
            continue
        for tag, suffix in (("uncalibrated", ""), ("calibrated", " + TS")):
            m = get(e, "test", tag, default={})
            rows.append([label + suffix, num(e["temperatures"].get("pair"), 2) if tag == "calibrated" else "1",
                         num(get(m, "product", "ece")), num(
                             get(m, "issue", "ece")), num(get(m, "routing", "ece")),
                         num(get(m, "routing", "brier")), num(get(m, "issue", "nll"))])
    return Table("calibration", "Calibration on test; TS = temperature scaling fitted on validation "
                 "($T$ shown for the routing distribution).",
                 ["System", "$T$", "Prod.\\ ECE", "Issue ECE", "Route ECE", "Route Brier", "Issue NLL"], rows)


def t_selective(R) -> Table:
    rows = []
    for level, lname in (("product", "Product"), ("routing", "Product+issue")):
        pols = get(R, "selective", "policies", level, default={})
        for key, row in pols.items():
            if not key.endswith("/" + R["config_method"]) and key != "cost_aware":
                continue
            if key.startswith("per_product") and not key.startswith(f"per_product@{R['headline_risk']}/"):
                continue
            kind = ("global" if key.startswith("global") else "per-product" if key.startswith("per_product")
                    else "cost-aware")
            target = key.split(
                "@")[1].split("/")[0] if "@" in key else str(R["headline_risk"])
            rows.append([lname, kind, pct(float(target), 0), pct(row["val"]["coverage"]), pct(row["test"]["coverage"]),
                         pct(row["test"]["selective_risk"]), pct(get(row, "test_with_gate", "coverage"))])
        if pols:
            rows.append("---")
    if rows and rows[-1] == "---":
        rows.pop()
    return Table("selective", "Automation with thresholds chosen on validation and applied to test "
                 "(headline system). Coverage = share routed automatically; risk = error rate among them; "
                 "last column adds the OOD review gate. All values in \\%.",
                 ["Level", "Policy", "Target", "Val cov.", "Test cov.", "Test risk", "Cov.+gate"], rows, align="llrrrrr")


def t_business(R) -> Table:
    rows = []
    for level, lname in (("product", "Department (product)"), ("routing", "Product + issue")):
        h = get(R, "selective", "headline", level)
        if not h:
            continue
        for tag, key in (("", "per_10k"), (" + OOD gate", "per_10k_with_gate")):
            b = h.get(key)
            if b:
                rows.append([lname + tag, f"{b['auto_routed']:,}", f"{b['human_review']:,}", f"{b['wrong_auto_routes']:,}",
                             pct(b["selective_accuracy"])])
    return Table("business", "Simulated workload per 10,000 test-period complaints at the headline policy "
                 f"(target risk {pct(R['headline_risk'], 0)}\\%). Historical labels stand in for correct routing.",
                 ["Automation level", "Automatic", "Human review", "Wrong automatic", "Sel.\\ acc.\\ (\\%)"], rows)


OOD_NAMES = {"msp_product": "Max prob.\\ (product)", "msp_routing": "Max prob.\\ (routing)", "energy": "Energy",
             "mahalanobis": "Mahalanobis", "rel_mahalanobis": "Relative Mahalanobis",
             "entropy_routing_single": "Entropy (single)", "entropy_routing": "Entropy (ensemble)",
             "mi_routing": "Mutual inf.\\ (ensemble)", "mi_routing_mc": "Mutual inf.\\ (MC dropout)"}


def t_ood(R) -> Table:
    o = get(R, "ood", default={})
    gate = get(o, "gate", "score")
    rows = []
    for k, name in OOD_NAMES.items():
        t, v = get(o, "test_period", k), get(o, "val_period", k)
        if t is None and v is None:
            continue
        rows.append([name + (" (gate)" if k == gate else ""), num(get(v, "auroc")), num(get(t, "auroc")),
                     num(get(t, "aupr")), pct(get(t, "fpr@95tpr"))])
    return Table("ood", "Detecting the held-out product. Val AUROC (Dec 2017) chooses the gate score; "
                 "test-period columns report. FPR@95 = in-distribution complaints flagged when 95\\% of OOD ones are (\\%).",
                 ["Score", "Val AUROC", "AUROC", "AUPR", "FPR@95"], rows)


def t_drift(R) -> Table:
    rows = []
    for m, r in get(R, "drift", "monthly", default={}).items():
        rows.append([m + (" (val)" if m == "2017-12" else ""), f"{r['n']:,}", pct(r.get("routing_acc")),
                     pct(r.get("mean_route_conf")), num(
                         r.get("routing_ece")), pct(r.get("issue_f1")),
                     pct(r.get("coverage")), pct(r.get("selective_risk")), pct(r.get("gate_flag_rate"))])
    return Table("drift", "Month by month (headline system, validation-fixed temperature and threshold). Conf.\\ = mean "
                 "routing confidence, a label-free estimate of accuracy.",
                 ["Month", "n", "Route acc", "Conf.", "ECE", "Issue F1", "Cov.", "Risk", "OOD flag"], rows)


def t_al(R) -> Table:
    curves = get(R, "active_learning", "curves", default={})
    budgets = sorted({c["n_labeled"] for cur in curves.values() for c in cur})
    rows = []
    for n in budgets:
        row = [f"{n:,}"]
        for strat in ("random", "entropy", "margin"):
            if strat not in curves:
                continue
            c = next((c for c in curves[strat] if c["n_labeled"] == n), None)
            row.append(
                f"{100 * c['mean_macro_f1']['mean']:.1f}$\\pm${100 * c['mean_macro_f1']['std']:.1f}" if c else None)
        rows.append(row)
    strats = [s for s in ("random", "entropy", "margin") if s in curves]
    return Table("al", "Active learning: validation mean macro-F1 (\\%, mean $\\pm$ sd over seeds) after each round.",
                 ["Labelled"] + [s.capitalize() for s in strats], rows)


def t_retraining(R) -> Table:
    rows = []
    for m, r in get(R, "retraining", "months", default={}).items():
        rows.append([m, f"{r['n_new_labelled']:,}", pct(get(r, "static", "routing_acc")), pct(get(r, "updated", "routing_acc")),
                     pct(get(r, "static", "issue_macroF1")), pct(get(r, "updated", "issue_macroF1"))])
    return Table("retraining", "Periodic retraining: the deployed model (static) vs the same model updated on all "
                 "labelled months before the scored month (\\%).",
                 ["Month", "New labels", "Route static", "Route updated", "Issue F1 static", "Issue F1 updated"], rows)


def t_ablation(R) -> Table:
    t = get(R, "comparison", "test", "rows", default={})
    cal = get(R, "calibration", default={})
    sel = get(R, "selective", "aurc", default={})
    al = get(R, "active_learning", default={})
    rows = [["Single- vs multi-task", "Issue macro-F1", pct(get(t, "E3 DeBERTa-v3 issue only", "issue_f1")),
             pct(get(t, "E3 DeBERTa-v3 multi-task", "issue_f1"))],
            ["Independent vs hierarchical", "Valid triples", pct(get(t, "E3 DeBERTa-v3 multi-task", "valid_triple")),
             pct(get(t, "E4 hierarchical", "valid_triple"))],
            ["Independent vs hierarchical", "Routing acc.", pct(get(t, "E3 DeBERTa-v3 multi-task", "routing_acc")),
             pct(get(t, "E4 hierarchical", "routing_acc"))],
            ["Single model vs ensemble", "Routing AURC", num(get(sel, "single+T", "routing", "aurc")),
             num(get(sel, "ensemble+T", "routing", "aurc"))],
            ["Uncalibrated vs calibrated", "Routing ECE", num(get(cal, "ensemble", "test", "uncalibrated", "routing", "ece")),
             num(get(cal, "ensemble", "test", "calibrated", "routing", "ece"))]]
    cur = get(al, "curves", default={})
    if "random" in cur and "entropy" in cur:
        rows.append(["Random vs uncertainty sampling", f"Macro-F1 at {cur['random'][-1]['n_labeled']:,} labels",
                     pct(cur["random"][-1]["mean_macro_f1"]["mean"]), pct(cur["entropy"][-1]["mean_macro_f1"]["mean"])])
    else:
        rows.append(["Random vs uncertainty sampling", "Macro-F1", None, None])
    return Table("ablation", "Ablations on test (active learning: validation). Left = without the component, right = with it.",
                 ["Ablation", "Metric", "Without", "With"], rows, align="llrr")


def t_per_product(R) -> Table:
    pc = get(R, "per_class", "product", default={})
    rows = [[SHORT.get(name, name), f"{r['support']:,}", pct(r["precision"]), pct(r["recall"]), pct(r["f1"])]
            for name, r in pc.items()]
    return Table("per_product", "Per-product precision, recall and F1 on test (headline system, \\%).",
                 ["Product", "n", "Precision", "Recall", "F1"], rows)


def t_groups(R) -> Table:
    g = get(R, "per_class", "by_group", default={})
    rows = [[name if name != "None" else "No tag", f"{r['n']:,}", pct(get(r, "product", "accuracy")),
             pct(get(r, "issue", "accuracy")), pct(get(r, "routing", "accuracy")), num(get(r, "issue", "ece"))]
            for name, r in g.items()]
    return Table("groups", "Test results by consumer group tag (CFPB \\emph{Tags} field; headline system).",
                 ["Group", "n", "Prod.\\ acc", "Issue acc", "Route acc", "Issue ECE"], rows)


# ---- number macros -----------------------------------------------------------------------------

def macros(R) -> dict[str, str | None]:
    d = R["data"]
    head = get(R, "selective", "headline", default={})
    t = get(R, "comparison", "test", "rows", default={})
    ens_key = next((k for k in t if k.startswith("E5")), None)
    o = get(R, "ood", default={})
    gate = get(o, "gate", "score")
    cal = get(R, "calibration", default={})
    hs = R.get("headline_system", "ensemble")
    monthly = get(R, "drift", "monthly", default={})
    months = [m for m in monthly if m >= "2018-01"]
    faith = get(R, "explain", default={})
    al = get(R, "active_learning", default={})
    rt = get(R, "retraining", "months", default={})
    m = {
        "NRaw": f"{d['n_raw']:,}", "NNarr": f"{d['n_with_narrative']:,}", "NNoNarr": f"{d['n_without_narrative']:,}",
        "NTrain": f"{d['sizes'].get('train', 0):,}", "NVal": f"{d['sizes'].get('val', 0):,}",
        "NTest": f"{d['sizes'].get('test', 0):,}", "NOODTest": f"{d['sizes'].get('ood_test', 0):,}",
        "NOldEra": f"{d['sizes'].get('old_era', 0):,}", "NDedupDropped": f"{d['dedup_rows_dropped']:,}",
        "DedupShare": pct(d["dedup_rows_dropped"] / d["dedup_rows_before"]),
        "NProducts": str(d["n_classes"]["product"]), "NIssues": str(d["n_classes"]["issue"]),
        "NSubissues": str(d["n_classes"]["subissue"]), "NPairs": str(d["n_pairs"]), "NTriples": str(d["n_triples"]),
        "NMembers": str(len(R.get("members", []))),
        "HeadRisk": pct(R["headline_risk"], 0), "HeadAcc": pct(1 - R["headline_risk"], 0),
        "HeadSystem": {"ensemble": "deep ensemble", "mc": "MC-dropout model", "single": "single model"}.get(hs, hs),
    }
    for level, tag in (("routing", "Route"), ("product", "Prod")):
        h = head.get(level, {}) or {}
        m[f"Cov{tag}"] = pct(get(h, "test", "coverage"))
        m[f"Risk{tag}"] = pct(get(h, "test", "selective_risk"))
        m[f"SelAcc{tag}"] = pct(get(h, "test", "selective_accuracy"))
        m[f"ValCov{tag}"] = pct(get(h, "val", "coverage"))
        m[f"CovGate{tag}"] = pct(get(h, "test_with_gate", "coverage"))
        m[f"RiskGate{tag}"] = pct(get(h, "test_with_gate", "selective_risk"))
        m[f"Acc{tag}"] = pct(get(h, "test", "accuracy_without_abstention"))
        m[f"OODAuto{tag}"] = pct(get(h, "ood_auto_rate"))
        m[f"OODAutoGate{tag}"] = pct(get(h, "ood_auto_rate_with_gate"))
        m[f"CostCov{tag}"] = pct(get(h, "cost_aware_test", "coverage"))
        m[f"CostRisk{tag}"] = pct(get(h, "cost_aware_test", "selective_risk"))
    for key, tag in (("E1 TF-IDF + LR", "EOne"), ("E1 + hier. decoding", "EOneH"), ("E2 BERT-base", "BERT"),
                     ("E2 RoBERTa-base",
                      "RoBERTa"), ("E3 DeBERTa-v3 multi-task", "EThree"),
                     ("E3 DeBERTa-v3 issue only",
                      "EThreeIssue"), ("E4 hierarchical", "EFour"),
                     ("E4 consistency loss", "EFourCons"), (ens_key, "Ens")):
        r = t.get(key, {}) if key else {}
        for k, short in (("routing_acc", "Route"), ("issue_f1", "IssueF"), ("product_f1", "ProdF"),
                         ("subissue_f1", "SubF"), ("valid_triple", "Valid"), ("product_acc", "ProdAcc")):
            m[f"{tag}{short}"] = pct(r.get(k))
    m["OODGateScore"] = OOD_NAMES.get(gate, gate) if gate else None
    m["OODGateAUROC"] = num(
        get(o, "test_period", gate, "auroc")) if gate else None
    best = max(get(o, "test_period", default={}).items(),
               key=lambda kv: kv[1]["auroc"], default=(None, None))
    m["OODBestScore"] = OOD_NAMES.get(best[0], best[0]) if best[0] else None
    m["OODBestAUROC"] = num(get(best[1], "auroc")) if best[1] else None
    m["OODMSPAUROC"] = num(get(o, "test_period", "msp_product", "auroc"))
    m["GateTPR"] = pct(get(o, "gate", "test_ood_flag_rate"))
    m["GateFPR"] = pct(get(o, "gate", "test_id_flag_rate"))
    m["ECESingleRoute"] = num(
        get(cal, "single", "test", "uncalibrated", "routing", "ece"))
    m["ECEHeadUncal"] = num(
        get(cal, hs, "test", "uncalibrated", "routing", "ece"))
    m["ECEHeadCal"] = num(get(cal, hs, "test", "calibrated", "routing", "ece"))
    m["TempPair"] = num(get(cal, hs, "temperatures", "pair"), 2)
    m["TempIssue"] = num(get(cal, hs, "temperatures", "issue"), 2)
    for k in ("DriftFirstMonth", "DriftLastMonth", "DriftRouteFirst", "DriftRouteLast", "DriftRiskFirst", "DriftRiskLast",
              "DriftCovFirst", "DriftCovLast", "DriftConfLast", "RetrainGain", "ALMaxLabels", "ALRandomFinal",
              "ALEntropyFinal", "ALEntropyMatch"):
        m[k] = None  # always defined, so the paper compiles before every result exists
    if months:
        a, b = monthly[months[0]], monthly[months[-1]]
        m["DriftFirstMonth"], m["DriftLastMonth"] = months[0], months[-1]
        m["DriftRouteFirst"], m["DriftRouteLast"] = pct(
            a.get("routing_acc")), pct(b.get("routing_acc"))
        m["DriftRiskFirst"], m["DriftRiskLast"] = pct(
            a.get("selective_risk")), pct(b.get("selective_risk"))
        m["DriftCovFirst"], m["DriftCovLast"] = pct(
            a.get("coverage")), pct(b.get("coverage"))
        m["DriftConfLast"] = pct(b.get("mean_route_conf"))
    if rt:
        gains = [r["updated"]["routing_acc"] - r["static"]["routing_acc"] for r in rt.values()
                 if get(r, "updated", "routing_acc") is not None and get(r, "static", "routing_acc") is not None]
        m["RetrainGain"] = pct(float(np.mean(gains)), 1) if gains else None
    for frac, tag in ((0.1, "Ten"), (0.2, "Twenty")):
        m[f"FaithIG{tag}"] = pct(get(faith, f"comp_ig@{frac}", "mean"))
        m[f"FaithRand{tag}"] = pct(get(faith, f"comp_random@{frac}", "mean"))
    cur = get(al, "curves", default={})
    if cur:
        m["ALMaxLabels"] = f"{max(c['n_labeled'] for v in cur.values() for c in v):,}"
        for strat, tag in (("random", "Random"), ("entropy", "Entropy")):
            if strat in cur:
                m[f"AL{tag}Final"] = pct(
                    cur[strat][-1]["mean_macro_f1"]["mean"])
        hit = get(al, "labels_to_match_random_max", "entropy")
        m["ALEntropyMatch"] = f"{hit:,}" if hit else None
    sp = get(R, "comparison", "test", "single_seed_spread", default={})
    m["SeedSdRoute"] = num(100 * get(sp, "routing_acc", "std"),
                           1) if get(sp, "routing_acc", "std") is not None else None
    dep = R.get("deployment", {})
    m["LatencyMs"] = num(get(dep, "latency_ms_median"), 0)
    m["ModelMB"] = num(get(dep, "bundle_mb"), 0)
    return m


def write_macros(m: dict, path) -> None:
    lines = [
        "% generated by src/report/build.py from runs/final/results.json -- do not edit"]
    for k, v in m.items():
        val = PENDING if v is None else str(
            v).replace("%", r"\%").replace("_", r"\_")
        lines.append(f"\\newcommand*{{\\R{k}}}{{{val}\\xspace}}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---- figures -----------------------------------------------------------------------------------

def _save(fig, out_dir, name):
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def _curve_color(name: str) -> str:
    if name.startswith("E1"):
        return COLOR["E1"]
    if name.startswith("E3"):
        return COLOR["E3"]
    return COLOR.get(name.split("+")[0], INK2)


def fig_risk_coverage(R, out_dir, risk_target):
    curves = get(R, "selective", "curves", default={})
    if not curves:
        return
    labels = {"E1 + hier. decoding": "E1 TF-IDF (+hier.)", "E3 DeBERTa-v3 multi-task": "E3 multi-task",
              "single": "E4 single", "mc+T": "MC dropout + TS", "ensemble+T": "Ensemble + TS"}
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=False)
    for ax, (level, title) in zip(axes, (("product", "Product (department) routing"),
                                         ("routing", "Product + issue routing"))):
        for key, lab in labels.items():
            c = get(curves, level, key)
            if c:
                ax.plot(100 * np.array(c["coverage"]), 100 * np.array(c["risk"]), color=_curve_color(key),
                        lw=1.4 if key != "ensemble+T" else 2.0, label=lab)
        ax.axhline(100 * risk_target, color=INK2, lw=0.8, ls="--")
        ax.text(2, 100 * risk_target,
                f" target {100 * risk_target:.0f}%", color=INK2, fontsize=7, va="bottom")
        ax.set_xlabel("Coverage: complaints routed automatically (%)")
        ax.set_title(title, loc="left")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, None)
    axes[0].set_ylabel("Selective risk: error rate (%)")
    handles, labs = axes[1].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center",
               ncol=len(labs), bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, out_dir, "fig_risk_coverage")


def fig_reliability(R, out_dir):
    cal = get(R, "calibration", default={})
    hs = R.get("headline_system", "ensemble")
    panels = [("single", "uncalibrated", "Single model, uncalibrated"),
              (hs, "calibrated", f"{hs.capitalize()} + TS")]
    if not all(get(cal, k, "test", t, "routing", "reliability") for k, t, _ in panels):
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=True)
    for ax, (k, tag, title) in zip(axes, panels):
        rel = cal[k]["test"][tag]["routing"]["reliability"]["bins"]
        b = [r for r in rel if r["count"] > 0]
        conf = np.array([r["confidence"] for r in b])
        acc = np.array([r["accuracy"] for r in b])
        cnt = np.array([r["count"] for r in b])
        ax.plot([0, 100], [0, 100], color=INK2, lw=0.8,
                ls="--", label="perfect calibration")
        ax.plot(100 * conf, 100 * acc, color=COLOR.get(k,
                SLOT[0]), lw=1.6, label="observed (marker area = count)")
        ax.scatter(100 * conf, 100 * acc, s=8 + 60 * cnt / cnt.max(), color=COLOR.get(k, SLOT[0]),
                   edgecolor="white", linewidth=0.8, zorder=3)
        ece = cal[k]["test"][tag]["routing"]["ece"]
        ax.set_title(f"{title} (ECE {ece:.3f})", loc="left")
        ax.set_xlabel("Routing confidence (%)")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Accuracy of routed decision (%)")
    axes[0].legend(loc="upper left")
    _save(fig, out_dir, "fig_reliability")


def _p(v) -> float:
    """Percent for plotting; None -> gap (0 stays 0)."""
    return np.nan if v is None else 100 * v


def fig_drift(R, out_dir, risk_target):
    mo = get(R, "drift", "monthly", default={})
    if not mo:
        return
    months = list(mo)
    x = np.arange(len(months))
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3))
    a = axes[0]
    a.plot(x, [_p(mo[m].get("routing_acc")) for m in months], color=SLOT[0], marker="o", ms=4, lw=1.6,
           label="actual accuracy")
    a.plot(x, [_p(mo[m].get("mean_route_conf")) for m in months], color=SLOT[1], marker="s", ms=4, lw=1.6,
           label="mean confidence")
    a.set_title("a) Routing accuracy (%)", loc="left")
    a.legend(loc="lower left")
    b = axes[1]
    b.plot(x, [_p(mo[m].get("coverage"))
           for m in months], color=SLOT[2], marker="o", ms=4, lw=1.6)
    b.set_title("b) Routed automatically (%)", loc="left")
    b.set_ylim(0, 100)
    c = axes[2]
    c.plot(x, [_p(mo[m].get("selective_risk")) for m in months], color=SLOT[3], marker="o", ms=4, lw=1.6,
           label="observed")
    c.axhline(100 * risk_target, color=INK2, lw=0.8, ls="--", label="target")
    c.set_title("c) Error among automated (%)", loc="left")
    c.set_ylim(0, max(2.5 * 100 * risk_target,
               np.nanmax([_p(mo[m].get("selective_risk")) for m in months] + [0]) * 1.2))
    c.legend(loc="upper left")
    for ax in axes:
        ax.set_xticks(x, [m[2:] + ("\nval" if m == "2017-12" else "")
                      for m in months])
    fig.tight_layout(w_pad=1.2)
    _save(fig, out_dir, "fig_drift")


def fig_ood(R, out_dir):
    roc = get(R, "ood", "roc_test", default={})
    if not roc:
        return
    gate = get(R, "ood", "gate", "score")
    order = [k for k in ("mahalanobis", "rel_mahalanobis",
                         "energy", "msp_product", "mi_routing") if k in roc]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for i, k in enumerate(order):
        auc = get(R, "ood", "test_period", k, "auroc")
        ax.plot(100 * np.array(roc[k]["fpr"]), 100 * np.array(roc[k]["tpr"]), color=SLOT[i],
                lw=2.0 if k == gate else 1.2,
                label=f"{OOD_NAMES[k].replace(chr(92), '')} ({auc:.3f})" + (" gate" if k == gate else ""))
    ax.plot([0, 100], [0, 100], color=INK2, lw=0.8, ls="--")
    ax.set_xlabel("In-distribution flagged (%)")
    ax.set_ylabel("Held-out product flagged (%)")
    ax.set_title("OOD detection on test period (AUROC)", loc="left")
    ax.legend(loc="lower right", fontsize=6)
    _save(fig, out_dir, "fig_ood")


def fig_al(R, out_dir):
    cur = get(R, "active_learning", "curves", default={})
    if not cur:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for strat, color in (("random", NEUTRAL), ("entropy", SLOT[0]), ("margin", SLOT[1])):
        if strat not in cur:
            continue
        n = np.array([c["n_labeled"] for c in cur[strat]])
        mu = 100 * np.array([c["mean_macro_f1"]["mean"] for c in cur[strat]])
        sd = 100 * np.array([c["mean_macro_f1"]["std"] for c in cur[strat]])
        ax.fill_between(n, mu - sd, mu + sd, color=color, alpha=0.18, lw=0)
        ax.plot(n, mu, color=color, lw=1.6, marker="o", ms=3.5,
                label={"random": "random sampling", "entropy": "uncertainty (entropy)", "margin": "uncertainty (margin)"}[strat])
    ax.set_xscale("log", base=2)
    ax.set_xticks(n, [f"{v // 1000}k" if v >= 1000 else str(v) for v in n])
    ax.set_xlabel("Labelled training complaints")
    ax.set_ylabel("Val. mean macro-F1 (%)")
    ax.set_title("Active learning (mean ± sd over seeds)", loc="left")
    ax.legend(loc="lower right")
    _save(fig, out_dir, "fig_al")


def fig_old_era(R, out_dir):
    q = get(R, "drift", "old_era_by_quarter", default={})
    if not q:
        return
    keys = list(q)
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.2))
    axes[0].plot(x, [_p(q[k]["product_acc"]) for k in keys], color=SLOT[0], marker="o", ms=3.5, lw=1.6,
                 label="accuracy")
    axes[0].plot(x, [_p(q[k]["mean_product_conf"]) for k in keys], color=SLOT[1], marker="s", ms=3.5,
                 lw=1.6, label="mean confidence")
    axes[0].set_title("Product prediction on older narratives (%)", loc="left")
    axes[0].legend(loc="lower right")
    if any(q[k].get("maha_flag_rate") is not None for k in keys):
        axes[1].plot(x, [_p(q[k].get("maha_flag_rate")) for k in keys], color=SLOT[2], marker="o",
                     ms=3.5, lw=1.6)
        axes[1].set_title("Flagged as unusual by Mahalanobis (%)", loc="left")
    for ax in axes:
        step = max(1, len(keys) // 5)
        ax.set_xticks(x[::step], [keys[i] for i in range(0, len(keys), step)])
    _save(fig, out_dir, "fig_old_era")


def fig_confusion(R, out_dir, products):
    cm = get(R, "per_class", "product_confusion")
    if not cm:
        return
    cm = np.array(cm, float)
    rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    names = [SHORT.get(p, p) for p in products]
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            if rown[i, j] >= 0.02:
                ax.text(j, i, f"{100 * rown[i, j]:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if rown[i, j] > 0.6 else "#191919")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted product")
    ax.set_ylabel("True product")
    ax.grid(False)
    ax.set_title("Product confusion on test (row %)", loc="left")
    _save(fig, out_dir, "fig_confusion_product")


# ---- driver ------------------------------------------------------------------------------------

def build(R: dict, out_dir, smoke: bool = False, pdf: bool = False) -> None:
    from ..utils import load_config
    P = load_config("configs/pipeline.yaml")
    R = dict(R, headline_risk=P["selective"]["headline_risk"],
             config_method=P["selective"]["method"])
    gen = (out_dir / "generated") if smoke else resolve("report/generated")
    figs = (out_dir / "figures") if smoke else resolve("report/figures")
    gen.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    tables = [t_data(R), t_comparison(R, "test"), t_comparison(R, "val"), t_calibration(R), t_selective(R),
              t_business(R), t_ood(R), t_drift(R), t_al(
                  R), t_retraining(R), t_ablation(R), t_per_product(R),
              t_groups(R)]
    for t in tables:
        (gen / f"tab_{t.name}.tex").write_text(t.latex(), encoding="utf-8")
    write_macros(macros(R), gen / "numbers.tex")
    _style()
    products = json.loads((resolve("data/processed/label_maps.json")).read_text(encoding="utf-8"))["product"] \
        if resolve("data/processed/label_maps.json").exists() else []
    for f in (lambda: fig_risk_coverage(R, figs, R["headline_risk"]), lambda: fig_reliability(R, figs),
              lambda: fig_drift(R, figs, R["headline_risk"]), lambda: fig_ood(
                  R, figs), lambda: fig_al(R, figs),
              lambda: fig_old_era(R, figs), lambda: fig_confusion(R, figs, products)):
        f()
    md = [f"# Results summary\n\nGenerated {R.get('generated')} by `python -m src.reproduce` from the tracked "
          f"prediction bundles. Main run: `{R.get('main_run')}`; headline system: {R.get('headline_system')} "
          "with temperature scaling. Every threshold and temperature was fitted on validation (Dec 2017).\n"]
    if R.get("skipped"):
        md.append("**Not computed yet:** " + "; ".join(R["skipped"]) + "\n")
    md += [t.markdown() for t in tables[1:]]
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    log.info("wrote %d tables, macros and figures (%s, %s)",
             len(tables), gen, figs)
    if pdf:
        compile_pdfs()


def compile_pdfs() -> None:
    """latexmk if installed, else tectonic (single binary, fetches packages on first use)."""
    for d, name in (("report", "report"), ("presentation", "presentation")):
        cwd = ROOT / d
        if shutil.which("latexmk"):
            cmd = ["latexmk", "-pdf", "-interaction=nonstopmode",
                   "-halt-on-error", f"{name}.tex"]
        elif shutil.which("tectonic"):
            cmd = ["tectonic", "--keep-logs", f"{name}.tex"]
        else:
            log.warning(
                "no latexmk or tectonic on PATH: upload report/ and presentation/ to Overleaf instead")
            return
        log.info("compiling %s/%s.tex", d, name)
        subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="runs/final/results.json")
    ap.add_argument("--pdf", action="store_true")
    a = ap.parse_args()
    path = resolve(a.results)
    R = json.loads(path.read_text(encoding="utf-8"))
    build(R, path.parent, smoke=bool(R.get("smoke")), pdf=a.pdf)


if __name__ == "__main__":
    main()
