"""Final analysis: every reported number, table and figure, from the saved prediction bundles.

    python -m src.reproduce              # -> runs/final/{results.json, summary.md, ...} + report tables/figures
    python -m src.reproduce --smoke      # on the smoke runs -> runs/final_smoke/

CPU only, a few minutes. Temperatures, routing thresholds and the OOD review gate are fitted on
validation (December 2017) and applied unchanged to the test months: nothing here is fitted on test.
Sections whose inputs do not exist yet (for example before the final test scoring) are skipped and
listed in results.json["skipped"].
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data.splits import align, labels_table, processed_dir
from .eval import metrics as M
from .eval import ood as O
from .eval import selective as S
from .eval.evaluate import bundle_probs, evaluate, load_bundle
from .eval.hierarchy import TASKS, Hierarchy, constrained_marginals
from .uncertainty import calibration as C
from .uncertainty import systems as Y
from .utils import get_logger, load_config, load_json, resolve, save_json

log = get_logger("reproduce")

DISPLAY = {"e1_tfidf_logreg": "E1 TF-IDF + LR", "e2_bert": "E2 BERT-base", "e2_roberta": "E2 RoBERTa-base",
           "e3_deberta_mtl": "E3 DeBERTa-v3 multi-task", "e3_deberta_issue_only": "E3 DeBERTa-v3 issue only",
           "e4_deberta_hier": "E4 hierarchical", "e4_deberta_consistency": "E4 consistency loss"}
SYSTEMS = ("single", "mc", "ensemble")


class Missing(Exception):
    pass


@dataclass
class Sys:
    probs: dict
    unc: dict
    df: pd.DataFrame
    members: int = 1


class Ctx:
    def __init__(self, P: dict, smoke: bool):
        self.P, self.smoke, self.sfx = P, smoke, "_smoke" if smoke else ""
        self.labels = labels_table(P["data_config"])
        self.label_maps = load_json(processed_dir(P["data_config"]) / "label_maps.json")
        self.products = self.label_maps["product"]
        self.h = Hierarchy(self.label_maps)
        self.runs = resolve("runs")
        main_cfg = load_config(P["main_config"])
        seeds = P["smoke"]["ensemble_seeds"] if smoke else P["ensemble_seeds"]
        self.members = [f"{main_cfg['run_name']}_s{s}{self.sfx}" for s in seeds]
        self.main_run = self.members[0]
        self.mc_passes = P["smoke"]["mc_dropout_passes"] if smoke else P["mc_dropout_passes"]
        self._b, self._s, self._t = {}, {}, {}
        self.skipped: list[str] = []
        self.gate = None
        self.maha = None
        self._gate_scores: dict[str, np.ndarray] = {}

    def bundle(self, run: str, s: str, required: bool = True) -> dict | None:
        if (run, s) not in self._b:
            p = self.runs / run / f"preds_{s}.npz"
            self._b[(run, s)] = load_bundle(p) if p.exists() else None
        b = self._b[(run, s)]
        if b is None and required:
            raise Missing(f"runs/{run}/preds_{s}.npz")
        return b

    def frame(self, b: dict) -> pd.DataFrame:
        return align(self.labels, b["complaint_id"])

    def system(self, name: str, s: str, cal: bool = False) -> Sys | None:
        key = (name, s, cal)
        if key in self._s:
            return self._s[key]
        sysobj = None
        if cal:
            base, temps = self.system(name, s), self.temps(name)
            if base is not None and temps is not None:
                sysobj = Sys(C.apply(base.probs, temps), base.unc, base.df, base.members)
        elif name in ("single", "mc"):
            b = self.bundle(self.main_run, s, required=False)
            if b is not None and (name == "single" or any(k.startswith("mc_probs_") for k in b)):
                probs, unc = Y.single(b, self.h) if name == "single" else Y.mc(b)
                sysobj = Sys(probs, unc, self.frame(b))
        else:
            bs = [x for x in (self.bundle(m, s, required=False) for m in self.members) if x is not None]
            if len(bs) >= 2:
                probs, unc = Y.ensemble(bs, self.h)
                sysobj = Sys(probs, unc, self.frame(bs[0]), len(bs))
        self._s[key] = sysobj
        return sysobj

    def temps(self, name: str) -> dict | None:
        if name not in self._t:
            v = self.system(name, "val")
            self._t[name] = C.fit(v.probs, v.df, self.h) if v is not None else None
        return self._t[name]

    def headline(self, s: str) -> Sys:
        sysobj = self.system(self.P["analysis"]["headline_system"], s, cal=True)
        if sysobj is None:
            raise Missing(f"headline system {self.P['analysis']['headline_system']} on {s}")
        return sysobj


def _r(x, nd: int = 4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def summarize(res: dict) -> dict:
    row = {}
    for t in TASKS:
        if t in res:
            row.update({f"{t}_acc": _r(res[t]["accuracy"]), f"{t}_f1": _r(res[t]["macro_f1"]),
                        f"{t}_wf1": _r(res[t]["weighted_f1"]), f"{t}_ece": _r(res[t]["ece"])})
    r = res.get("routing", {})
    if "accuracy_product_and_issue" in r:
        row["routing_acc"] = _r(r["accuracy_product_and_issue"])
        row["routing_aurc"] = _r(r["selective"]["aurc"])
    if "accuracy_all_three" in r:
        row["all3_acc"] = _r(r["accuracy_all_three"])
    if "hierarchy_consistency" in res:
        row["valid_triple"] = _r(res["hierarchy_consistency"]["valid_triple"])
    return row


def _eval(df, probs, ctx, **kw) -> dict:
    return evaluate(df, probs, ctx.label_maps, by_month=False, by_group=False, curves=False, **kw)


# ---- sections ----------------------------------------------------------------------------------

def sec_data(ctx: Ctx) -> dict:
    st = load_json(resolve(load_config(ctx.P["data_config"])["paths"]["stats_dir"]) / "prepare_stats.json")
    lab = ctx.labels
    sizes = lab.groupby("set").size().to_dict()
    lm = ctx.label_maps
    return {"n_raw": st["raw"]["n_rows"], "n_with_narrative": st["raw"]["n_with_narrative"],
            "n_without_narrative": st["raw"]["n_without_narrative_excluded"],
            "first_narrative_date": st["raw"]["first_narrative_date"],
            "dedup_rows_dropped": st["dedup_new_era"]["rows_dropped"],
            "dedup_rows_before": sum(st["dedup_new_era"]["rows_before"].values()),
            "sizes": {k: int(v) for k, v in sizes.items()},
            "n_classes": {t: len(lm[t]) for t in TASKS},
            "n_pairs": int(len(ctx.h.pairs)), "n_triples": int(len(ctx.h.triples)),
            "splits": lm["splits"], "ood_products": lm["ood_products"]}


def sec_comparison(ctx: Ctx) -> dict:
    entries = [] if ctx.smoke else [("E1 TF-IDF + LR", "e1_tfidf_logreg", False),
                                    ("E1 + hier. decoding", "e1_tfidf_logreg", True)]
    for path in ctx.P["transformer_configs"]:
        cfg = load_config(path)
        run, label = f"{cfg['run_name']}_s{cfg['seed']}{ctx.sfx}", DISPLAY.get(cfg["run_name"], cfg["run_name"])
        entries.append((label, run, False))
        if cfg["model"]["mode"] == "flat" and all(float(cfg["loss"]["weights"].get(t) or 0) > 0 for t in TASKS):
            entries.append((label + " + hier. decoding", run, True))
    out = {}
    for s in ("val", "test"):
        rows = {}
        for label, run, hdec in entries:
            b = ctx.bundle(run, s, required=False)
            if b is None:
                continue
            probs = bundle_probs(b)
            rows[label] = summarize(_eval(ctx.frame(b), constrained_marginals(probs, ctx.h) if hdec else probs, ctx))
        mc = ctx.system("mc", s)
        if mc is not None:
            rows[f"MC dropout (T={ctx.mc_passes})"] = summarize(_eval(mc.df, mc.probs, ctx))
        ens = ctx.system("ensemble", s)
        if ens is not None:
            rows[f"E5 deep ensemble (M={ens.members})"] = summarize(_eval(ens.df, ens.probs, ctx))
        seeds = [summarize(_eval(ctx.frame(b), bundle_probs(b), ctx))
                 for b in (ctx.bundle(m, s, required=False) for m in ctx.members) if b is not None]
        seed_stats = {}
        if len(seeds) >= 2:
            for k in seeds[0]:
                v = np.array([r[k] for r in seeds if r.get(k) is not None], float)
                seed_stats[k] = {"mean": _r(v.mean()), "std": _r(v.std(ddof=1))}
        out[s] = {"rows": rows, "single_seed_spread": seed_stats, "n_seeds": len(seeds)}
    return out


def sec_per_class(ctx: Ctx) -> dict:
    t = ctx.headline("test")
    res = evaluate(t.df, t.probs, ctx.label_maps, by_month=False, by_group=True, curves=False)
    P = t.probs["product"].argmax(1)
    y = t.df["product_id"].to_numpy()
    n = len(ctx.products)
    conf = np.bincount(y * n + P, minlength=n * n).reshape(n, n)
    return {"product": res["product"]["per_class"], "issue": res["issue"]["per_class"],
            "subissue_macro_f1": res["subissue"]["macro_f1"], "product_confusion": conf.tolist(),
            "by_group": res["by_group"]}


def _cal_metrics(ctx: Ctx, probs: dict, df: pd.DataFrame) -> dict:
    out = {}
    for t in TASKS:
        y = df[f"{t}_id"].to_numpy()
        c = M.calibration(y, probs[t])
        out[t] = {k: _r(c[k]) for k in ("ece", "brier", "nll", "mean_confidence")}
        out[t]["accuracy"] = _r((probs[t].argmax(1) == y).mean())
    for level in S.LEVELS:
        v = S.level_view(probs, df, ctx.h, level)
        out[level if level == "routing" else "product_level"] = {
            "ece": _r(M.ece_conf(v["conf"], v["correct"])), "brier": _r(M.brier_conf(v["conf"], v["correct"])),
            "mean_confidence": _r(v["conf"].mean()), "accuracy": _r(v["correct"].mean()),
            "reliability": M.reliability_conf(v["conf"], v["correct"])}
    return out


def sec_calibration(ctx: Ctx) -> dict:
    out = {}
    for name in SYSTEMS:
        temps = ctx.temps(name)
        if temps is None:
            continue
        entry = {"temperatures": {k: _r(v, 4) for k, v in temps.items()}}
        for s in ("val", "test"):
            u, c = ctx.system(name, s), ctx.system(name, s, cal=True)
            if u is not None:
                entry[s] = {"uncalibrated": _cal_metrics(ctx, u.probs, u.df), "calibrated": _cal_metrics(ctx, c.probs, c.df)}
        out[name] = entry
    return out


def _single_scores(ctx: Ctx, s: str) -> dict:
    b = ctx.bundle(ctx.main_run, s)
    probs, _ = Y.single(b, ctx.h)
    route = S.level_view(probs, ctx.frame(b), ctx.h, "routing")["conf"]
    sc = {"msp_product": 1 - probs["product"].max(1), "msp_routing": 1 - route,
          "entropy_routing_single": M.entropy(probs["pair"])}
    if "lse_product" in b:
        sc["energy"] = -b["lse_product"].astype(np.float64)
    if "emb" in b and ctx.maha is not None:
        sc.update(ctx.maha.score(b["emb"]))
    mc = ctx.system("mc", s)
    if mc is not None and "pair" in mc.unc:
        sc["mi_routing_mc"] = mc.unc["pair"]["epistemic"]
    ens = ctx.system("ensemble", s)
    if ens is not None and np.array_equal(ens.df["complaint_id"].to_numpy(), b["complaint_id"]):
        sc["entropy_routing"] = ens.unc["pair"]["total"]
        sc["mi_routing"] = ens.unc["pair"]["epistemic"]
    return sc


def sec_ood(ctx: Ctx, out_dir) -> dict:
    tb = ctx.bundle(ctx.main_run, "train")
    if "emb" not in tb:
        raise Missing("train embeddings (predict --embeddings)")
    ctx.maha = O.Mahalanobis(tb["emb"], ctx.frame(tb)["product_id"].to_numpy(), len(ctx.products))
    np.savez_compressed(out_dir / "ood_state.npz", **ctx.maha.state())
    res = {"val_period": {}, "test_period": {}, "roc_test": {}}
    sv, so = _single_scores(ctx, "val"), _single_scores(ctx, "ood_val")
    for k in sv:
        if k in so:
            res["val_period"][k] = O.detection(sv[k], so[k])
    cands = [k for k in ctx.P["ood"]["gate_candidates"] if k in res["val_period"]]
    gate_score = max(cands, key=lambda k: res["val_period"][k]["auroc"])
    q = ctx.P["ood"]["gate_quantile"]
    thr = float(np.quantile(sv[gate_score], q))
    ctx.gate = {"score": gate_score, "threshold": thr, "quantile": q,
                "chosen_on": "validation-period AUROC (val vs ood_val)",
                # single-model fallback for a deployment without the ensemble
                "fallback": {"score": "mahalanobis", "threshold": float(np.quantile(sv["mahalanobis"], q))}}
    res["gate"] = dict(ctx.gate)
    if ctx.bundle(ctx.main_run, "test", required=False) is not None and \
            ctx.bundle(ctx.main_run, "ood_test", required=False) is not None:
        st, sot = _single_scores(ctx, "test"), _single_scores(ctx, "ood_test")
        for k in st:
            if k in sot:
                res["test_period"][k] = O.detection(st[k], sot[k])
                res["roc_test"][k] = O.roc_points(st[k], sot[k])
        res["gate"].update(test_id_flag_rate=float((st[gate_score] >= thr).mean()),
                           test_ood_flag_rate=float((sot[gate_score] >= thr).mean()))
        ctx._gate_scores = {"test": st[gate_score], "ood_test": sot[gate_score], "val": sv[gate_score]}
    else:
        ctx.skipped.append("ood: test-period scores (no preds_test / preds_ood_test yet)")
        ctx._gate_scores = {"val": sv[gate_score]}
    return res


def _policy_set(ctx: Ctx, vv: dict) -> dict:
    cfg = ctx.P["selective"]
    n = len(ctx.products)
    pid = {p: i for i, p in enumerate(ctx.products)}
    pols = {}
    for r in cfg["target_risks"]:
        for method in dict.fromkeys([cfg["method"], "empirical"]):
            pols[f"global@{r}/{method}"] = S.fit_policy(vv, "global", r, n, method, cfg["delta"])
            pols[f"per_product@{r}/{method}"] = S.fit_policy(vv, "per_product", r, n, method, cfg["delta"],
                                                              cfg["min_class_count"])
    targets = {pid[k]: float(v) for k, v in cfg["product_risk_targets"].items() if k in pid}
    pols["cost_aware"] = S.fit_policy(vv, "per_product", cfg["headline_risk"], n, cfg["method"], cfg["delta"],
                                      cfg["min_class_count"], targets)
    return pols


def sec_selective(ctx: Ctx, out_dir) -> dict:
    cfg = ctx.P["selective"]
    head_name = f"{ctx.P['analysis']['headline_system']}+T"
    out = {"aurc": {}, "curves": {}, "signals": {}, "policies": {}, "headline_system": head_name}
    for name in SYSTEMS:
        for cal in (False, True):
            st = ctx.system(name, "test", cal)
            if st is None:
                continue
            key = name + ("+T" if cal else "")
            out["aurc"][key] = {}
            for level in S.LEVELS:
                v = S.level_view(st.probs, st.df, ctx.h, level)
                sel = M.selective(v["conf"], v["correct"])
                out["aurc"][key][level] = {k: sel[k] for k in ("aurc", "e_aurc", "coverage_at_risk")}
                if cal or name == "single":
                    out["curves"].setdefault(level, {})[key] = M.downsample_curve(*M.risk_coverage_curve(v["conf"], v["correct"]))
    for label, run in [("E1 + hier. decoding", "e1_tfidf_logreg"),
                       ("E3 DeBERTa-v3 multi-task", f"e3_deberta_mtl_s42{ctx.sfx}")]:
        b = ctx.bundle(run, "test", required=False)
        if b is not None and not (ctx.smoke and run.startswith("e1")):
            probs = constrained_marginals(bundle_probs(b), ctx.h) if "hier" in label else bundle_probs(b)
            for level in S.LEVELS:
                v = S.level_view(probs, ctx.frame(b), ctx.h, level)
                out["curves"].setdefault(level, {})[label] = M.downsample_curve(*M.risk_coverage_curve(v["conf"], v["correct"]))
                out["aurc"].setdefault(label, {})[level] = {"aurc": M.selective(v["conf"], v["correct"])["aurc"]}
    ht = ctx.headline("test")
    v = S.level_view(ht.probs, ht.df, ctx.h, "routing")
    pair = ht.unc.get("pair", {})
    signals = {"max probability (calibrated)": v["conf"]}
    if "total" in pair:
        signals["- predictive entropy"] = -pair["total"]
        if np.any(pair["epistemic"] > 0):
            signals["- mutual information (epistemic)"] = -pair["epistemic"]
            signals["- expected entropy (aleatoric)"] = -pair["aleatoric"]
    out["signals"] = {k: M.selective(s, v["correct"])["aurc"] for k, s in signals.items()}

    hv = ctx.headline("val")
    gate_val = ctx._gate_scores.get("val")
    gate_test = ctx._gate_scores.get("test")
    for level in S.LEVELS:
        vv, vt = S.level_view(hv.probs, hv.df, ctx.h, level), S.level_view(ht.probs, ht.df, ctx.h, level)
        res = {}
        for name, pol in _policy_set(ctx, vv).items():
            acc_t = S.accept(vt, pol)
            row = {"policy": {k: v for k, v in pol.items()}, "val": S.outcome(vv, S.accept(vv, pol)),
                   "test": S.outcome(vt, acc_t, ctx.products)}
            if gate_test is not None:
                flag = gate_test >= ctx.gate["threshold"]
                row["test_with_gate"] = S.outcome(vt, acc_t & ~flag)
                row["val_with_gate"] = S.outcome(vv, S.accept(vv, pol) & ~(gate_val >= ctx.gate["threshold"]))
            res[name] = row
        out["policies"][level] = res
        head_key = f"global@{cfg['headline_risk']}/{cfg['method']}"
        hp = res[head_key]
        out.setdefault("headline", {})[level] = {
            "policy": head_key, "target_risk": cfg["headline_risk"], "tau": hp["policy"]["global"],
            "val": hp["val"], "test": hp["test"], "per_10k": S.per_10k(hp["test"]),
            "test_with_gate": hp.get("test_with_gate"),
            "per_10k_with_gate": S.per_10k(hp["test_with_gate"]) if hp.get("test_with_gate") else None,
            "cost_aware_test": res["cost_aware"]["test"]}
        # OOD complaints: how many would be automated, with and without the review gate
        so = ctx.system(ctx.P["analysis"]["headline_system"], "ood_test", cal=True)
        if so is not None and gate_test is not None:
            vo = S.level_view(so.probs, so.df, ctx.h, level)
            ao = S.accept(vo, hp["policy"])
            fo = ctx._gate_scores["ood_test"] >= ctx.gate["threshold"]
            out["headline"][level]["ood_auto_rate"] = float(ao.mean())
            out["headline"][level]["ood_auto_rate_with_gate"] = float((ao & ~fo).mean())
    return out


def sec_deploy(ctx: Ctx, out_dir) -> dict:
    """Everything the dashboard needs, fitted on validation only: temperatures, the headline and
    cost-aware thresholds per level, and the OOD gate, for the single model and the headline system."""
    cfg = ctx.P["selective"]
    head_key = f"global@{cfg['headline_risk']}/{cfg['method']}"
    dep = {}
    for name in dict.fromkeys(["single", ctx.P["analysis"]["headline_system"]]):
        hv = ctx.system(name, "val", cal=True)
        if hv is None:
            continue
        d = {"system": name, "temperatures": ctx.temps(name), "gate": ctx.gate, "policies": {},
             "headline_risk": cfg["headline_risk"], "product_risk_targets": cfg["product_risk_targets"]}
        for level in S.LEVELS:
            pols = _policy_set(ctx, S.level_view(hv.probs, hv.df, ctx.h, level))
            d["policies"][level] = {"global": pols[head_key], "cost_aware": pols["cost_aware"]}
        dep[name] = d
    if not dep:
        raise Missing("validation predictions of the main model")
    save_json(dep, out_dir / "deploy_policy.json")
    return {k: {"temperatures": v["temperatures"]} for k, v in dep.items()}


def _month_rows(ctx: Ctx, sysobj: Sys, pol: dict, gate_scores: np.ndarray | None) -> dict:
    df = sysobj.df
    vr = S.level_view(sysobj.probs, df, ctx.h, "routing")
    acc = S.accept(vr, pol)
    rows = {}
    for m in sorted(df["month"].unique()):
        k = df["month"].to_numpy() == m
        sub = {kk: v[k] for kk, v in sysobj.probs.items()}
        r = summarize(_eval(df[k].reset_index(drop=True), sub, ctx))
        r.update(n=int(k.sum()), routing_ece=_r(M.ece_conf(vr["conf"][k], vr["correct"][k])),
                 mean_route_conf=_r(vr["conf"][k].mean()), coverage=_r(acc[k].mean()),
                 selective_risk=_r((acc[k] & ~vr["correct"][k]).sum() / max(1, acc[k].sum())))
        if "pair" in sysobj.unc:
            r["mean_entropy"] = _r(sysobj.unc["pair"]["total"][k].mean())
            r["mean_epistemic"] = _r(sysobj.unc["pair"]["epistemic"][k].mean(), 5)
        if gate_scores is not None:
            r["gate_flag_rate"] = _r((gate_scores[k] >= ctx.gate["threshold"]).mean())
        rows[m] = r
    return rows


def sec_drift(ctx: Ctx, sel: dict) -> dict:
    out = {}
    pol = sel["headline"]["routing"]
    policy = sel["policies"]["routing"][pol["policy"]]["policy"]
    hv, ht = ctx.headline("val"), ctx.headline("test")
    both = Sys({k: np.concatenate([hv.probs[k], ht.probs[k]]) for k in hv.probs if k in ht.probs},
               {k: {kk: np.concatenate([hv.unc[k][kk], ht.unc[k][kk]]) for kk in hv.unc[k]} for k in hv.unc},
               pd.concat([hv.df, ht.df], ignore_index=True), ht.members)
    g = None
    if ctx.gate and "test" in ctx._gate_scores:
        g = np.concatenate([ctx._gate_scores["val"], ctx._gate_scores["test"]])
    out["monthly"] = _month_rows(ctx, both, policy, g)
    vr = S.level_view(both.probs, both.df, ctx.h, "routing")
    per = {}
    for c, name in enumerate(ctx.products):
        row = {}
        for m in sorted(both.df["month"].unique()):
            k = (both.df["month"].to_numpy() == m) & (both.df["product_id"].to_numpy() == c)
            row[m] = {"n": int(k.sum()), "routing_acc": _r(vr["correct"][k].mean()) if k.any() else None}
        per[name] = row
    out["per_product_monthly"] = per
    # long horizon, backwards in time: the main model on 2015-2017 narratives (old taxonomy, product only)
    b = ctx.bundle(ctx.main_run, "old_era", required=False)
    if b is None:
        ctx.skipped.append("drift: old-era predictions (predict --sets old_era)")
        return out
    df = ctx.frame(b)
    T = ctx.temps("single")
    P = C.scale(b["probs_product"], T["product"]) if T else b["probs_product"]
    q = pd.to_datetime(df["date"]).dt.to_period("Q").astype(str).to_numpy()
    in_dist = (df["product_id"].to_numpy() >= 0) & ~df["is_ood_product"].to_numpy()
    maha = ctx.maha.score(b["emb"])["mahalanobis"] if (ctx.maha is not None and "emb" in b) else None
    thr = None
    if maha is not None:
        vb = ctx.bundle(ctx.main_run, "val")
        thr = float(np.quantile(ctx.maha.score(vb["emb"])["mahalanobis"], ctx.P["ood"]["gate_quantile"]))
    old = {}
    for quarter in sorted(set(q)):
        k = (q == quarter) & in_dist
        ko = (q == quarter) & df["is_ood_product"].to_numpy()
        y = df["product_id"].to_numpy()[k]
        row = {"n": int(k.sum()), "product_acc": _r((P[k].argmax(1) == y).mean()) if k.any() else None,
               "product_ece": _r(M.ece(y, P[k])) if k.any() else None,
               "mean_product_conf": _r(P[k].max(1).mean()) if k.any() else None, "n_ood_product": int(ko.sum())}
        if maha is not None:
            row["maha_flag_rate"] = _r((maha[k] >= thr).mean()) if k.any() else None
            row["maha_flag_rate_ood_product"] = _r((maha[ko] >= thr).mean()) if ko.any() else None
        old[quarter] = row
    out["old_era_by_quarter"] = old
    return out


def sec_active_learning(ctx: Ctx) -> dict:
    cfg = load_config(ctx.P["al_config"])
    d = ctx.runs / (cfg["run_name"] + ctx.sfx)
    states = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*_s*.json"))] if d.exists() else []
    if not states:
        raise Missing(f"runs/{d.name}/<strategy>_s<seed>.json")
    curves = {}
    for st in states:
        for r in st["rounds"]:
            score = np.mean([r[f"{t}_macroF1"] for t in TASKS])
            curves.setdefault(st["strategy"], {}).setdefault(r["n_labeled"], []).append(
                {"mean_macro_f1": score, "routing_acc": r.get("routing_acc"), "issue_macro_f1": r["issue_macroF1"]})
    out = {"curves": {}}
    for strat, by_n in curves.items():
        out["curves"][strat] = [{"n_labeled": n, "seeds": len(v),
                                 **{k: {"mean": _r(np.mean([x[k] for x in v])), "std": _r(np.std([x[k] for x in v]))}
                                    for k in v[0]}} for n, v in sorted(by_n.items())]
    if "random" in out["curves"]:
        ref = {c["n_labeled"]: c["mean_macro_f1"]["mean"] for c in out["curves"]["random"]}
        best_random = max(ref.values())
        out["labels_to_match_random_max"] = {}
        for strat, cur in out["curves"].items():
            hit = [c["n_labeled"] for c in cur if c["mean_macro_f1"]["mean"] >= best_random]
            out["labels_to_match_random_max"][strat] = min(hit) if hit else None
        out["random_max_mean_macro_f1"] = best_random
    return out


def sec_files(ctx: Ctx, pattern: str, name: str) -> dict:
    p = ctx.runs / pattern.format(run=ctx.main_run)
    if not p.exists():
        raise Missing(p.relative_to(ctx.runs.parent).as_posix())
    return json.loads(p.read_text(encoding="utf-8"))


# ---- driver --------------------------------------------------------------------------------------

def _finite(o):
    if isinstance(o, dict):
        return {(str(k) if not isinstance(k, str) else k): _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _finite(o.tolist())
    return o


def run(P: dict, smoke: bool, build_report: bool = True) -> dict:
    ctx = Ctx(P, smoke)
    out_dir = resolve(P["analysis"]["out_dir"] + ctx.sfx)
    out_dir.mkdir(parents=True, exist_ok=True)
    R: dict = {"generated": time.strftime("%Y-%m-%d %H:%M"), "smoke": smoke, "main_run": ctx.main_run,
               "members": ctx.members, "headline_system": P["analysis"]["headline_system"]}
    R["data"] = sec_data(ctx)

    def section(name: str, fn, *args):
        try:
            R[name] = fn(*args)
            log.info("section %s done", name)
        except Missing as e:
            ctx.skipped.append(f"{name}: missing {e}")
            log.warning("section %s skipped: missing %s", name, e)

    section("comparison", sec_comparison, ctx)
    section("calibration", sec_calibration, ctx)
    section("ood", sec_ood, ctx, out_dir)
    section("deploy", sec_deploy, ctx, out_dir)
    section("per_class", sec_per_class, ctx)
    section("selective", sec_selective, ctx, out_dir)
    if "selective" in R:
        section("drift", sec_drift, ctx, R["selective"])
    section("active_learning", sec_active_learning, ctx)
    section("retraining", sec_files, ctx, "retraining_{run}/results.json", "retraining")
    section("explain", sec_files, ctx, "explain_{run}/faithfulness.json", "explain")
    dep = out_dir / "deployment.json"
    if dep.exists():
        R["deployment"] = json.loads(dep.read_text(encoding="utf-8"))
    R["skipped"] = ctx.skipped
    R = _finite(R)  # strict JSON: NaN / inf (e.g. "no feasible threshold") become null
    save_json(R, out_dir / "results.json")
    log.info("wrote %s (%d sections skipped)", out_dir / "results.json", len(ctx.skipped))
    if build_report:
        from .report.build import build
        build(R, out_dir, smoke)
    return R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-report", action="store_true", help="only results.json, no tables/figures")
    a = ap.parse_args()
    run(load_config(a.config), a.smoke, not a.no_report)


if __name__ == "__main__":
    main()
