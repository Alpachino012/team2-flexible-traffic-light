"""The deployed triage system: one complaint in, a routing decision with its reasons out.

    from src.app.system import TriageSystem
    ts = TriageSystem("deploy/bundle")
    r = ts.analyze("I was charged twice for ...")

Same decision rule as the paper (src.reproduce), with everything fitted on validation:
  1. the ensemble (or single model) predicts p(product, issue, sub-issue) over valid combinations;
  2. temperature scaling calibrates the routing distribution p(product, issue);
  3. route automatically iff calibrated confidence >= the threshold of the predicted product
     (cost-aware policy) and the OOD gate does not flag the complaint as unfamiliar;
  4. otherwise send it to a reviewer, with the reason(s).
The narrative is PII-screened first (src.app.pii) and the model sees the screened text, so nothing
unmasked is displayed or stored.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from ..analysis.explain import explain_text, render_html
from ..eval.hierarchy import TASKS, Hierarchy, constrained_marginals
from ..eval.metrics import entropy
from ..eval.ood import Mahalanobis
from ..models.data import encode_texts
from ..models.runtime import build_model
from ..uncertainty import calibration as C
from ..utils import resolve
from .pii import mask

OOD_LABEL = {"mahalanobis": "Mahalanobis distance", "rel_mahalanobis": "relative Mahalanobis distance",
             "energy": "energy score", "msp_product": "1 - product confidence", "msp_routing": "1 - routing confidence",
             "entropy_routing": "routing entropy", "entropy_routing_single": "routing entropy",
             "mi_routing": "ensemble disagreement (mutual information)"}


class TriageSystem:
    def __init__(self, bundle: str = "deploy/bundle", device: str = "cpu", threads: int | None = None):
        d = resolve(bundle)
        self.meta = json.loads((d / "system.json").read_text(encoding="utf-8"))
        if threads:
            torch.set_num_threads(threads)
        self.device = torch.device(device)
        self.lm = self.meta["label_maps"]
        self.h = Hierarchy(self.lm)
        self.cfg = {"model": {**self.meta["model"], "encoder_config": str(d / "encoder_config")},
                    "loss": self.meta["loss"], "tokens": self.meta["tokens"]}
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(d / "tokenizer"))
        self.models = [build_model(self.cfg, self.lm, self.device, d / m["file"]).eval() for m in self.meta["members"]]
        pol = self.meta["policy"]
        self.temps, self.gate, self.policies = pol["temperatures"], pol.get("gate"), pol["policies"]
        self.maha = Mahalanobis.from_state(dict(np.load(d / "ood_state.npz")))

    # ---- model outputs ------------------------------------------------------------------------
    @torch.no_grad()
    def _forward(self, text: str) -> tuple[list[dict], np.ndarray, float]:
        tc = self.cfg["tokens"]
        ids = encode_texts([text], self.tok, tc["max_len"], tc["truncation"], tc["head_tokens"])[0]
        x = torch.as_tensor(ids, device=self.device)[None]
        am = torch.ones_like(x)
        members, emb, lse = [], None, None
        for k, m in enumerate(self.models):
            out = m(x, am, return_embedding=(k == 0))
            p = {t: out["logp"][t].exp().cpu().numpy() for t in out["logp"]}
            p.update({key: v.exp().cpu().numpy() for key, v in out.get("joint_logp", {}).items()})
            if "pair" not in p and all(t in p for t in TASKS):
                p = constrained_marginals(p, self.h)
            members.append(p)
            if k == 0:
                emb = out["embedding"].cpu().numpy()
                lse = float(out["lse"]["product"][0]) if "product" in out["lse"] else float("nan")
        return members, emb, lse

    def _gate(self, members, probs, emb, lse, unc) -> tuple[str, float, float, bool] | None:
        if not self.gate:
            return None
        g = self.gate
        single = members[0]
        avail = {"mahalanobis": lambda: self.maha.score(emb)["mahalanobis"][0],
                 "rel_mahalanobis": lambda: self.maha.score(emb)["rel_mahalanobis"][0],
                 "energy": lambda: -lse, "msp_product": lambda: 1 - single["product"].max(),
                 "msp_routing": lambda: 1 - single["pair"].max(), "entropy_routing_single": lambda: entropy(single["pair"])[0]}
        if len(members) > 1:
            avail.update(entropy_routing=lambda: unc["total"], mi_routing=lambda: unc["epistemic"])
        name, thr = g["score"], g["threshold"]
        if name not in avail:
            name, thr = g["fallback"]["score"], g["fallback"]["threshold"]
        s = float(avail[name]())
        return name, s, thr, s >= thr

    # ---- the decision -------------------------------------------------------------------------
    def analyze(self, text: str, level: str = "routing", policy: str = "cost_aware", explain: bool = False,
                explain_steps: int = 16) -> dict:
        t0 = time.perf_counter()
        shown, pii = mask(text.strip())
        members, emb, lse = self._forward(shown)
        keys = set.intersection(*(set(m) for m in members))
        probs = {k: np.mean([m[k] for m in members], axis=0) for k in keys}
        H = entropy(probs["pair"])[0]
        A = float(np.mean([entropy(m["pair"])[0] for m in members]))
        unc = {"total": float(H), "aleatoric": A, "epistemic": max(float(H) - A, 0.0),
               "disagreement": float(np.mean([m["pair"].argmax() != probs["pair"].argmax() for m in members]))}
        cal = C.apply(probs, self.temps)
        k = int(cal["pair"][0].argmax())
        p_id, i_id = (int(v) for v in self.h.pairs[k])
        conf = float(cal["pair"][0, k]) if level == "routing" else float(cal["product"][0].max())
        if level == "product":
            p_id = int(cal["product"][0].argmax())
        pol = self.policies[level][policy]
        tau = pol["per_product"].get(str(p_id), pol["global"]) if "per_product" in pol else pol["global"]
        tau = float("inf") if tau is None else float(tau)
        target = (pol.get("per_product_target") or {}).get(str(p_id), pol["target"])
        gate = self._gate(members, probs, emb, lse, unc)
        reasons = []
        prod_name = self.lm["product"][p_id]
        if not np.isfinite(tau):
            reasons.append(f"Automation is off for '{prod_name}': no threshold met the {100 * target:.0f}% error "
                           "target on validation.")
        elif conf < tau:
            reasons.append(f"Confidence {100 * conf:.1f}% is below the {100 * tau:.1f}% threshold for '{prod_name}' "
                           f"(set on validation for an error rate of at most {100 * target:.0f}%).")
        if gate and gate[3]:
            reasons.append(f"Unfamiliar complaint: {OOD_LABEL.get(gate[0], gate[0])} {gate[1]:.2f} is above the "
                           f"review threshold {gate[2]:.2f} (the most unusual {100 * (1 - self.gate['quantile']):.0f}% "
                           "of validation complaints).")
        decision = "auto" if not reasons else "review"
        trip = probs["triple"][0]
        in_pair = np.flatnonzero(self.h.triple_pair == k)
        sub = in_pair[np.argsort(-trip[in_pair])][:3]
        zsub = trip[in_pair].sum() or 1.0

        def top(key: str, names: list[str], n: int = 3):
            P = cal[key][0]
            return [(names[j], float(P[j])) for j in np.argsort(-P)[:n]]
        res = {"decision": decision, "reasons": reasons, "level": level, "policy": policy, "confidence": conf,
               "threshold": tau, "target_risk": target,
               "prediction": {"product": prod_name, "issue": self.lm["issue"][i_id],
                              "subissue": self.lm["subissue"][int(self.h.triples[sub[0], 2])]},
               "top": {"product": top("product", self.lm["product"]), "issue": top("issue", self.lm["issue"]),
                       "subissue": [(self.lm["subissue"][int(self.h.triples[j, 2])], float(trip[j] / zsub)) for j in sub]},
               "uncertainty": unc, "members": len(members), "pii_masked": pii, "text_shown": shown,
               "gate": None if gate is None else {"score": gate[0], "value": gate[1], "threshold": gate[2],
                                                  "flagged": bool(gate[3])}}
        res["latency_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        if explain:
            t1 = time.perf_counter()
            with torch.enable_grad():
                ex = explain_text(self.models[0], self.tok, self.cfg, shown, target="routing", steps=explain_steps)
            res["explanation_html"] = render_html(shown, ex)
            res["explanation_ms"] = round(1000 * (time.perf_counter() - t1), 1)
        return res
