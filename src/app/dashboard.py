"""Reviewer dashboard (guide 11, final demonstration).

    python -m src.app.export && python -m src.app.dashboard          # http://127.0.0.1:7860
    python -m src.app.dashboard --bundle deploy/bundle --host 0.0.0.0 --port 7860

For one complaint the reviewer sees: predicted product / issue / sub-issue with calibrated
probabilities, confidence and uncertainty (total, aleatoric, epistemic, OOD score), the words that
drove the routing decision (Integrated Gradients), whether automatic routing is allowed and, if not,
why. A correction form (restricted to valid product -> issue -> sub-issue combinations) appends
to feedback/corrections.jsonl, the labelled pool for the next retraining round.
"""
from __future__ import annotations

import argparse
import html
import json
import time

from ..utils import resolve
from .system import TriageSystem

EXAMPLES = [  # illustrative narratives in the style of the data, not real complaints
    "I have been receiving unexpected charges on my credit card for the past three months. I contacted customer "
    "service several times, but they keep telling me that the charges are legitimate. I never authorized these "
    "transactions, and I want my money back.",
    "I initially thought the transaction was fraudulent, but after contacting the bank, I discovered that the "
    "amount was actually charged twice due to a processing error. The bank has still not refunded the duplicate "
    "charge on my checking account.",
    "My mortgage servicer applied my escrow payment late and now reports me 30 days delinquent. I have bank "
    "statements showing the payment cleared on time. They will not correct it.",
    "A collection agency keeps calling me at work several times a day about a debt I do not owe. I sent a "
    "validation letter and never received a response.",
    "I sent money to a friend through a mobile payment app and the transfer never arrived. The app says it was "
    "completed and will not reverse it.",
]


def _decision_html(r: dict) -> str:
    auto = r["decision"] == "auto"
    color, label = ("#00b894", "AUTOMATIC ROUTING") if auto else ("#f2a600", "HUMAN REVIEW")
    p = r["prediction"]
    reasons = "".join(f"<li>{html.escape(x)}</li>" for x in r["reasons"]) or \
        "<li>Confidence is above the validation-fitted threshold and the complaint looks familiar.</li>"
    tau = "off" if r["threshold"] == float("inf") else f"{100 * r['threshold']:.1f}%"
    return (f'<div style="border-left:6px solid {color};padding:10px 14px;border-radius:6px;background:rgba(127,127,127,.08)">'
            f'<div style="font-weight:700;font-size:18px">{label}</div>'
            f'<div style="margin:6px 0"><b>{html.escape(p["product"])}</b> &rarr; {html.escape(p["issue"])} '
            f'&rarr; {html.escape(p["subissue"])}</div>'
            f'<div>Confidence {100 * r["confidence"]:.1f}% &middot; threshold {tau} &middot; '
            f'{r["members"]} model(s) &middot; {r["latency_ms"]:.0f} ms</div>'
            f'<ul style="margin:8px 0 0 18px">{reasons}</ul></div>')


def build_ui(ts: TriageSystem, feedback_path):
    import gradio as gr
    lm, h = ts.lm, ts.h
    products, issues, subs = lm["product"], lm["issue"], lm["subissue"]

    def run(text, level, policy, explain):
        if not text or len(text.split()) < 3:
            return ("<i>Enter a complaint narrative (at least a few words).</i>", [], [], "", {})
        r = ts.analyze(text, level=level, policy=policy, explain=explain)
        rows = [[lvl, name, f"{100 * p:.1f}%"] for lvl in ("product", "issue", "subissue") for name, p in r["top"][lvl]]
        u = r["uncertainty"]
        unc = [["Predictive entropy (routing)", f"{u['total']:.3f}", "total uncertainty"],
               ["Expected entropy", f"{u['aleatoric']:.3f}", "ambiguity in the text itself (aleatoric)"],
               ["Mutual information", f"{u['epistemic']:.4f}", "model disagreement (epistemic)"],
               ["Members disagreeing", f"{100 * u['disagreement']:.0f}%", "share of models with another decision"]]
        if r["gate"]:
            g = r["gate"]
            unc.append([f"OOD: {g['score']}", f"{g['value']:.2f} (threshold {g['threshold']:.2f})",
                        "flagged as unfamiliar" if g["flagged"] else "looks like the training data"])
        if r["pii_masked"]:
            unc.append(["PII masked for display", ", ".join(f"{k} x{v}" for k, v in r["pii_masked"].items()), ""])
        expl = r.get("explanation_html", "")
        if expl:
            expl = ("<div style='font-size:13px;margin-bottom:6px'><b>Words behind the routing decision</b> "
                    "(Integrated Gradients; <span style='background:rgba(37,125,224,.5)'>blue</span> supports it, "
                    "<span style='background:rgba(244,114,48,.5)'>orange</span> argues against, grey = not read). "
                    "Influence, not proof of correct reasoning.</div>" + expl)
        state = {"text": r["text_shown"], "prediction": r["prediction"], "decision": r["decision"],
                 "confidence": r["confidence"]}
        return _decision_html(r), rows, unc, expl, state

    def issues_for(product):
        if product not in products:
            return gr.Dropdown(choices=[], value=None)
        p = products.index(product)
        return gr.Dropdown(choices=[issues[i] for i in range(len(issues)) if h.issue_mask[p, i]], value=None)

    def subs_for(product, issue):
        if product not in products or issue not in issues or h.pair_lookup[products.index(product), issues.index(issue)] < 0:
            return gr.Dropdown(choices=[], value=None)
        k = h.pair_lookup[products.index(product), issues.index(issue)]
        return gr.Dropdown(choices=[subs[s] for s in range(len(subs)) if h.sub_mask[k, s]], value=None)

    def store(state, product, issue, sub, note):
        if not state:
            return "Analyse a complaint first."
        if not (product and issue and sub):
            return "Choose product, issue and sub-issue."
        feedback_path.parent.mkdir(parents=True, exist_ok=True)
        with open(feedback_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **state,
                                "corrected": {"product": product, "issue": issue, "subissue": sub}, "note": note}) + "\n")
        return f"Saved to `{feedback_path.name}`: it joins the labelled pool for the next retraining round."

    with gr.Blocks(title="Complaint triage") as demo:
        gr.Markdown("## Banking complaint triage\nA simulated decision-support tool: historical CFPB labels stand in "
                    "for correct routing. Thresholds, temperatures and the OOD gate were fitted on validation data.")
        with gr.Row():
            with gr.Column(scale=5):
                text = gr.Textbox(label="Complaint narrative", lines=10, placeholder="Paste a complaint narrative")
                with gr.Row():
                    level = gr.Radio(["routing", "product"], value="routing", label="Automation level",
                                     info="routing = product and issue; product = department only")
                    policy = gr.Radio(["cost_aware", "global"], value="cost_aware", label="Thresholds",
                                      info="cost_aware = stricter for costly products")
                explain = gr.Checkbox(value=True, label="Highlight influential words (slower on CPU)")
                btn = gr.Button("Analyse", variant="primary")
                gr.Examples(EXAMPLES, inputs=text)
            with gr.Column(scale=4):
                decision = gr.HTML()
                table = gr.Dataframe(headers=["Level", "Prediction", "Probability"], interactive=False, label="Top predictions")
                unc = gr.Dataframe(headers=["Signal", "Value", "Meaning"], interactive=False, label="Uncertainty")
        expl = gr.HTML()
        with gr.Accordion("Reviewer correction", open=False):
            with gr.Row():
                p = gr.Dropdown(products, label="Product")
                i = gr.Dropdown([], label="Issue")
                s = gr.Dropdown([], label="Sub-issue")
            note = gr.Textbox(label="Note (optional)")
            save = gr.Button("Save correction")
            status = gr.Markdown()
        state = gr.State({})
        btn.click(run, [text, level, policy, explain], [decision, table, unc, expl, state])
        p.change(issues_for, p, i)
        i.change(subs_for, [p, i], s)
        save.click(store, [state, p, i, s, note], status)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="deploy/bundle")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--feedback", default="feedback/corrections.jsonl")
    a = ap.parse_args()
    ts = TriageSystem(a.bundle)
    build_ui(ts, resolve(a.feedback)).launch(server_name=a.host, server_port=a.port)


if __name__ == "__main__":
    main()
