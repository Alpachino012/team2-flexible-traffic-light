"""Token importance with Integrated Gradients (guide 6.3) and a faithfulness check.

    python -m src.analysis.explain --run e4_deberta_hier_s42 --n 200       # faithfulness on validation

Integrated Gradients (Sundararajan et al., 2017) on the input embeddings: the baseline replaces every
non-special token by the padding embedding, the path integral uses `steps` midpoint samples, and a
token's attribution is (x - x') . mean gradient, summed over the hidden dimension. The explained
quantity is the log-probability of the decision the system makes: the predicted (product, issue)
pair, or one task's predicted class.

Faithfulness (ERASER-style comprehensiveness, DeYoung et al., 2020): delete the top-k% attributed
tokens and measure how much the probability of the original decision drops, against deleting the
same number of random tokens. A larger drop for IG than for random tokens means the highlighted
words did influence this model; it does not mean the model reasons correctly.
"""
from __future__ import annotations

import argparse
import html
import re

import numpy as np
import torch

from ..data.splits import load_set, processed_dir
from ..models.data import encode_texts, special_tokens
from ..models.runtime import build_model, checkpoint_path, device_and_bf16, load_tokenizer, run_config
from ..utils import get_logger, load_json, resolve, save_json, set_seed

log = get_logger("explain")


def decision_target(model, out: dict, target: str):
    """Returns (index of the decided class in the first row, function out -> log-prob of that class)."""
    if target == "routing":
        if model.mode == "hierarchical":
            k = int(out["joint_logp"]["pair"][0].argmax())
            return k, lambda o: o["joint_logp"]["pair"][:, k]
        cp, ci = int(out["logp"]["product"][0].argmax()), int(out["logp"]["issue"][0].argmax())
        return (cp, ci), lambda o: o["logp"]["product"][:, cp] + o["logp"]["issue"][:, ci]
    c = int(out["logp"][target][0].argmax())
    return c, lambda o: o["logp"][target][:, c]


def integrated_gradients(model, ids: torch.Tensor, special: torch.Tensor, pad_id: int, f, steps: int = 32,
                         internal_batch: int = 8) -> tuple[np.ndarray, float]:
    """Attribution per token of f(model output) for one sequence `ids` (L,). Returns (attr, delta), where
    delta = sum(attr) - (f(x) - f(baseline)) measures how well the integral was approximated."""
    emb_layer = model.encoder.get_input_embeddings()
    with torch.no_grad():
        x = emb_layer(ids[None]).float()                                       # (1, L, H)
        base = emb_layer(torch.full_like(ids, pad_id)[None]).float()
        base[0, special] = x[0, special]
    am = torch.ones(1, len(ids), dtype=torch.long, device=ids.device)
    alphas = (torch.arange(steps, device=ids.device, dtype=torch.float32) + 0.5) / steps
    grad_sum = torch.zeros_like(x[0])
    for s in range(0, steps, internal_batch):
        a = alphas[s:s + internal_batch].view(-1, 1, 1)
        xi = (base + a * (x - base)).requires_grad_(True)
        fx = f(model(None, am.expand(len(a), -1), inputs_embeds=xi))
        grad_sum += torch.autograd.grad(fx.sum(), xi)[0].sum(0)
    attr = ((x[0] - base[0]) * grad_sum / steps).sum(-1)
    with torch.no_grad():
        fx, fb = f(model(None, am, inputs_embeds=x)), f(model(None, am, inputs_embeds=base))
    return attr.detach().cpu().numpy(), float(attr.sum() - (fx - fb).sum())


# ---- word-level explanation for the dashboard ---------------------------------------------

def explain_text(model, tok, cfg: dict, text: str, target: str = "routing", steps: int = 32) -> dict:
    """Word-level IG scores for one narrative, using the same truncation as training."""
    model.eval()
    device = next(model.parameters()).device
    tc = cfg["tokens"]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    ids, offs = list(enc["input_ids"]), list(enc["offset_mapping"])
    prefix, suffix = special_tokens(tok)
    budget = tc["max_len"] - len(prefix) - len(suffix)
    if len(ids) > budget:
        head = tc["head_tokens"] if tc["truncation"] == "head_tail" else budget
        keep = list(range(head)) + list(range(len(ids) - (budget - head), len(ids)))
        ids, offs = [ids[i] for i in keep], [offs[i] for i in keep]
    full = torch.tensor(prefix + ids + suffix, device=device)
    special = torch.zeros(len(full), dtype=torch.bool, device=device)
    special[:len(prefix)] = True
    special[len(full) - len(suffix):] = True
    with torch.no_grad():
        out = model(full[None], torch.ones(1, len(full), dtype=torch.long, device=device))
    _, f = decision_target(model, out, target)
    attr, delta = integrated_gradients(model, full, special, tok.pad_token_id, f, steps=steps)
    attr = attr[len(prefix):len(full) - len(suffix)]
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    score = np.full(len(words), np.nan)
    starts = np.array([w[0] for w in words])
    for (s, e), v in zip(offs, attr):
        c = max(s, e - 1)  # last character of the token: sentencepiece offsets may include the leading space
        w = int(np.searchsorted(starts, c, side="right")) - 1
        if 0 <= w < len(words) and c < words[w][1]:
            score[w] = (0.0 if np.isnan(score[w]) else score[w]) + float(v)
    return {"words": [{"start": s, "end": e, "score": None if np.isnan(v) else float(v)}
                      for (s, e), v in zip(words, score)], "delta": delta, "n_tokens": int(len(full))}


def render_html(text: str, expl: dict, top_k: int = 12) -> str:
    """Highlight the words that pushed the decision up (blue) or down (orange); grey = not read
    (removed by the head+tail truncation). Only the strongest `top_k` words in each direction are shaded."""
    scores = np.array([w["score"] if w["score"] is not None else 0.0 for w in expl["words"]])
    scale = np.abs(scores).max() or 1.0
    pos = {int(i) for i in np.argsort(-scores)[:top_k] if scores[i] > 0}
    neg = {int(i) for i in np.argsort(scores)[:top_k] if scores[i] < 0}
    parts, last = [], 0
    for i, w in enumerate(expl["words"]):
        parts.append(html.escape(text[last:w["start"]]))
        word = html.escape(text[w["start"]:w["end"]])
        if w["score"] is None:
            parts.append(f'<span style="color:#8a8a8a">{word}</span>')
        elif i in pos or i in neg:
            a = 0.15 + 0.6 * abs(w["score"]) / scale
            rgb = "37,125,224" if i in pos else "244,114,48"
            parts.append(f'<span title="{w["score"]:+.3f}" style="background:rgba({rgb},{a:.2f});'
                         f'border-radius:3px;padding:0 1px">{word}</span>')
        else:
            parts.append(word)
        last = w["end"]
    parts.append(html.escape(text[last:]))
    return '<div style="line-height:1.7;font-size:14px">' + "".join(parts) + "</div>"


# ---- faithfulness evaluation ------------------------------------------------------------------

@torch.no_grad()
def _prob(model, seqs: list[np.ndarray], f, device, pad_id: int) -> np.ndarray:
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long, device=device)
    am = torch.zeros_like(ids)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.as_tensor(s, device=device)
        am[r, :len(s)] = 1
    return f(model(ids, am)).exp().float().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--set", default="val")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--random-draws", type=int, default=3)
    a = ap.parse_args()
    import transformers
    transformers.logging.set_verbosity_error()
    smoke = a.run.endswith("_smoke")
    cfg = run_config(a.run)
    set_seed(cfg["seed"])
    label_maps = load_json(processed_dir(cfg["data_config"]) / "label_maps.json")
    device, _ = device_and_bf16(cfg)
    model = build_model(cfg, label_maps, device, checkpoint_path(cfg, a.run)).eval()
    tok = load_tokenizer(cfg)
    df = load_set(a.set, cfg["data_config"], smoke=smoke)
    df = df.sample(n=min(a.n, len(df)), random_state=cfg["seed"]).reset_index(drop=True)
    tc = cfg["tokens"]
    seqs = encode_texts(df["text"], tok, tc["max_len"], tc["truncation"], tc["head_tokens"])
    prefix, suffix = special_tokens(tok)
    rng = np.random.default_rng(cfg["seed"])
    rows, deltas = [], []
    for i, s in enumerate(seqs):
        ids = torch.as_tensor(s, device=device)
        special = torch.zeros(len(s), dtype=torch.bool, device=device)
        special[:len(prefix)] = True
        special[len(s) - len(suffix):] = True
        with torch.no_grad():
            out = model(ids[None], torch.ones(1, len(s), dtype=torch.long, device=device))
        _, f = decision_target(model, out, "routing")
        attr, delta = integrated_gradients(model, ids, special, tok.pad_token_id, f, steps=a.steps)
        deltas.append(abs(delta))
        content = np.flatnonzero(~special.cpu().numpy())
        order = content[np.argsort(-attr[content], kind="stable")]
        p_full = float(_prob(model, [s], f, device, tok.pad_token_id)[0])
        row = {"p_full": p_full}
        for frac in a.fractions:
            k = max(1, int(round(frac * len(content))))
            drop_ig = np.delete(s, order[:k])
            keep_ig = np.concatenate([s[:len(prefix)], s[np.sort(order[:k])], s[len(s) - len(suffix):]])
            rand = [np.delete(s, rng.choice(content, k, replace=False)) for _ in range(a.random_draws)]
            p = _prob(model, [drop_ig, keep_ig, *rand], f, device, tok.pad_token_id)
            row[f"comp_ig@{frac}"] = p_full - float(p[0])
            row[f"suff_ig@{frac}"] = p_full - float(p[1])
            row[f"comp_random@{frac}"] = p_full - float(p[2:].mean())
        rows.append(row)
        if (i + 1) % 25 == 0:
            log.info("%d/%d explained", i + 1, len(seqs))
    summary = {"run": a.run, "set": a.set, "n": len(rows), "steps": a.steps,
               "mean_abs_completeness_delta": float(np.mean(deltas)),
               "mean_p_full": float(np.mean([r["p_full"] for r in rows]))}
    for frac in a.fractions:
        for key in ("comp_ig", "suff_ig", "comp_random"):
            v = np.array([r[f"{key}@{frac}"] for r in rows])
            summary[f"{key}@{frac}"] = {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v)))
                                        if len(v) > 1 else 0.0}
    out = resolve("runs") / f"explain_{a.run}"
    save_json(summary, out / "faithfulness.json")
    log.info("faithfulness: %s", {k: v for k, v in summary.items() if k.startswith("comp")})


if __name__ == "__main__":
    main()
