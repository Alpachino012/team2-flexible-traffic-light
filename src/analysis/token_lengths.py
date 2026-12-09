"""Token-length distribution of training narratives per candidate encoder (compute planning).

    python -m src.analysis.token_lengths --n 20000
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..utils import get_logger, load_config, resolve, save_json

log = get_logger("token_lengths")
MODELS = ["bert-base-uncased", "roberta-base", "microsoft/deberta-v3-base"]


def _encoder(name: str):
    """Return a callable texts -> list[len]; prefers transformers, falls back to `tokenizers`."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(name)
        return lambda texts: [len(x) for x in tok(texts, add_special_tokens=True)["input_ids"]]
    except Exception as e:  # transformers missing, or sentencepiece unavailable for DeBERTa-v3
        log.info("%s: transformers tokenizer unavailable (%s); trying `tokenizers`", name, type(e).__name__)
        from tokenizers import Tokenizer

        tok = Tokenizer.from_pretrained(name)
        return lambda texts: [len(e.ids) for e in tok.encode_batch(texts)]


def main(config_path: str, n: int) -> None:
    cfg = load_config(config_path)
    df = pd.read_parquet(resolve(cfg["paths"]["processed_dir"]) / "main.parquet", columns=["split", "text", "n_words"])
    sample = df[df["split"] == "train"].sample(min(n, (df["split"] == "train").sum()), random_state=cfg["seed"])
    out = {"n_sampled": len(sample)}
    for name in MODELS:
        try:
            lens = np.array(_encoder(name)(sample["text"].tolist()))
        except Exception as e:
            log.warning("skipping %s: %s", name, e)
            out[name] = {"error": str(e)}
            continue
        out[name] = {
            "quantiles": {str(q): int(np.quantile(lens, q)) for q in (0.5, 0.75, 0.9, 0.95, 0.99)},
            "mean": float(lens.mean()),
            "share_le_256": float((lens <= 256).mean()),
            "share_le_384": float((lens <= 384).mean()),
            "share_le_512": float((lens <= 512).mean()),
            "mean_len_if_truncated_512": float(np.minimum(lens, 512).mean()),
            "tokens_per_word": float(lens.sum() / sample["n_words"].sum()),
        }
        log.info("%s: %s", name, out[name])
    save_json(out, resolve(cfg["paths"]["stats_dir"]) / "token_lengths.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--n", type=int, default=20000)
    a = ap.parse_args()
    main(a.config, a.n)
