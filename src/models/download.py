"""Download encoders + tokenizers into the repository's model cache (.hf_cache, see __init__.py).

Run once where there is internet, e.g. the JupyterLab terminal; Slurm jobs then load the models
offline from the same folder (scripts/train.sh sets HF_HUB_OFFLINE=1).

    python -m src.models.download                        # bert-base-uncased, roberta-base, deberta-v3-base
    python -m src.models.download prajjwal1/bert-tiny    # any other model
    python -m src.models.download --smoke-models         # also the tiny test encoders of the pipeline smoke test
"""
from __future__ import annotations

import argparse
import os

from ..utils import get_logger

DEFAULT = ["bert-base-uncased", "roberta-base", "microsoft/deberta-v3-base"]
log = get_logger("download")


def main(names: list[str]) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    log.info("cache: %s", os.environ["HF_HOME"])
    for name in names:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModel.from_pretrained(name, dtype=torch.float32)
        n = sum(p.numel() for p in model.parameters())
        log.info("%-28s %5.0fM parameters, hidden %d, vocab %d, tokenizer %s", name, n / 1e6,
                 model.config.hidden_size, len(tok), type(tok).__name__)
        del model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=DEFAULT)
    ap.add_argument("--smoke-models", action="store_true", help="add the tiny encoders used by src.pipeline --smoke")
    a = ap.parse_args()
    names = list(a.models)
    if a.smoke_models:
        from ..utils import load_config
        names += list(load_config("configs/pipeline.yaml")["smoke"]["models"].values())
    main(names)