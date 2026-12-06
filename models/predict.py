"""Score a trained run on evaluation sets and save prediction bundles for the analysis stage.

    python -m src.models.predict --run e4_deberta_hier_s42 --sets val ood_val
    python -m src.models.predict --run e4_deberta_hier_s42 --sets test ood_test --final
    python -m src.models.predict --run e4_deberta_hier_s42 --sets train val --embeddings --mc 10

Writes runs/<run>/preds_<set>.npz:
  complaint_id, probs_<product|issue|subissue[|pair|triple]>   (same format as evaluate.save_bundle)
  lse_<head>        logsumexp of the raw logits (energy OOD score = -lse)
  emb               pooled encoder embedding, float16           (--embeddings; Mahalanobis OOD score)
  mc_probs_<key>    mean over MC-dropout passes                  (--mc T)
  mc_ent_<key>      mean per-pass entropy, so MI = H(mc_probs) - mc_ent
Test-period sets (test, ood_test) need --final and are logged in runs/test_access.log.
Run names ending in _smoke use the smoke stand-in sets and never read the test months.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from ..data.splits import load_set, processed_dir
from ..eval.evaluate import evaluate, headline
from ..utils import get_logger, load_json, resolve, set_seed
from .runtime import build_model, checkpoint_path, device_and_bf16, encode_df, infer, load_tokenizer, run_config, token_cache

log = get_logger("predict")


def bundle_has(path, keys: list[str]) -> bool:
    if not path.exists():
        return False
    with np.load(path) as z:
        return all(any(f == k or f.startswith(k + "_") for f in z.files) for k in keys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name, e.g. e4_deberta_hier_s42")
    ap.add_argument("--sets", nargs="+", default=["val"])
    ap.add_argument("--mc", type=int, default=0, help="MC-dropout passes (0 = off)")
    ap.add_argument("--embeddings", action="store_true")
    ap.add_argument("--final", action="store_true", help="allow the held-out test-period sets")
    ap.add_argument("--skip-existing", action="store_true", help="skip sets whose bundle already has these outputs")
    ap.add_argument("--batch-size", type=int, default=None)
    a = ap.parse_args()

    import transformers
    transformers.logging.set_verbosity_error()
    cfg = run_config(a.run)
    smoke = a.run.endswith("_smoke")
    set_seed(cfg["seed"])
    run_dir = resolve("runs") / a.run
    dcfg_path = cfg["data_config"]
    label_maps = load_json(processed_dir(dcfg_path) / "label_maps.json")
    device, bf16 = device_and_bf16(cfg)
    want = ["probs", "lse"] + (["emb"] if a.embeddings else []) + (["mc_probs"] if a.mc else [])
    todo = [s for s in a.sets if not (a.skip_existing and bundle_has(run_dir / f"preds_{s}.npz", want))]
    if not todo:
        log.info("%s: all requested bundles exist", a.run)
        return
    model = build_model(cfg, label_maps, device, checkpoint_path(cfg, a.run))
    tok = load_tokenizer(cfg)
    bs = a.batch_size or cfg["runtime"]["eval_batch_size"]
    nw = 0 if os.name == "nt" else cfg["runtime"]["num_workers"]
    for s in todo:
        df = load_set(s, dcfg_path, final=a.final, smoke=smoke)
        t0 = time.time()
        ds = encode_df(df, tok, cfg, token_cache(cfg, s, smoke), log)
        res = infer(model, ds, tok.pad_token_id, device, bf16, bs, mc_passes=a.mc,
                    embeddings=a.embeddings, seed=cfg["seed"], num_workers=nw)
        path = run_dir / f"preds_{s}.npz"
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, complaint_id=df["complaint_id"].to_numpy(), **res)
        os.replace(tmp, path)
        msg = ""
        if s in ("val", "test"):  # quick sanity line; the analysis stage computes everything properly
            probs = {k[6:]: v for k, v in res.items() if k.startswith("probs_")}
            msg = str(headline(evaluate(df, probs, label_maps, by_month=False, by_group=False, curves=False)))
        log.info("%s %s: %d rows in %.0fs -> %s %s", a.run, s, len(df), time.time() - t0, path.name, msg)


if __name__ == "__main__":
    main()
