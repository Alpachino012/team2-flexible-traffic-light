"""Package the deployed system into a self-contained folder the dashboard (and the Docker image) loads
without the training data, the Hugging Face hub or a GPU.

    python -m src.app.export                      # headline system (ensemble) -> deploy/bundle
    python -m src.app.export --system single      # one model: smaller and faster on a CPU
    python -m src.app.export --smoke              # from the smoke runs (pipeline test)

Contents: member_<k>.pt (fp16 state dicts), tokenizer/, encoder_config/, system.json (model and token
settings, labels, hierarchy, temperatures, thresholds, OOD gate) and ood_state.npz. Everything in
system.json was fitted on validation by src.reproduce (runs/final/deploy_policy.json).
"""
from __future__ import annotations

import argparse
import json
import shutil

import torch

from ..data.splits import processed_dir
from ..models.runtime import checkpoint_path, load_tokenizer, run_config, trained_tasks
from ..utils import get_logger, load_config, load_json, resolve, save_json

log = get_logger("export")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--system", choices=["single", "ensemble"], default=None, help="default: the headline system")
    ap.add_argument("--out", default="deploy/bundle")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    P = load_config(a.config)
    sfx = "_smoke" if a.smoke else ""
    system = a.system or P["analysis"]["headline_system"]
    final = resolve(P["analysis"]["out_dir"] + sfx)
    deploy = load_json(final / "deploy_policy.json")
    if system not in deploy:
        raise SystemExit(f"no validation-fitted policy for '{system}' in {final / 'deploy_policy.json'}; "
                         "run python -m src.reproduce first")
    main_cfg = load_config(P["main_config"])
    seeds = (P["smoke"]["ensemble_seeds"] if a.smoke else P["ensemble_seeds"]) if system == "ensemble" else \
        [(P["smoke"]["ensemble_seeds"] if a.smoke else P["ensemble_seeds"])[0]]
    runs = [f"{main_cfg['run_name']}_s{s}{sfx}" for s in seeds]
    out = resolve(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cfg = run_config(runs[0])
    members = []
    for k, run in enumerate(runs):
        sd = torch.load(checkpoint_path(run_config(run), run), map_location="cpu", weights_only=True)
        torch.save({n: (v.half() if v.is_floating_point() else v) for n, v in sd.items()}, out / f"member_{k}.pt")
        members.append({"file": f"member_{k}.pt", "run": run})
        log.info("member %d: %s", k, run)
    load_tokenizer(cfg).save_pretrained(out / "tokenizer")
    from transformers import AutoConfig
    AutoConfig.from_pretrained(cfg["model"]["name"]).save_pretrained(out / "encoder_config")
    shutil.copy(final / "ood_state.npz", out / "ood_state.npz")
    label_maps = load_json(processed_dir(P["data_config"]) / "label_maps.json")
    model_cfg = {k: v for k, v in cfg["model"].items() if k not in ("tokenizer",)}
    save_json({"system": system, "members": members, "model": model_cfg, "tokens": cfg["tokens"],
               "loss": {"weights": cfg["loss"]["weights"]}, "tasks": trained_tasks(cfg),
               "label_maps": label_maps, "policy": deploy[system], "smoke": a.smoke}, out / "system.json")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 2**20
    log.info("bundle %s: %d member(s), %.0f MB", out, len(members), size)
    print(json.dumps({"bundle": str(out), "members": len(members), "size_mb": round(size)}))


if __name__ == "__main__":
    main()
