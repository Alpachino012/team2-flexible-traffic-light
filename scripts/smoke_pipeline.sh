#!/bin/bash
#SBATCH --job-name=triage-smoke-pipeline
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm-%x-%j.out
#
# Every pipeline stage once on the GPU with tiny random encoders and small samples (no test months):
# checks the CUDA / bf16 code paths of prediction, MC dropout, active learning, retraining and
# Integrated Gradients before the real run. Needs the tiny models first (terminal, with internet):
#   python -m src.models.download --smoke-models
#   sbatch scripts/smoke_pipeline.sh
# Outputs go to runs/*_smoke and runs/final_smoke (git-ignored).

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}"
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
export HF_HOME="$PWD/.hf_cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

nvidia-smi -L
python -m src.pipeline --smoke && echo "pipeline smoke test passed"
