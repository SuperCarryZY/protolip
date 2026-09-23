#!/bin/bash
#SBATCH --job-name=protolip_k39
#SBATCH --account=loni_protolip
#SBATCH --partition=gpu4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/protolip_k39_%j.out
#SBATCH --error=logs/protolip_k39_%j.err

set -euo pipefail

# Change these paths for your checkout and environment.
REPO_ROOT=/work/yan/itemlized_prototype/code
PYTHON=/work/yan/miniconda3/envs/myenv-py310/bin/python
PACKAGE_DIR="$REPO_ROOT/release/protolip_k39_training"

mkdir -p "$REPO_ROOT/logs"
cd "$REPO_ROOT"

export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO_ROOT/pip_pkgs:$REPO_ROOT:${PYTHONPATH:-}"
export HF_HOME=/work/yan/itemlized_prototype/hf_cache
export TRANSFORMERS_CACHE="$HF_HOME"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=16

"$PYTHON" "$PACKAGE_DIR/train_k39.py" \
  --repo-root "$REPO_ROOT" \
  --manifest "$REPO_ROOT/data/query_manifest_taxv2_fullplus_familyphrases_full_allitems.jsonl" \
  --checkpoint "$REPO_ROOT/checkpoints/itemizedclip_natural.pt" \
  --feature-dir "$REPO_ROOT/outputs/natural_taxv2_fullplus_full_allitems_sharded_features" \
  --output-dir "$REPO_ROOT/outputs/protolip_k39_nokd_m512_b1024"
