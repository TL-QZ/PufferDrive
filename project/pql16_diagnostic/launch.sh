#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir/../.."
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WANDB_MODE=online
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
name="pql16_constant_75_a0p1_cap2_diagnostic_$(date -u +%Y%m%dT%H%M%SZ)_$$"
export SAC_ARTIFACT_DIR="$project_dir/runs/$name/trial_98"
mkdir -p "$SAC_ARTIFACT_DIR"
python -m torch.distributed.run --standalone --nproc-per-node=2 \
    --module pufferlib.pufferl_sac train "$project_dir/pql16.yaml" \
    "run_name=$name" "train.data_dir=$SAC_ARTIFACT_DIR/learner" \
    2>&1 | tee "$SAC_ARTIFACT_DIR/console.log"
