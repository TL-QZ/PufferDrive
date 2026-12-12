#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir/../.."
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WANDB_MODE=online

if (( $# > 1 )) || [[ $# == 1 && $1 != --dry-run ]]; then
    echo "Usage: bash project/sac_q_gap_ema/launch.sh [--dry-run]" >&2
    exit 2
fi
IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}"
if (( ${#gpus[@]} != 8 )) || [[ $(printf '%s\n' "${gpus[@]}" | sort -u | wc -l) != 8 ]]; then
    echo "Expected eight distinct devices in CUDA_VISIBLE_DEVICES" >&2
    exit 2
fi

batch="$(date -u +%Y%m%dT%H%M%SZ)_$$"
jobs=(pql16_constant_75_a0p1_ema0p99 pql16_constant_75_a0p1_cap2_diagnostic
      pql16_constant_75_a0p1_ema0p999 pql16_constant_75_a0p1_ema0p9999)
pids=()
for index in "${!jobs[@]}"; do
    job="${jobs[index]}"
    devices="${gpus[2*index]},${gpus[2*index+1]}"
    recipe="$project_dir/configs/$job.yaml"
    trial_dir="$project_dir/runs/$batch/$job/trial_98"
    if [[ $job == *_diagnostic ]]; then
        recipe="$PWD/project/pql16_diagnostic/pql16.yaml"
        trial_dir="$PWD/project/pql16_diagnostic/runs/${job}_$batch/trial_98"
    fi
    [[ -f "$recipe" ]] || { echo "Missing $recipe" >&2; exit 2; }
    printf 'GPUs %s | %s | %s\n' "$devices" "$job" "$trial_dir/console.log"
    if [[ ${1:-} == --dry-run ]]; then continue; fi
    mkdir -p "$trial_dir"
    CUDA_VISIBLE_DEVICES="$devices" SAC_ARTIFACT_DIR="$trial_dir" \
        python -m torch.distributed.run --standalone --nproc-per-node=2 \
        --module pufferlib.pufferl_sac train "$recipe" \
        "run_name=${job}_$batch" "train.data_dir=$trial_dir/learner" \
        >"$trial_dir/console.log" 2>&1 &
    pids+=("$!")
done

failed=0
for index in "${!pids[@]}"; do
    if ! wait "${pids[index]}"; then
        echo "Failed ${jobs[index]}" >&2
        failed=1
    fi
done
exit "$failed"
