#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir/../.."
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WANDB_MODE=online

batch_id="$(date -u +%Y%m%dT%H%M%SZ)_$$"
batch_dir="$project_dir/runs/$batch_id"
mkdir -p "$batch_dir"
exec > >(tee "$batch_dir/launcher.log") 2>&1

wave1=(pql8_constant_80_a0p1_cap2 pql16_constant_75_a0p1_cap2 pql32_constant_75_a0p1_cap2 pql64_constant_75_a0p1_cap2)
wave2=(pql8_constant_80_a0p1_cap4 pql16_constant_75_a0p1_cap4 pql32_constant_75_a0p1_cap4 pql64_constant_75_a0p1_cap4)
for wave in 1 2; do
    if [[ "$wave" == 1 ]]; then recipes=("${wave1[@]}"); else recipes=("${wave2[@]}"); fi
    pids=()
    for index in "${!recipes[@]}"; do
        recipe="${recipes[index]}"
        devices="$((2*index)),$((2*index+1))"
        trial_dir="$batch_dir/$recipe/trial_98"
        mkdir -p "$trial_dir"
        printf 'Wave %s | GPUs %s | %s | %s\n' "$wave" "$devices" "$recipe" "$trial_dir/console.log"
        CUDA_VISIBLE_DEVICES="$devices" SAC_ARTIFACT_DIR="$trial_dir" \
            python -m torch.distributed.run --standalone --nproc-per-node=2 \
            --module pufferlib.pufferl_sac train "$project_dir/configs/$recipe.yaml" \
            "run_name=${recipe}_${batch_id}" "train.data_dir=$trial_dir/learner" \
            >"$trial_dir/console.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for index in "${!pids[@]}"; do
        if wait "${pids[index]}"; then
            printf 'Completed %s\n' "${recipes[index]}"
        else
            printf 'Failed %s\n' "${recipes[index]}"
            failed=1
        fi
    done
    if (( failed )); then exit 1; fi
done
