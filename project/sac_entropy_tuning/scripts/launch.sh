#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
repo_root="$(cd -- "$project_dir/../.." && pwd)"
cd "$repo_root"
usage() { echo "Usage: bash project/sac_entropy_tuning/scripts/launch.sh [--no-critic-entropy|--entropy-horizon] {all|1|2} [--dry-run]"; }
runs_dir="$project_dir/runs"
if [[ "${1:-}" == --entropy-horizon ]]; then
    shift
    wave1=(pql128_constant_80_a0p1 pql128_constant_85_a0p1 pql128_fixed_a0p05 pql128_fixed_a0p1)
    wave2=(pql8_constant_75_a0p1 pql16_constant_75_a0p1 pql32_constant_75_a0p1 pql64_constant_75_a0p1)
elif [[ "${1:-}" == --no-critic-entropy ]]; then
    shift
    wave1=(pql128_no_critic_entropy_raw_80_a0p05 pql128_no_critic_entropy_raw_85_a0p05
           pql128_no_critic_entropy_raw_fixed_a0p05 pql128_no_critic_entropy_raw_fixed_a0p1)
    wave2=(pql128_no_critic_entropy_std_75_a0p05 pql128_no_critic_entropy_std_75_a0p1
           pql128_no_critic_entropy_std_fixed_a0p05 pql128_no_critic_entropy_std_fixed_a0p1)
else
    wave1=(pql128_constant_75_a0p01 pql128_constant_75_a0p05 pql128_constant_75_a0p1 pql128_constant_90_a0p05)
    wave2=(pql128_adaptive_95_a0p5 pql128_adaptive_95_a0p1 pql128_normalized_q)
fi
case "${1:-}" in
    all) waves=(1 2) ;;
    1|2) waves=("$1") ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
dry_run=false
case "${2:-}" in
    --dry-run) dry_run=true ;;
    "") ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 2 )); then usage >&2; exit 2; fi

export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
batch_id="$(date -u +%Y%m%dT%H%M%SZ)_$$"
for wave in "${waves[@]}"; do
    if [[ "$wave" == 1 ]]; then recipes=("${wave1[@]}"); else recipes=("${wave2[@]}"); fi
    pids=()
    for index in "${!recipes[@]}"; do
        recipe="${recipes[index]}"
        devices="$((2*index)),$((2*index+1))"
        run_name="${recipe}_${batch_id}"
        trial_dir="$runs_dir/$run_name/trial_98"
        command=("$repo_root/.venv/bin/python" -m torch.distributed.run --standalone --nproc-per-node=2
                 --module pufferlib.pufferl_sac train "$project_dir/configs/$recipe.yaml"
                 "run_name=$run_name" "train.data_dir=$trial_dir/learner")
        printf 'Wave %s | GPU %s | %s | %s\n' "$wave" "$devices" "$recipe" "$trial_dir/console.log"
        if "$dry_run"; then continue; fi
        fast_results="$project_dir/results/training_carla_fast/$run_name"
        training_eval="$trial_dir/learner/eval/training"
        mkdir -p "$training_eval" "$fast_results"
        ln -srT "$fast_results" "$training_eval/carla_fast"
        CUDA_VISIBLE_DEVICES="$devices" SAC_ARTIFACT_DIR="$trial_dir" "${command[@]}" >"$trial_dir/console.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for index in "${!pids[@]}"; do
        if ! wait "${pids[index]}"; then
            echo "Training failed for ${recipes[index]}. See its console.log." >&2
            failed=1
        fi
    done
    if (( failed )); then exit 1; fi
done
