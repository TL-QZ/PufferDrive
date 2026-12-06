#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$DIR/../.." && pwd)"
usage() { echo "Usage: launch.sh {tes|tes_n4|tes_n16|tes_n32|tes_n64|pql|pql_h32|retrace|retrace_h16|retrace_h64} [--gpus ID[,ID...]] [--output-dir PATH] [--no-wandb] [key=value]"; }
fail() { echo "launch.sh: $1" >&2; exit 2; }

recipe="${1:-}"
recipe_dir="$DIR"
retrace_dir="$ROOT/project/sac_retrace_4b_round1"
multi_step_dir="$ROOT/project/sac_multi_step_4b_round1"
case "$recipe" in
    tes) gpus=0,1 ;;
    tes_n4) gpus=0,1; recipe_dir="$multi_step_dir" ;;
    tes_n16) gpus=2,3; recipe_dir="$multi_step_dir" ;;
    tes_n32) gpus=4,5; recipe_dir="$multi_step_dir" ;;
    tes_n64) gpus=6,7; recipe_dir="$multi_step_dir" ;;
    pql) gpus=2,3 ;;
    pql_h32) gpus=6,7 ;;
    retrace) gpus=0,1; recipe_dir="$retrace_dir" ;;
    retrace_h16) gpus=4,5; recipe_dir="$retrace_dir" ;;
    retrace_h64) gpus=6,7; recipe_dir="$retrace_dir" ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
shift
output_dir=""
no_wandb=false
overrides=()
while (($#)); do
    case "$1" in
        --gpus) (($# >= 2)) || fail "--gpus requires two IDs"; gpus="$2"; shift 2 ;;
        --output-dir) (($# >= 2)) || fail "--output-dir requires a path"; output_dir="$2"; shift 2 ;;
        --no-wandb) no_wandb=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *=*) overrides+=("$1"); shift ;;
        *) fail "unknown argument: $1" ;;
    esac
done
[[ "$gpus" =~ ^[0-9]+(,[0-9]+)*$ ]] || fail "use comma-separated numeric GPU IDs"
IFS=, read -ra gpu_ids <<< "$gpus"
declare -A seen=()
for gpu in "${gpu_ids[@]}"; do
    [[ ! -v "seen[$gpu]" ]] || fail "GPU IDs must be distinct"
    seen[$gpu]=1
done
stamp="$(date -u +%Y%m%dT%H%M%SZ)_$$"
[[ -n "$output_dir" ]] || output_dir="$recipe_dir/runs/${recipe}_gpu_4b_${stamp}"
[[ "$output_dir" == /* ]] || output_dir="$ROOT/$output_dir"
cd "$ROOT"
python_bin="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ "$python_bin" == */* ]]; then
    [[ -x "$python_bin" ]] || fail "Python not executable: $python_bin (set PYTHON=/path/to/python)"
else
    command -v "$python_bin" >/dev/null || fail "Python not found: $python_bin"
fi
mkdir -p "$output_dir"
output_dir="$(cd -- "$output_dir" && pwd)"
trial_dir="$output_dir/trial_98"
mkdir "$trial_dir"
mkdir "$trial_dir/learner"
run_name="$(basename -- "$output_dir")_trial_98"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$gpus" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 WANDB_MODE="${WANDB_MODE:-online}"
export SAC_ARTIFACT_DIR="$trial_dir"
overrides+=("run_name=$run_name" "train.data_dir=$trial_dir/learner")
[[ "$no_wandb" == true ]] && overrides+=("wandb=false")
printf 'run=%s recipe=%s gpus=%s output=%s python=%s wandb=%s log=%s\n' \
    "$run_name" "$recipe" "$gpus" "$output_dir" "$python_bin" \
    "$([[ "$no_wandb" == true ]] && echo disabled || echo "$WANDB_MODE")" "$trial_dir/console.log"
"$python_bin" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="${#gpu_ids[@]}" \
    --module pufferlib.pufferl_sac train "$recipe_dir/$recipe.yaml" "${overrides[@]}" \
    2>&1 | tee "$trial_dir/console.log"
