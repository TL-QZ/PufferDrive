#!/bin/bash
# Generic evaluation worker, submitted by pufferdrive_pipeline.sh with --dependency=afterok:<train job>.
# Evaluates final_model.pt and every best_models/*.pt of the run on the family's benchmark list, same
# evaluator arguments as the per-run evaluate_*.sh scripts. Appends the timing lines and the totals.
#
#   sbatch <resources> pufferdrive_eval_worker.sh NAME SEED BENCHMARKS BENCHMARK_CONFIG
set -euo pipefail

NAME=${1:?usage: pufferdrive_eval_worker.sh NAME SEED BENCHMARKS BENCHMARK_CONFIG}
SEED=${2:?}
BENCHMARKS=${3:?}
BENCHMARK_CONFIG=${4:?}

REPO=/projects/csail/p01-crowd/simulators/PufferDrive
EXP_DIR=$REPO/experiments/baseline_run_sync_2026-08-24/${NAME}_dt03
TIMING=$EXP_DIR/timing_seed${SEED}.txt

module add cuda/13.0
cd "$REPO"
source "$REPO/.venv/bin/activate"
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=0

echo "==== evaluation start $(date) job $SLURM_JOB_ID name $NAME seed $SEED ===="
printf 'eval_start\t%s\t%s\tjob=%s\n' "$(date +%s)" "$(date)" "$SLURM_JOB_ID" >> "$TIMING"
nvidia-smi || true

RUN_DIR=$(ls -d "$EXP_DIR"/baseline_run_sync_2026-08-24_${NAME}_dt03_*_seed${SEED} | head -1)
if [[ -z "$RUN_DIR" || ! -f "$RUN_DIR/config.yaml" ]]; then
    echo "No run directory with config.yaml for $NAME seed $SEED under $EXP_DIR" >&2
    exit 1
fi
if [[ ! -f "$BENCHMARK_CONFIG" ]]; then
    echo "Missing benchmark config: $BENCHMARK_CONFIG" >&2
    exit 1
fi

# Checkpoints: final, then every best. Output name <tag>_mean_metrics, tag = final_model or best_model.
CHECKPOINTS=()
[[ -f "$RUN_DIR/final_model.pt" ]] && CHECKPOINTS+=("$RUN_DIR/final_model.pt")
for BEST in "$RUN_DIR"/best_models/*.pt; do
    [[ -f "$BEST" ]] && CHECKPOINTS+=("$BEST")
done
if (( ${#CHECKPOINTS[@]} == 0 )); then
    echo "No checkpoints in $RUN_DIR" >&2
    exit 1
fi

wandb login --verify
for CHECKPOINT in "${CHECKPOINTS[@]}"; do
    case "$(basename "$CHECKPOINT")" in
        final_model.pt) TAG=final_model ;;
        *)              TAG=best_model ;;
    esac
    echo "----- $TAG $(basename "$CHECKPOINT") $(date)"
    printf 'eval_%s_start\t%s\t%s\n' "$TAG" "$(date +%s)" "$(date)" >> "$TIMING"
    puffer eval puffer_drive "$BENCHMARKS" \
        "load_model_path=$CHECKPOINT" \
        "eval.benchmark_config=$BENCHMARK_CONFIG" \
        "eval.output_name=${TAG}_mean_metrics" \
        "eval.num_agents=300" \
        "env.action_type=continuous" \
        "env.dt=0.1" \
        "env.resample_replay_to_dt=false" \
        "eval.action_selection=mean" \
        "eval.render_scenarios=false" \
        "eval.render_filter=null" \
        "eval.capture_observations=false" \
        "vec.num_envs=20" \
        "wandb=True" 2>&1 | grep -v "^\[goal_regen\]"
    printf 'eval_%s_end\t%s\t%s\n' "$TAG" "$(date +%s)" "$(date)" >> "$TIMING"
done

printf 'eval_end\t%s\t%s\tjob=%s\n' "$(date +%s)" "$(date)" "$SLURM_JOB_ID" >> "$TIMING"

# Totals from the timing lines: submit to train end, train chunks summed, eval, and submit to eval end.
python - "$TIMING" <<'EOF'
import sys
rows = [line.rstrip("\n").split("\t") for line in open(sys.argv[1]) if "\t" in line]
stamps = {}
chunk_seconds = 0
chunk_start = None
for row in rows:
    event, epoch = row[0], int(row[1]) if row[1].isdigit() else None
    if epoch is None:
        continue
    stamps.setdefault(event, epoch)
    if event == "train_chunk_start":
        chunk_start = epoch
    elif event in ("train_chunk_requeue", "train_end") and chunk_start is not None:
        chunk_seconds += epoch - chunk_start
        chunk_start = None
def fmt(seconds):
    return f"{seconds / 3600:.2f} h"
lines = []
if "submit" in stamps and "train_end" in stamps:
    lines.append(f"submit_to_train_end\t{fmt(stamps['train_end'] - stamps['submit'])}")
lines.append(f"train_compute\t{fmt(chunk_seconds)}")
if "eval_start" in stamps and "eval_end" in stamps:
    lines.append(f"eval_compute\t{fmt(stamps['eval_end'] - stamps['eval_start'])}")
if "submit" in stamps and "eval_end" in stamps:
    lines.append(f"submit_to_eval_end\t{fmt(stamps['eval_end'] - stamps['submit'])}")
with open(sys.argv[1], "a") as handle:
    handle.write("totals\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
EOF
echo "==== evaluation finished $(date) ===="