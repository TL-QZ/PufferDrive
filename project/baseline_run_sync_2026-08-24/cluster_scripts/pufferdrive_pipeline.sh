#!/usr/bin/env bash
# One entry point for every experiment: write the config, submit training, submit evaluation after it.
#
# Usage:
#   pufferdrive_pipeline.sh FAMILY NAME BASE SEED [key=value ...]
#     FAMILY  carla | nuplan | city        picks SLURM resources, benchmark config and benchmark lists
#     NAME    experiment name              config override_config/NAME.yaml, runs under experiments/.../NAME_dt03
#     BASE    yaml to derive from          override_config/BASE.yaml (NAME == BASE reuses the file as is)
#     SEED    0 | 1 | 2
#     key=value                            flat yaml keys, replace if present, append if not
#
#   Environment variables, all optional:
#     EVAL_SPACING=30        goal spacing (m) for the training-time and final evaluation. 30 uses the family's
#                            files as they are; any other value uses <file>_<spacing>m.yaml next to them and
#                            writes that file from the 30 m one if it does not exist yet.
#     TRAIN_EVAL_CONFIG=     explicit training-time benchmark yaml, wins over EVAL_SPACING
#     EVAL_CONFIG=           explicit final evaluation benchmark yaml, wins over EVAL_SPACING
#     EVAL_BENCHMARKS=       comma list for the final evaluation, replaces the family default; a list that
#                            contains nuplan_city gets the 300G evaluation node regardless of family
#     DRY_RUN=1              write the yaml, print everything, submit nothing
#
#   pufferdrive_pipeline.sh city nuplan_city_short nuplan_city 0 env.min_goal_spacing=4.0 env.max_goal_spacing=10.0
#   EVAL_SPACING=10 EVAL_BENCHMARKS=carla,nuplan_single,nuplan_multi,nuplan_city pufferdrive_pipeline.sh carla carla_short carla_short 0
#   DRY_RUN=1 pufferdrive_pipeline.sh carla carla_short carla_short 0
#
# Timing: experiments/.../NAME_dt03/timing_seedS.txt gets one line per event (submit, resources, every train chunk
# start and end, eval start and end) and the eval worker writes the elapsed per stage and the total at the end.
set -euo pipefail

if (( $# < 4 )); then
    sed -n '2,27p' "$0" >&2
    exit 2
fi
FAMILY=$1; NAME=$2; BASE=$3; SEED=$4; shift 4
OVERRIDES=("$@")
DRY_RUN="${DRY_RUN:-0}"
EVAL_SPACING="${EVAL_SPACING:-30}"
EVAL_BENCHMARKS_OVERRIDE="${EVAL_BENCHMARKS:-}"
TRAIN_EVAL_CONFIG_OVERRIDE="${TRAIN_EVAL_CONFIG:-}"
EVAL_CONFIG_OVERRIDE="${EVAL_CONFIG:-}"

REPO=/projects/csail/p01-crowd/simulators/PufferDrive
PROJECT=$REPO/project/baseline_run_sync_2026-08-24
SCRIPTS=$(dirname "$(readlink -f "$0")")
LOGS=/projects/csail/p01-crowd/logs
CONFIG=$PROJECT/override_config/$NAME.yaml
BASE_CONFIG=$PROJECT/override_config/$BASE.yaml
EXP_DIR=$REPO/experiments/baseline_run_sync_2026-08-24/${NAME}_dt03
TIMING=$EXP_DIR/timing_seed${SEED}.txt
CITY_EVAL_SBATCH="--partition=gpu --gres=gpu:1 --constraint=l40s --cpus-per-task=7 --mem=300G --time=2-00:00:00"

# ---- family profiles: SLURM resources and benchmarks at 30 m. Edit here, nowhere else. -----------------
case "$FAMILY" in
    carla)
        TRAIN_SBATCH="--partition=gpu --gres=gpu:2 --constraint=l40s --cpus-per-task=16 --mem=160G --time=14:00:00"
        EVAL_SBATCH="--partition=gpu --gres=gpu:1 --constraint=rtxa5000 --cpus-per-task=7 --mem=32G --time=2-00:00:00"
        TRAIN_BENCHMARKS="carla_fast"
        TRAIN_BENCHMARK_CONFIG=$PROJECT/override_config/evaluation_benchmarks.yaml
        EVAL_BENCHMARKS="carla,nuplan_single,nuplan_multi"
        EVAL_BENCHMARK_CONFIG=$PROJECT/override_config/evaluation_benchmarks.yaml
        ;;
    nuplan)
        TRAIN_SBATCH="--partition=gpu --gres=gpu:2 --constraint=rtxa5000 --cpus-per-task=16 --mem=128G --time=14:00:00"
        EVAL_SBATCH="--partition=gpu --gres=gpu:1 --constraint=rtxa5000 --cpus-per-task=7 --mem=32G --time=2-00:00:00"
        TRAIN_BENCHMARKS="carla_fast"
        TRAIN_BENCHMARK_CONFIG=$PROJECT/override_config/evaluation_benchmarks.yaml
        EVAL_BENCHMARKS="carla,nuplan_single,nuplan_multi"
        EVAL_BENCHMARK_CONFIG=$PROJECT/override_config/evaluation_benchmarks.yaml
        ;;
    city)
        TRAIN_SBATCH="--partition=gpu --gres=gpu:2 --constraint=l40s --cpus-per-task=16 --mem=360G --time=14:00:00"
        EVAL_SBATCH="$CITY_EVAL_SBATCH"
        TRAIN_BENCHMARKS="carla_fast,nuplan_city_fast"
        TRAIN_BENCHMARK_CONFIG=$PROJECT/override_config/evaluation_benchmarks_city_train.yaml
        EVAL_BENCHMARKS="carla,nuplan_single,nuplan_multi,nuplan_city"
        EVAL_BENCHMARK_CONFIG=$PROJECT/override_config/evaluation_benchmarks_city.yaml
        ;;
    *)
        echo "FAMILY must be carla, nuplan or city. Got: $FAMILY" >&2
        exit 2
        ;;
esac

if [[ ! -f "$BASE_CONFIG" ]]; then
    echo "Missing base config: $BASE_CONFIG" >&2
    exit 1
fi
if [[ "$FAMILY" == "city" && ! -f "$TRAIN_BENCHMARK_CONFIG" ]]; then
    # Training-time copy of the city benchmark file: neighbor cache off, batch 2 on the city entries,
    # so the in-process evaluation does not add 200 GB on top of the training footprint.
    cp "$EVAL_BENCHMARK_CONFIG" "$TRAIN_BENCHMARK_CONFIG"
    sed -i '100,$ s/use_neighbor_cache: 1/use_neighbor_cache: 0/; 100,$ s/max_scenarios_per_batch: 4/max_scenarios_per_batch: 2/' "$TRAIN_BENCHMARK_CONFIG"
    echo "wrote $TRAIN_BENCHMARK_CONFIG"
fi

# ---- evaluation spacing: derive <file>_<spacing>m.yaml from the 30 m file, writing it once if missing ----
spacing_variant() {
    local source_yaml=$1 spacing=$2 spacing_value target_yaml
    if [[ "$spacing" == "30" || "$spacing" == "30.0" ]]; then
        echo "$source_yaml"
        return
    fi
    spacing_value=$spacing
    [[ "$spacing_value" == *.* ]] || spacing_value="${spacing}.0"
    target_yaml="${source_yaml%.yaml}_${spacing}m.yaml"
    if [[ ! -f "$target_yaml" ]]; then
        sed "s/min_goal_spacing: 30.0/min_goal_spacing: ${spacing_value}/; s/max_goal_spacing: 30.0/max_goal_spacing: ${spacing_value}/" "$source_yaml" > "$target_yaml"
        echo "wrote $target_yaml" >&2
    fi
    echo "$target_yaml"
}
TRAIN_BENCHMARK_CONFIG=$(spacing_variant "$TRAIN_BENCHMARK_CONFIG" "$EVAL_SPACING")
EVAL_BENCHMARK_CONFIG=$(spacing_variant "$EVAL_BENCHMARK_CONFIG" "$EVAL_SPACING")
[[ -n "$TRAIN_EVAL_CONFIG_OVERRIDE" ]] && TRAIN_BENCHMARK_CONFIG=$TRAIN_EVAL_CONFIG_OVERRIDE
[[ -n "$EVAL_CONFIG_OVERRIDE" ]] && EVAL_BENCHMARK_CONFIG=$EVAL_CONFIG_OVERRIDE
[[ -n "$EVAL_BENCHMARKS_OVERRIDE" ]] && EVAL_BENCHMARKS=$EVAL_BENCHMARKS_OVERRIDE
if [[ "$EVAL_BENCHMARKS" == *nuplan_city* ]]; then
    EVAL_SBATCH="$CITY_EVAL_SBATCH"
fi
for REQUIRED in "$TRAIN_BENCHMARK_CONFIG" "$EVAL_BENCHMARK_CONFIG"; do
    if [[ ! -f "$REQUIRED" ]]; then
        echo "Missing benchmark config: $REQUIRED" >&2
        exit 1
    fi
done

# ---- config: base plus group name plus family benchmarks plus overrides --------------------------------
set_key() {
    if grep -q "^$2:" "$1"; then
        sed -i "s#^$2:.*#$2: $3#" "$1"
    else
        printf '%s: %s\n' "$2" "$3" >> "$1"
    fi
}
if [[ "$NAME" != "$BASE" ]]; then
    sed "s/${BASE}_dt03/${NAME}_dt03/g" "$BASE_CONFIG" > "$CONFIG"
fi
set_key "$CONFIG" wandb_group "baseline_run_sync_2026-08-24_${NAME}_dt03"
set_key "$CONFIG" train.evaluation_benchmarks "$TRAIN_BENCHMARKS"
set_key "$CONFIG" eval.benchmark_config "$TRAIN_BENCHMARK_CONFIG"
for OVERRIDE in "${OVERRIDES[@]:-}"; do
    [[ -z "$OVERRIDE" ]] && continue
    set_key "$CONFIG" "${OVERRIDE%%=*}" "${OVERRIDE#*=}"
done

echo "== config $CONFIG"
grep -n "goal_source\|goal_regen_mode\|goal_spacing\|num_goals\|map_dir\|num_maps\|reward_velocity\|evaluation_benchmarks\|benchmark_config\|wandb_group\|total_timesteps" "$CONFIG"
echo "== eval spacing: ${EVAL_SPACING} m   train-time config: $TRAIN_BENCHMARK_CONFIG"
echo "== final eval config: $EVAL_BENCHMARK_CONFIG"
echo "== train sbatch: $TRAIN_SBATCH"
echo "== eval  sbatch: $EVAL_SBATCH   benchmarks: $EVAL_BENCHMARKS"

if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY_RUN=1: nothing submitted"
    exit 0
fi

mkdir -p "$EXP_DIR" "$LOGS"
printf 'submit\t%s\t%s\n' "$(date +%s)" "$(date)" >> "$TIMING"
printf 'resources\ttrain=%s\teval=%s\teval_spacing=%s\n' "$TRAIN_SBATCH" "$EVAL_SBATCH" "$EVAL_SPACING" >> "$TIMING"

TRAIN_JOB=$(sbatch --parsable $TRAIN_SBATCH --job-name="pd-train-$NAME" --signal=B:USR1@300 --requeue --open-mode=append \
    --output="$LOGS/pd-train-${NAME}-seed${SEED}-%j.out" \
    "$SCRIPTS/pufferdrive_train_worker.sh" "$NAME" "$SEED")
echo "train job $TRAIN_JOB  log $LOGS/pd-train-${NAME}-seed${SEED}-${TRAIN_JOB}.out"

EVAL_JOB=$(sbatch --parsable $EVAL_SBATCH --job-name="pd-eval-$NAME" --dependency=afterok:$TRAIN_JOB \
    --output="$LOGS/pd-eval-${NAME}-seed${SEED}-%j.out" \
    "$SCRIPTS/pufferdrive_eval_worker.sh" "$NAME" "$SEED" "$EVAL_BENCHMARKS" "$EVAL_BENCHMARK_CONFIG")
echo "eval  job $EVAL_JOB  (after $TRAIN_JOB)  log $LOGS/pd-eval-${NAME}-seed${SEED}-${EVAL_JOB}.out"
printf 'jobs\ttrain=%s\teval=%s\n' "$TRAIN_JOB" "$EVAL_JOB" >> "$TIMING"