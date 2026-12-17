#!/bin/bash
# Generic training worker, submitted by pufferdrive_pipeline.sh with the SLURM resources on the sbatch line.
# Same logic as the per-run wrappers (resume an existing seed directory, requeue 300 s before walltime), with
# the run name as an argument and the launch logic inlined, so there is no per-run launch script.
#
#   sbatch <resources> pufferdrive_train_worker.sh NAME SEED
#
# Timing lines written here: train_chunk_start, gpu (device names), gpu_util (mean utilization of the chunk),
# flops (from the profile pufferl.py writes into the run directory), train_chunk_requeue, train_end.
# The eval worker sums the timestamped lines at the end.
set -euo pipefail

NAME=${1:?usage: pufferdrive_train_worker.sh NAME SEED}
SEED=${2:?usage: pufferdrive_train_worker.sh NAME SEED}

REPO=/projects/csail/p01-crowd/simulators/PufferDrive
PROJECT=$REPO/project/baseline_run_sync_2026-08-24
CONFIG=$PROJECT/override_config/$NAME.yaml
RUN_NAME_PREFIX="baseline_run_sync_2026-08-24_${NAME}_dt03"
EXP_DIR=$REPO/experiments/baseline_run_sync_2026-08-24/${NAME}_dt03
TIMING=$EXP_DIR/timing_seed${SEED}.txt

module add cuda/13.0
cd "$REPO"
source "$REPO/.venv/bin/activate"
export PYTHONNOUSERSITE=1
export NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0,1

mkdir -p "$EXP_DIR"
echo "==== chunk start $(date) job $SLURM_JOB_ID name $NAME seed $SEED ===="
printf 'train_chunk_start\t%s\t%s\tjob=%s\n' "$(date +%s)" "$(date)" "$SLURM_JOB_ID" >> "$TIMING"
nvidia-smi || true
printf 'gpu\t%s\tjob=%s\n' "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | paste -sd, - || echo unknown)" "$SLURM_JOB_ID" >> "$TIMING"

if [[ ! -f "$CONFIG" ]]; then
    echo "Missing config: $CONFIG" >&2
    exit 1
fi

# Resume if a run directory for this seed already exists (requeued chunk), otherwise start a new run.
EXISTING=$(find "$EXP_DIR" -maxdepth 1 -type d -name "${RUN_NAME_PREFIX}_*_seed${SEED}" 2>/dev/null | head -1)
if [[ -n "$EXISTING" ]]; then
    RUN_NAME=$(basename "$EXISTING")
    echo "==== resuming $RUN_NAME ===="
else
    RUN_NAME="${RUN_NAME_PREFIX}_$(date +%Y-%m-%d_%H-%M-%S)_seed${SEED}"
    echo "==== fresh launch $RUN_NAME ===="
fi
DATA_DIR=$EXP_DIR/$RUN_NAME

requeue_handler() {
    echo "==== walltime approaching, requeueing $(date) ===="
    printf 'train_chunk_requeue\t%s\t%s\tjob=%s\n' "$(date +%s)" "$(date)" "$SLURM_JOB_ID" >> "$TIMING"
    scontrol requeue "$SLURM_JOB_ID"
}
trap requeue_handler USR1

mapfile -t CONFIG_ARGS < <(python "$PROJECT/yaml_overrides.py" "$CONFIG")
CONFIG_ARGS+=(
    "vec.num_envs=20"
    "vec.batch_size=10"
    "train.minibatch_size=128000"
    "train.max_minibatch_size=32000"
    "train.seed=${SEED}"
    "train.data_dir=${DATA_DIR}"
    "run_name=${RUN_NAME}"
)
TRAIN_COMMAND=(torchrun --standalone --nnodes=1 --nproc-per-node=2 --max_restarts=0 -m pufferlib.pufferl train puffer_drive "${CONFIG_ARGS[@]}")

printf 'Run:     %s (seed %s)\nConfig:  %s\nOutput:  %s\nCommand:' "$RUN_NAME" "$SEED" "$CONFIG" "$DATA_DIR"
printf ' %q' "${TRAIN_COMMAND[@]}"
printf '\n'

VISIBLE_GPUS=$(python -c 'import torch; print(torch.cuda.device_count())')
if (( VISIBLE_GPUS != 2 )); then
    echo "Expected exactly two visible CUDA GPUs, found ${VISIBLE_GPUS}." >&2
    exit 1
fi

# GPU utilization sampled every 10 s for the whole chunk, one CSV per job next to the timing file. The mean SM
# utilization goes into the timing file at the end, so wall time can be normalized across GPU types as
# hours x peak TFLOPS x utilization, alongside the measured FLOPs that pufferl.py profiles.
GPU_SAMPLES=$EXP_DIR/gpu_samples_seed${SEED}_job${SLURM_JOB_ID}.csv
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,power.draw,clocks.sm --format=csv,noheader,nounits -l 10 > "$GPU_SAMPLES" &
SAMPLER_PID=$!

mkdir -p "$DATA_DIR"
"${TRAIN_COMMAND[@]}" &
TRAIN_PID=$!
TRAIN_STATUS=0
wait "$TRAIN_PID" || TRAIN_STATUS=$?

kill "$SAMPLER_PID" 2>/dev/null || true
GPU_UTIL_SUMMARY=$(python - "$GPU_SAMPLES" <<"EOF"
import sys
rows = [line.split(",") for line in open(sys.argv[1]) if line.count(",") >= 6]
if rows:
    util = sum(float(r[3]) for r in rows) / len(rows)
    power = sum(float(r[5]) for r in rows) / len(rows)
    print(f"mean_sm_util={util:.1f}\tmean_power_w={power:.1f}\tsamples={len(rows)}")
else:
    print("no_samples")
EOF
)
printf "gpu_util\t%s\tjob=%s\n" "$GPU_UTIL_SUMMARY" "$SLURM_JOB_ID" >> "$TIMING"

if (( TRAIN_STATUS != 0 )); then
    echo "==== training exited with status $TRAIN_STATUS $(date) ====" >&2
    exit "$TRAIN_STATUS"
fi

echo "==== training process exited cleanly $(date) - no requeue ===="
printf 'train_end\t%s\t%s\tjob=%s\n' "$(date +%s)" "$(date)" "$SLURM_JOB_ID" >> "$TIMING"