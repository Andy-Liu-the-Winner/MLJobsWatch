#!/bin/bash
#SBATCH --job-name=mljw-train
# Account: not set here. Export SBATCH_ACCOUNT=<your-allocation> before running the monitor.
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus-per-node=1
#SBATCH --time=00:10:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=slurm-%j.out
#
# Test workload launcher. Written for the monitor to submit; the monitor passes fixes as
# environment variables (RESUME_FROM, BATCH_SIZE, MLJW_FAULT_FILE) and as sbatch arguments
# (--exclude=<nodes>, --time=..., --mem=...). For 2-GPU DDP submit with
#   sbatch --gpus-per-node=2 --cpus-per-task=16 train.sbatch
# The number of GPUs is read from Slurm, so there is no separate switch.
#
# PyTorch module on Delta: `module load pytorch-conda/2.12` (Python 3.12, torch 2.12.1+cu130).
# Variables (all optional):
#   WORKLOAD_DIR  directory holding train.py   (default: $SLURM_SUBMIT_DIR/workload)
#   RUN_DIR       run directory                (default: $SLURM_SUBMIT_DIR/run)
#   STEPS CKPT_EVERY LOG_EVERY STEP_SLEEP      training length and cadence
#   RESUME_FROM BATCH_SIZE MLJW_FAULT_FILE     passed through to train.py unchanged
#
# Signal handling: --signal=B:USR1@120 sends USR1 to this batch script 120 s before the
# time limit. Bash only runs traps between foreground commands, so training runs in the
# background and we `wait`. The trap forwards USR1 to the training process(es), which
# checkpoint at the next step boundary and exit 0.

if ! type module >/dev/null 2>&1; then
  source /etc/profile.d/modules.sh 2>/dev/null || source /etc/profile 2>/dev/null
fi
module load pytorch-conda/2.12

WORKLOAD_DIR=${WORKLOAD_DIR:-${SLURM_SUBMIT_DIR:-$PWD}/workload}
RUN_DIR=${RUN_DIR:-${SLURM_SUBMIT_DIR:-$PWD}/run}
STEPS=${STEPS:-2000}
CKPT_EVERY=${CKPT_EVERY:-100}
LOG_EVERY=${LOG_EVERY:-10}
STEP_SLEEP=${STEP_SLEEP:-0.1}
NGPUS=${SLURM_GPUS_ON_NODE:-1}
export RESUME_FROM BATCH_SIZE MLJW_FAULT_FILE
[ -z "$RESUME_FROM" ] && unset RESUME_FROM
[ -z "$BATCH_SIZE" ] && unset BATCH_SIZE
[ -z "$MLJW_FAULT_FILE" ] && unset MLJW_FAULT_FILE

ARGS=(--run-dir "$RUN_DIR" --steps "$STEPS" --ckpt-every "$CKPT_EVERY"
      --log-every "$LOG_EVERY" --step-sleep "$STEP_SLEEP")

if [ "$NGPUS" -gt 1 ]; then
  torchrun --standalone --nproc_per_node="$NGPUS" "$WORKLOAD_DIR/train.py" "${ARGS[@]}" &
else
  python -u "$WORKLOAD_DIR/train.py" "${ARGS[@]}" &
fi
TRAIN_PID=$!

# All descendants of $TRAIN_PID that are training workers (never the torchrun agent,
# whose default action on USR1 is to die).
workers() {
  local p c
  for c in $(pgrep -P "$1"); do
    if tr '\0' ' ' < /proc/$c/cmdline 2>/dev/null | grep -q 'train\.py' \
       && ! tr '\0' ' ' < /proc/$c/cmdline 2>/dev/null | grep -q torchrun; then
      echo "$c"
    fi
    workers "$c"
  done
}

forward_usr1() {
  if [ "$NGPUS" -gt 1 ]; then
    for w in $(workers "$TRAIN_PID"); do kill -USR1 "$w" 2>/dev/null; done
  else
    kill -USR1 "$TRAIN_PID" 2>/dev/null
  fi
}
trap forward_usr1 USR1

wait "$TRAIN_PID"
rc=$?
# A trapped signal interrupts the first wait (rc > 128); wait again for the real status.
while [ $rc -gt 128 ] && kill -0 "$TRAIN_PID" 2>/dev/null; do
  wait "$TRAIN_PID"
  rc=$?
done
exit $rc
