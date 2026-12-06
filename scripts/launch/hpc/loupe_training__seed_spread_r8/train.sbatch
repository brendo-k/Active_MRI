#!/bin/bash
# One loupe_training__seed_spread_r8 run on CoreHPC (reports/loupe_training__seed_spread_r8/proposal.md). Arm names are
# in common.sh. An F arm starts only if the joint run whose mask it freezes reached its last epoch. Submit from $EXP_DIR
# (~/scratch/loupe_training__seed_spread_r8):
#
#   sbatch --gres=gpu:nvidia_rtx_pro_6000:1 --export=ALL,ARM=J_s42,GPU_NAME='RTX PRO 6000' \
#       code/scripts/launch/hpc/loupe_training__seed_spread_r8/train.sbatch
#
# A crashed run is rerun in full by submitting it again; its unfinished folder is moved aside to <run>.attempt-<time>.
#
#SBATCH --job-name=seed_spread
#SBATCH --partition=gpu
#SBATCH --account=hpc_core
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96GB
#SBATCH --time=06:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
TOPIC=loupe_training__seed_spread_r8
source "${EXP_DIR:-$HOME/scratch/$TOPIC}/code/scripts/launch/hpc/$TOPIC/common.sh"
: "${ARM:?submit with --export=ALL,ARM=<arm>,GPU_NAME=<card>}"
start_job
arm_args "$ARM"
if [[ -n "$FROZEN_SOURCE" ]]; then
    require_finished "$FROZEN_SOURCE"
fi

RUN_DIR="$RUNS_DIR/$ARM"
if [[ -e "$RUN_DIR/last_model.pt" ]] && require_finished "$RUN_DIR/last_model.pt"; then
    echo "$RUN_DIR already holds a finished run" >&2
    exit 1
fi
if [[ -e "$RUN_DIR" ]]; then
    mv "$RUN_DIR" "$RUN_DIR.attempt-$(date +%Y%m%d-%H%M%S)"
fi
echo "arm=$ARM run=$RUN_DIR job=${SLURM_JOB_ID:-local}"
python train.py "${RECIPE[@]}" "${ARM_ARGS[@]}" "output.out_dir=$RUN_DIR"
require_finished "$RUN_DIR/last_model.pt"
