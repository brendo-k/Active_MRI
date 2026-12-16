#!/bin/bash
# One multistep_adaptivity__spaced_deterministic_draw run on CoreHPC, then its scores on the same card. Arm names are in
# common.sh. Submit from $EXP_DIR (~/scratch/multistep_adaptivity__spaced_deterministic_draw):
#
#   sbatch --gres=gpu:nvidia_rtx_pro_6000:1 --export=ALL,ARM=L_blue_s42,GPU_NAME='RTX PRO 6000' \
#       code/scripts/launch/hpc/multistep_adaptivity__spaced_deterministic_draw/train.sbatch
#
#SBATCH --job-name=sdd
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96GB
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
TOPIC=multistep_adaptivity__spaced_deterministic_draw
source "${EXP_DIR:-$HOME/scratch/$TOPIC}/code/scripts/launch/hpc/$TOPIC/common.sh"
: "${ARM:?submit with --export=ALL,ARM=<arm>,GPU_NAME=<card>}"
start_job
selection_arm_args "$ARM"

RUN_DIR="$RUNS_DIR/$ARM"
if [[ -e "$RUN_DIR/last_model.pt" ]]; then
    echo "$RUN_DIR already holds a run; move it aside to rerun (crashed runs are rerun in full)" >&2
    exit 1
fi
echo "arm=$ARM run=$RUN_DIR"
python train.py "${ARM_ARGS[@]}" "${RECIPE[@]}" "output.out_dir=$RUN_DIR"
python scripts/eval/eval_multistep_adaptivity.py score --run "$RUN_DIR" --name "$ARM" --out "$SCORES_DIR" --gradients \
    --draw-seeds "$(primary_draw_seed "$ARM")"
python scripts/eval/eval_multistep_adaptivity.py score --run "$RUN_DIR" --name "${ARM}__draws" --out "$SCORES_DIR" \
    --draw-seeds "${RANDOM_DRAW_SEEDS[@]}" --no-swap --no-sensitivity --figures 0
