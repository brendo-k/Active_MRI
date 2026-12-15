#!/bin/bash
# Rescore the Stage 1 references (F_white_s42, L_white_s42..44 of multistep_adaptivity__spaced_deterministic_draw) with
# this branch's scorer, on the val and test splits, so every contrast pairs scores from one scorer and one card type.
# Submit from $EXP_DIR:
#
#   sbatch --gres=gpu:nvidia_rtx_pro_6000:1 --export=ALL,GPU_NAME='RTX PRO 6000' \
#       code/scripts/launch/hpc/multistep_adaptivity__extent_routed_loupe/score_reference.sbatch
#
#SBATCH --job-name=erl_ref
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96GB
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
TOPIC=multistep_adaptivity__extent_routed_loupe
source "${EXP_DIR:-$HOME/scratch/$TOPIC}/code/scripts/launch/hpc/$TOPIC/common.sh"
start_job
for reference in "${REFERENCES[@]}"; do
    echo "reference=$reference run=$REFERENCE_RUNS/$reference"
    score_splits "$REFERENCE_RUNS/$reference" "$reference" 0
done
