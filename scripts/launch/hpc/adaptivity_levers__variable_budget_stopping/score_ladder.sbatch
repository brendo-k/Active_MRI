#!/bin/bash
# The budget ladder of one run (scripts/eval/score_budget_ladder.py) on CoreHPC, from the scoring checkout $EXP_DIR/code_score,
# so that $EXP_DIR/code stays at the commit the training jobs started from. READOUTS=none scores quality only. Submit from
# $EXP_DIR (~/scratch/adaptivity_levers__variable_budget_stopping), after the arm's training job:
#
#   sbatch --job-name=vbs_ladder_L_range_s42_val --dependency=afterok:<training job> --gres=gpu:nvidia_rtx_pro_6000:1 \
#       --export=ALL,ARM=L_range_s42,SPLIT=val,GPU_NAME='RTX PRO 6000' \
#       code_score/scripts/launch/hpc/adaptivity_levers__variable_budget_stopping/score_ladder.sbatch
#
#SBATCH --job-name=vbs_ladder
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=08:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
TOPIC=adaptivity_levers__variable_budget_stopping
SCORING_CODE="${EXP_DIR:-$HOME/scratch/$TOPIC}/code_score"
source "$SCORING_CODE/scripts/launch/hpc/$TOPIC/common.sh"
: "${ARM:?submit with --export=ALL,ARM=<arm>,SPLIT=<val|test>,GPU_NAME=<card>}" "${SPLIT:?}"
CODE_DIR="$SCORING_CODE"
start_job
READOUT_ARGS=()
if [[ "${READOUTS:-all}" == none ]]; then
    READOUT_ARGS=(--no-holdout)
fi
python scripts/eval/score_budget_ladder.py --run "$RUNS_DIR/$ARM" --name "$ARM" --split "$SPLIT" \
    --out "$EXP_DIR/ladders" --chunk 16 "${READOUT_ARGS[@]}"
