#!/usr/bin/env bash
# Regenerates every result file in this folder. Needs:
#   - the six metric-region runs in /export/scratch/bkadota/sense_mask__loss_region_r8/runs (EXP_DIR; trained by
#     scripts/launch/local/sense_mask__loss_region_r8/run_queue.sh at run state 0270e32);
#   - the six whole-loss runs and scores of the parked sense_mask__support_maps_loupe_r8
#     (/export/scratch/bkadota/sense_mask__support_maps_loupe_r8, scored by that report's run.sh);
#   - the identity-check runs in EXP_DIR/identity (scripts/launch/local/sense_mask__loss_region_r8/identity_check.sh);
#   - GPUs 0 and 1 and the local v1 raw data, and wandb access for curves.py.
# Scoring writes images into EXP_DIR/scores. Every step recomputes except curves.py: delete results/curves.csv to
# fetch the training curves and gradient statistics from wandb again.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=/export/scratch/bkadota/envs/dl/bin:$PATH
ANALYSIS=reports/sense_mask__loss_region_r8/analysis
python $ANALYSIS/identity.py
CUDA_VISIBLE_DEVICES=0 python $ANALYSIS/score_region.py --device cuda:0 --arms null_region_s42 pre_region_s43 null_region_s44 &
CUDA_VISIBLE_DEVICES=1 python $ANALYSIS/score_region.py --device cuda:0 --arms pre_region_s42 null_region_s43 pre_region_s44
wait
python $ANALYSIS/curves.py
python $ANALYSIS/compare.py
python $ANALYSIS/figures.py
