#!/usr/bin/env bash
# Regenerates results/ and figures/ from the ladders in this folder. Needs the run folders L_range_s42/43/44, L_R4_s42 and
# L_blue_s42/43/44 under checkpoints/ (links are fine), the fastMRI raw data on local scratch, and GPU 0 for the last step.
# Training and the L_range / L_R4 ladders ran on CoreHPC (scripts/launch/hpc/adaptivity_levers__variable_budget_stopping/:
# train.sbatch, score_ladder.sbatch); the L_blue ladders ran locally with scripts/eval/score_budget_ladder.py --no-holdout.
# Every step overwrites its outputs. The first one refits frozen_policies.json from the val ladders, to the same values.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPORT=reports/adaptivity_levers__variable_budget_stopping
RAW=/export/scratch/bkadota/fastmri_raw
.venv/bin/python scripts/eval/analyze_budget_stopping.py val --scores $REPORT/ladders --out $REPORT/results \
    --arms L_range_s42 L_range_s43 L_range_s44 --controls L_blue_s42 L_blue_s43 L_blue_s44
.venv/bin/python scripts/eval/analyze_budget_stopping.py test --scores $REPORT/ladders --out $REPORT/results \
    --arms L_range_s42 L_range_s43 L_range_s44
.venv/bin/python scripts/plots/variable_budget_stopping_figures.py --ladders $REPORT/ladders --runs checkpoints \
    --control-runs checkpoints --results $REPORT/results --figures $REPORT/figures
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/plots/variable_budget_stopping_recons.py --ladders $REPORT/ladders \
    --runs checkpoints --control-runs checkpoints --figures $REPORT/figures --data-root "hpc=$RAW/{anatomy}" \
    --data-root local_batch2=/export/scratch/bkadota/fastmri_knee/batch2
