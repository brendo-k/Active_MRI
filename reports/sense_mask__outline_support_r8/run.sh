#!/usr/bin/env bash
# Regenerates every result and figure of reports/sense_mask__outline_support_r8. Needs:
#   - the three outline runs in /export/scratch/bkadota/sense_mask__outline_support_r8/runs (trained by
#     scripts/launch/local/sense_mask__outline_support_r8/run_queue.sh at run state 6c09905) and the identity-check runs
#     in its identity/ folder (identity_check.sh);
#   - the six reused runs and their val images in /export/scratch/bkadota/sense_mask__loss_region_r8 (runs/, scores/),
#     with their per-slice scores in reports/sense_mask__loss_region_r8/results;
#   - GPU 0 only (GPUs 1-3 are not used), the local v1 raw data, and wandb access for curves.py.
# Scoring writes val images into the outline EXP_DIR/scores (and control_check/ for the rescore check). Every step
# recomputes except curves.py: delete results/curves.csv to fetch the outline runs' curves from wandb again.
# Paths are set per arm in analysis/common.py; do not export EXP_DIR.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=/export/scratch/bkadota/envs/dl/bin:$PATH HDF5_USE_FILE_LOCKING=FALSE
A=reports/sense_mask__outline_support_r8/analysis
python -B $A/identity.py
CUDA_VISIBLE_DEVICES=0 python -B $A/score_outline.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 python -B $A/score_outline.py --device cuda:0 --check-control pre_region_s42
CUDA_VISIBLE_DEVICES=0 python -B $A/screen.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 python -B $A/train_screen.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 python -B $A/cg_screen.py --device cuda:0
python -B $A/image_readouts.py
python -B $A/curves.py
python -B $A/compare.py
python -B $A/figures.py
