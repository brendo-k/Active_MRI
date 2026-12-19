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
python -B reports/sense_mask__outline_support_r8/analysis/identity.py
CUDA_VISIBLE_DEVICES=0 python -B reports/sense_mask__outline_support_r8/analysis/score_outline.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 python -B reports/sense_mask__outline_support_r8/analysis/score_outline.py --device cuda:0 --check-control pre_region_s42
CUDA_VISIBLE_DEVICES=0 python -B reports/sense_mask__outline_support_r8/analysis/screen.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 python -B reports/sense_mask__outline_support_r8/analysis/train_screen.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 python -B reports/sense_mask__outline_support_r8/analysis/cg_screen.py --device cuda:0
python -B reports/sense_mask__outline_support_r8/analysis/image_readouts.py
python -B reports/sense_mask__outline_support_r8/analysis/curves.py
python -B reports/sense_mask__outline_support_r8/analysis/compare.py
python -B reports/sense_mask__outline_support_r8/analysis/figures.py
