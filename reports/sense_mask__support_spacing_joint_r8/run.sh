#!/usr/bin/env bash
# Regenerates every result and figure of reports/sense_mask__support_spacing_joint_r8. Needs:
#   - the nine new runs and the spacing kernels in /export/scratch/bkadota/sense_mask__support_spacing_joint_r8 (kernels:
#     scripts/data/build_spacing_kernels.py; runs: run_queue.sh; identity/: identity_check.sh, both in
#     scripts/launch/local/sense_mask__support_spacing_joint_r8, at run state fde90f2);
#   - the reused null_region runs in /export/scratch/bkadota/sense_mask__loss_region_r8/runs, and their published scores and
#     curves in reports/sense_mask__loss_region_r8/results and reports/sense_mask__outline_support_r8/results;
#   - one free GPU (set GPU=<index>, default 0), the local v1 raw data, and wandb access for curves.py.
# Every step recomputes except curves.py: delete results/curves.csv to fetch the curves from wandb again.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=/export/scratch/bkadota/envs/dl/bin:$PATH HDF5_USE_FILE_LOCKING=FALSE CUDA_VISIBLE_DEVICES=${GPU:-0}
python -B reports/sense_mask__support_spacing_joint_r8/analysis/identity.py
python -B reports/sense_mask__support_spacing_joint_r8/analysis/score.py --device cuda:0
python -B reports/sense_mask__support_spacing_joint_r8/analysis/baseline_check.py
python -B reports/sense_mask__support_spacing_joint_r8/analysis/compare.py
python -B reports/sense_mask__support_spacing_joint_r8/analysis/posthoc.py
python -B reports/sense_mask__support_spacing_joint_r8/analysis/mask_stats.py --device cuda:0
python -B reports/sense_mask__support_spacing_joint_r8/analysis/curves.py
python -B reports/sense_mask__support_spacing_joint_r8/analysis/examples.py --device cuda:0
python -B reports/sense_mask__support_spacing_joint_r8/analysis/figures.py
