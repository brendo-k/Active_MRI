#!/usr/bin/env bash
# Regenerates every result and figure of reports/sense_mask__cascade_supervision_r8. Needs:
#   - the six new runs in /export/scratch/bkadota/sense_mask__cascade_supervision_r8/runs (trained by
#     scripts/launch/local/sense_mask__cascade_supervision_r8/run_queue.sh at run state cf5edd1) and the identity-check
#     runs in its identity/ folder (identity_check.sh);
#   - the reused controls: null_region_s42-44 in /export/scratch/bkadota/sense_mask__loss_region_r8 (runs/, scores/) with
#     their per-slice scores in reports/sense_mask__loss_region_r8/results, and outline_region_s42-44 in
#     /export/scratch/bkadota/sense_mask__outline_support_r8 (runs/; scores/ with the val images, reference_images.npz
#     and supports.npz) with their scores in reports/sense_mask__outline_support_r8/results;
#   - for map_symmetry.py, the maps and saved val figures of loupe_training__seed_spread_r8 (J_s42-44, J_s42-44_p20) and
#     sdd_sync (L_blue_s42-44) under /export/scratch/bkadota;
#   - one GPU of 0-1 (the probe was run split over GPUs 0 and 1 by arm; one GPU gives the same files), the local v1 raw
#     data, and wandb access for curves.py.
# Scoring writes val images into EXP_DIR/scores (control_check/ for the control rescore). Every step recomputes except
# curves.py: delete results/curves.csv to fetch the new runs' curves from wandb again.
# Paths are set per arm in analysis/common.py; do not export EXP_DIR.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=/export/scratch/bkadota/envs/dl/bin:$PATH HDF5_USE_FILE_LOCKING=FALSE
python -B reports/sense_mask__cascade_supervision_r8/analysis/identity.py
python -B reports/sense_mask__cascade_supervision_r8/analysis/score_cascade.py --device cuda:0
python -B reports/sense_mask__cascade_supervision_r8/analysis/score_cascade.py --device cuda:0 --check-control null_region_s42
python -B reports/sense_mask__cascade_supervision_r8/analysis/score_cascade.py --device cuda:0 --check-control outline_region_s42
python -B reports/sense_mask__cascade_supervision_r8/analysis/cascade_probe.py --device cuda:0
python -B reports/sense_mask__cascade_supervision_r8/analysis/cascade_images.py --device cuda:0
python -B reports/sense_mask__cascade_supervision_r8/analysis/curves.py
python -B reports/sense_mask__cascade_supervision_r8/analysis/compare.py
python -B reports/sense_mask__cascade_supervision_r8/analysis/figures.py
python -B reports/sense_mask__cascade_supervision_r8/analysis/map_symmetry.py
