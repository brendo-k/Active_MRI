#!/usr/bin/env bash
# Regenerates every result file in this folder from the six trained runs in
# /export/scratch/bkadota/sense_mask__support_maps_loupe_r8/runs (EXP_DIR; trained by
# scripts/launch/local/sense_mask__support_maps_loupe_r8/run_queue.sh). Needs GPUs 0 and 1 and the local v1 raw data.
# Scoring writes images and masks to EXP_DIR/scores. Every step recomputes; delete results/curves.csv to fetch the
# training curves from wandb again.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=/export/scratch/bkadota/envs/dl/bin:$PATH
CUDA_VISIBLE_DEVICES=0 python reports/sense_mask__support_maps_loupe_r8/analysis/score.py --device cuda:0 --arms null_s42 pre_s42 null_s43 &
CUDA_VISIBLE_DEVICES=1 python reports/sense_mask__support_maps_loupe_r8/analysis/score.py --device cuda:0 --arms pre_s43 null_s44 pre_s44
wait
python reports/sense_mask__support_maps_loupe_r8/analysis/masks.py
python reports/sense_mask__support_maps_loupe_r8/analysis/compare.py
CUDA_VISIBLE_DEVICES=0 python reports/sense_mask__support_maps_loupe_r8/analysis/kappa.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 python reports/sense_mask__support_maps_loupe_r8/analysis/kappa.py --device cuda:0 --slices file_brain_AXFLAIR_201_6003015.h5:1 file_brain_AXFLAIR_201_6003015.h5:14 --out kappa_flair.json
python reports/sense_mask__support_maps_loupe_r8/analysis/figures.py
# Diagnostics of why pre_network costs dB (evaluation only)
python reports/sense_mask__support_maps_loupe_r8/analysis/edge_profile.py
CUDA_VISIBLE_DEVICES=0 python reports/sense_mask__support_maps_loupe_r8/analysis/ceiling.py --device cuda:0 --arms null_s42 pre_s42 null_s43 &
CUDA_VISIBLE_DEVICES=1 python reports/sense_mask__support_maps_loupe_r8/analysis/ceiling.py --device cuda:0 --arms pre_s43 null_s44 pre_s44
wait
CUDA_VISIBLE_DEVICES=0 python reports/sense_mask__support_maps_loupe_r8/analysis/leakage.py --device cuda:0 --arms null_s42 pre_s42 null_s43 &
CUDA_VISIBLE_DEVICES=1 python reports/sense_mask__support_maps_loupe_r8/analysis/leakage.py --device cuda:0 --arms pre_s43 null_s44 pre_s44
wait
CUDA_VISIBLE_DEVICES=0 python reports/sense_mask__support_maps_loupe_r8/analysis/swap.py --device cuda:0 --seeds 42 43 &
CUDA_VISIBLE_DEVICES=1 python reports/sense_mask__support_maps_loupe_r8/analysis/swap.py --device cuda:0 --seeds 44
wait
python reports/sense_mask__support_maps_loupe_r8/analysis/why.py
python reports/sense_mask__support_maps_loupe_r8/analysis/diagnostic_figures.py
