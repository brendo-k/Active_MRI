#!/usr/bin/env bash
# Regenerates every result and figure of reports/sense_mask__sharp_greedy_draw_r8. Needs:
#   - the three greedy_sharp runs, the sharp kernel (scripts/data/build_blue_noise_kernel.py --sigma 0.87) and the preflight runs in
#     /export/scratch/bkadota/sense_mask__sharp_greedy_draw_r8 (run_queue.sh and preflight.sh in
#     scripts/launch/local/sense_mask__sharp_greedy_draw_r8, at run state 2ca507c);
#   - the runs, kernels and examples.npz of sense_mask__support_spacing_joint_r8 and sense_mask__greedy_blue_noise_joint_r8 in
#     /export/scratch/bkadota, and both reports' results in this repo;
#   - one free GPU (set GPU=<index>, default 0), the local v1 raw data, and wandb access for curves.py.
# Every step recomputes except curves.py: delete results/curves.csv to fetch the curves from wandb again.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=/export/scratch/bkadota/envs/dl/bin:$PATH HDF5_USE_FILE_LOCKING=FALSE CUDA_VISIBLE_DEVICES=${GPU:-0}
python -B reports/sense_mask__sharp_greedy_draw_r8/analysis/preflight.py
python -B reports/sense_mask__sharp_greedy_draw_r8/analysis/score.py --device cuda:0
python -B reports/sense_mask__sharp_greedy_draw_r8/analysis/compare.py
python -B reports/sense_mask__sharp_greedy_draw_r8/analysis/masks.py --device cuda:0
python -B reports/sense_mask__sharp_greedy_draw_r8/analysis/curves.py
python -B reports/sense_mask__sharp_greedy_draw_r8/analysis/examples.py --device cuda:0
python -B reports/sense_mask__sharp_greedy_draw_r8/analysis/figures.py
