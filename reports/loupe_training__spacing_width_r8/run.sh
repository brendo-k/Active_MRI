#!/usr/bin/env bash
# Regenerates every table and figure of reports/loupe_training__spacing_width_r8 from the per-slice scores in results/. Needs:
#   - the six new runs and their two kernel files in /export/scratch/bkadota/loupe_training__spacing_width_r8 (copy in
#     ~/data/seqmri_checkpoints/loupe_training__spacing_width_r8);
#   - examples.npz of sense_mask__support_spacing_joint_r8 and the null_region_s42 run of sense_mask__loss_region_r8 in
#     /export/scratch/bkadota, and the results of sense_mask__support_spacing_joint_r8 and sense_mask__greedy_blue_noise_joint_r8
#     in this repo;
#   - commit 26b6117 (branch exp/sense_mask__sharp_greedy_draw_r8) in this repo, for posthoc.py and inference_only.py;
#   - the three null_region runs, and the runs and kernel file in /export/scratch/bkadota/sense_mask__sharp_greedy_draw_r8, for
#     score_draws.py and draw_response.py;
#   - one GPU with about 10 GB free (GPU=<index>, default 0), the local v1 raw data, and wandb access for curves.py.
# Every step recomputes except curves.py: delete results/curves.csv to fetch the curves from wandb again.
#
# The scores themselves come from CoreHPC, at run state b4dcd54, submitted from scripts/launch/hpc/loupe_training__spacing_width_r8:
#   check.sbatch  runs reports/loupe_training__spacing_width_r8/analysis/preflight.py, which wrote results/preflight.json
#   train.sbatch  trains one network, then scores it with reports/loupe_training__spacing_width_r8/analysis/score.py
#                 (results/width_*_scores.csv.gz); the job of width_1.5px_s42 also scored greedy_blue_s42
#                 (results/greedy_blue_s42_scores_corehpc.csv.gz)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=/export/scratch/bkadota/envs/dl/bin:$PATH HDF5_USE_FILE_LOCKING=FALSE CUDA_VISIBLE_DEVICES=${GPU:-0}
python -B reports/loupe_training__spacing_width_r8/analysis/compare.py
python -B reports/loupe_training__spacing_width_r8/analysis/density_follow.py --device cuda:0
python -B reports/loupe_training__spacing_width_r8/analysis/posthoc.py
python -B reports/loupe_training__spacing_width_r8/analysis/score_draws.py --arm null_region --device cuda:0
python -B reports/loupe_training__spacing_width_r8/analysis/score_draws.py --arm greedy_sharp --device cuda:0
python -B reports/loupe_training__spacing_width_r8/analysis/inference_only.py
python -B reports/loupe_training__spacing_width_r8/analysis/draw_response.py
python -B reports/loupe_training__spacing_width_r8/analysis/curves.py
python -B reports/loupe_training__spacing_width_r8/analysis/examples.py --device cuda:0
python -B reports/loupe_training__spacing_width_r8/analysis/figures.py
