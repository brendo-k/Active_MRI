#!/usr/bin/env bash
# Regenerates every result file in this folder. Needs the Stage 0 checkpoints (/export/scratch/bkadota/lrb_r8_sync/runs),
# the Stage 1 runs and CoreHPC scores synced to /export/scratch/bkadota/sdd_sync (runs/, scores/, slurm_log/), and one GPU.
# Stage 1 training + primary scoring ran on CoreHPC (scripts/launch/hpc/multistep_adaptivity__spaced_deterministic_draw/
# train.sbatch); stage1/scores/*.{npz,json} are those outputs except L_pair_s42__draws, rescored locally below.
# Delete a score file (or a figure) to force its recompute; scoring scripts skip files that exist.
set -euo pipefail
cd "$(dirname "$0")/../.."
R=reports/multistep_adaptivity__spaced_deterministic_draw
GPU=${GPU:-1}
bash $R/analysis/stage0_score.sh "$GPU" L_fscr1 F_lrs F_fscr1
bash $R/analysis/stage0_contrasts.sh
CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python $R/analysis/stage0_masks_figure.py
bash $R/analysis/stage1_rescore_pair.sh "$GPU"
bash $R/analysis/stage1_contrasts.sh
CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python $R/analysis/stage1_figures.py
