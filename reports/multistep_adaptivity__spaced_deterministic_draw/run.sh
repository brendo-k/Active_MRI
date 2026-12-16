#!/usr/bin/env bash
# Regenerates every result file in this folder. Needs the Stage 0 checkpoints (/export/scratch/bkadota/lrb_r8_sync/runs),
# the Stage 1 runs and CoreHPC scores synced to /export/scratch/bkadota/sdd_sync (runs/, scores/, slurm_log/), and GPU 1.
# Stage 1 training and primary scoring ran on CoreHPC: scripts/launch/hpc/multistep_adaptivity__spaced_deterministic_draw/
# train.sbatch calls scripts/eval/eval_multistep_adaptivity.py score; stage1/scores/*.{npz,json} are its outputs, except
# L_pair_s42__draws, rescored locally below. The stage scripts call scripts/eval/eval_multistep_adaptivity.py and
# reports/multistep_adaptivity__spaced_deterministic_draw/analysis/selection_contrasts.py.
# Delete a score file (or a figure) to force its recompute; scoring scripts skip files that exist.
set -euo pipefail
cd "$(dirname "$0")/../.."
bash reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage0_score.sh 1 L_fscr1 F_lrs F_fscr1
bash reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage0_contrasts.sh
CUDA_VISIBLE_DEVICES=1 .venv/bin/python reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage0_masks_figure.py
bash reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage1_rescore_pair.sh 1
bash reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage1_contrasts.sh
.venv/bin/python reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage1_strata.py --scores reports/multistep_adaptivity__spaced_deterministic_draw/stage1/scores --seeds 42 43 44 --out reports/multistep_adaptivity__spaced_deterministic_draw/stage1/strata
CUDA_VISIBLE_DEVICES=1 .venv/bin/python reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage1_figures.py
