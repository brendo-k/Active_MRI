#!/usr/bin/env bash
# Regenerates every result file in this folder. Needs:
#   - the rotation15 runs, their CoreHPC scores and slurm logs synced to /export/scratch/bkadota/seqmri_rotation15_sync
#     (runs/, runs_local/, scores/, slurm_log/);
#   - the upright controls in /export/scratch/bkadota/lrb_r8_sync/runs (F_4_s42_lrs_tF, Fb_4_s42_lrs_tF) and
#     /export/scratch/bkadota/multistep_adaptivity_sync/runs (L_1_s42_fscr1_tF; runs_local holds its config repointed
#     to local data);
#   - GPU 1.
# Training and the primary scoring of the 9 rotation15 runs ran on CoreHPC:
# scripts/launch/hpc/multistep_adaptivity__seqmri_rotation15/ trains, then calls scripts/eval/eval_multistep_adaptivity.py
# score; its outputs were copied into scores/. The commands below rescore the upright controls on the tilted dev half,
# score the teaser angles, and run the probe, the spacing diagnostics, the summary and the figures.
# Delete a score or result file to force its recompute (the score commands overwrite).
set -euo pipefail
cd "$(dirname "$0")/../.."
S=/export/scratch/bkadota/seqmri_rotation15_sync
R=reports/multistep_adaptivity__seqmri_rotation15
export CUDA_VISIBLE_DEVICES=1
.venv/bin/python scripts/eval/eval_multistep_adaptivity.py score --run /export/scratch/bkadota/lrb_r8_sync/runs/F_4_s42_lrs_tF --name F_4_s42_lrs_tF --out reports/multistep_adaptivity__seqmri_rotation15/controls_rot15 --rotation-max-deg 15
.venv/bin/python scripts/eval/eval_multistep_adaptivity.py score --run /export/scratch/bkadota/lrb_r8_sync/runs/Fb_4_s42_lrs_tF --name Fb_4_s42_lrs_tF --out reports/multistep_adaptivity__seqmri_rotation15/controls_rot15 --rotation-max-deg 15
.venv/bin/python scripts/eval/eval_multistep_adaptivity.py score --run /export/scratch/bkadota/seqmri_rotation15_sync/runs_local/L_1_s42_fscr1_tF --name L_1_s42_fscr1_tF --out reports/multistep_adaptivity__seqmri_rotation15/controls_rot15 --rotation-max-deg 15
for angle in -15 15; do for run in F_4_s42_rot15_tF Fb_4_s42_rot15_tF; do
  .venv/bin/python scripts/eval/eval_multistep_adaptivity.py score --run $S/runs_local/$run --name ${run}_at$angle --out reports/multistep_adaptivity__seqmri_rotation15/teaser --rotation-angle $angle --no-swap --no-sensitivity
done; done
.venv/bin/python reports/multistep_adaptivity__seqmri_rotation15/analysis/rotation_probe.py score --runs-dir /export/scratch/bkadota/seqmri_rotation15_sync/runs --lr-bias-runs-dir /export/scratch/bkadota/lrb_r8_sync/runs --fscr1-runs-dir /export/scratch/bkadota/multistep_adaptivity_sync/runs --data-root 'hpc=/export/scratch/bkadota/fastmri_raw/{anatomy}' --train-tier S
.venv/bin/python reports/multistep_adaptivity__seqmri_rotation15/analysis/rotation_probe.py summarise
.venv/bin/python reports/multistep_adaptivity__seqmri_rotation15/analysis/rotation_probe.py figure
for command in masks gradient fit figure; do
  .venv/bin/python reports/multistep_adaptivity__seqmri_rotation15/analysis/spacing_diagnostics.py $command
done
.venv/bin/python reports/multistep_adaptivity__seqmri_rotation15/analysis/rot15_summary.py --scores reports/multistep_adaptivity__seqmri_rotation15/scores --scores reports/multistep_adaptivity__seqmri_rotation15/controls_rot15 --out reports/multistep_adaptivity__seqmri_rotation15/results
.venv/bin/python reports/multistep_adaptivity__seqmri_rotation15/analysis/rot15_figures.py --sync /export/scratch/bkadota/seqmri_rotation15_sync --out reports/multistep_adaptivity__seqmri_rotation15
