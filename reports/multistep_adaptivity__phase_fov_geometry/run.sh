#!/usr/bin/env bash
# Regenerates every result file in this folder (E1, evaluation only). Needs the four Stage 1 seed-42 runs of
# exp/multistep_adaptivity__spaced_deterministic_draw under checkpoints/ (L_white_s42, L_blue_s42, F_white_s42,
# F_blue_s42; local copies in /export/scratch/bkadota/multistep_adaptivity__phase_fov_geometry/runs), the scorer snapshot
# at 3ed462c (git worktree add --detach ../phase_fov_geometry__run-3ed462c 3ed462c), the Stage 1 CoreHPC scores for the
# platform check (spaced_deterministic_draw report, stage1/scores), the raw FLAIR val files in
# /export/scratch/bkadota/fastmri_raw/brain, and one GPU (GPU 0 here).
# Scoring passes skip arms whose score files exist: delete scores/<run>__<map>.* to force a recompute.
set -euo pipefail
cd "$(dirname "$0")/../.."
R=reports/multistep_adaptivity__phase_fov_geometry
SNAPSHOT=../phase_fov_geometry__run-3ed462c
STAGE1=../exp-multistep_adaptivity__spaced_deterministic_draw/reports/multistep_adaptivity__spaced_deterministic_draw/stage1/scores
PYTHONPATH=. .venv/bin/python reports/multistep_adaptivity__phase_fov_geometry/analysis/geometry_table.py --out reports/multistep_adaptivity__phase_fov_geometry/analysis/geometry.csv
# run_e1.sh calls reports/multistep_adaptivity__phase_fov_geometry/analysis/score_geometry.py once per (run, map) arm
bash reports/multistep_adaptivity__phase_fov_geometry/analysis/run_e1.sh 0
.venv/bin/python reports/multistep_adaptivity__phase_fov_geometry/analysis/analyze_geometry.py --scores $R/scores --geometry $R/analysis/geometry.csv --stage1 $STAGE1 --out $R/results
CUDA_VISIBLE_DEVICES=0 .venv/bin/python reports/multistep_adaptivity__phase_fov_geometry/analysis/realness_probe.py --snapshot $SNAPSHOT --run checkpoints/L_white_s42 --scores $R/scores --geometry $R/analysis/geometry.csv --results $R/results/geometry_results.json --out $R/results/realness
CUDA_VISIBLE_DEVICES=0 .venv/bin/python reports/multistep_adaptivity__phase_fov_geometry/analysis/geometry_figures.py --snapshot $SNAPSHOT --runs checkpoints --scores $R/scores --results $R/results/geometry_results.json --geometry $R/analysis/geometry.csv --realness $R/results/realness.json --skip-volume file_brain_AXFLAIR_202_6000521.h5 --out $R/figures
CUDA_VISIBLE_DEVICES=0 .venv/bin/python reports/multistep_adaptivity__phase_fov_geometry/analysis/warp_edge_share.py --snapshot $SNAPSHOT --runs checkpoints --scores $R/scores --geometry $R/analysis/geometry.csv --out $R/results/warp_edge_share.json
.venv/bin/python reports/multistep_adaptivity__phase_fov_geometry/analysis/kspace_side_census.py --out $R/results/kspace_side_census
CUDA_VISIBLE_DEVICES=0 .venv/bin/python reports/multistep_adaptivity__phase_fov_geometry/analysis/conj_flip_probe.py --snapshot $SNAPSHOT --geometry $R/analysis/geometry.csv --run checkpoints/F_white_s42 --name F_white_s42__conjflip --transform conjflip --out $R/scores --draw-seeds 1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python reports/multistep_adaptivity__phase_fov_geometry/analysis/conj_flip_probe.py --snapshot $SNAPSHOT --geometry $R/analysis/geometry.csv --run checkpoints/F_white_s42 --name F_white_s42__crop198 --transform crop198 --out $R/scores --draw-seeds 1
.venv/bin/python reports/multistep_adaptivity__phase_fov_geometry/analysis/side_probe_summary.py --scores $R/scores --geometry $R/analysis/geometry.csv --out $R/results/side_probes
