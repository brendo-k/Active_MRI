#!/usr/bin/env bash
# Regenerates every result file of reports/multistep_adaptivity__extent_routed_loupe from its score files and checkpoints.
#
# Inputs made on CoreHPC (jobs.txt; scripts/launch/hpc/multistep_adaptivity__extent_routed_loupe/):
#   scores/*.json, *.npz, scores/figures/   the scorer's output of train.sbatch (six runs) and score_reference.sbatch
#   results/route_census_tierF.{csv,json}   census.sbatch (419 tier F train + val + test files)
# checkpoints/ at the repository root links to the synced run directories: the E2 runs in
# /export/scratch/bkadota/erl_sync/runs and the Stage 1 references (F_white_s42, L_white_s42..44) in
# /export/scratch/bkadota/sdd_sync/runs. Needs one GPU (GPU 0 here).
#
# Every step overwrites its outputs; delete results/contrasts.*, results/side_share_*, results/recon_route1.json and
# figures/ to force a clean recompute.
set -euo pipefail
cd "$(dirname "$0")/../.."
R=reports/multistep_adaptivity__extent_routed_loupe
PY=.venv/bin/python
ROOT='hpc=/export/scratch/bkadota/fastmri_raw/{anatomy}'
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Route census over the 160 FLAIR files on this machine (tier S train + val + test)
$PY $R/analysis/route_census.py --tier S --out $R/results/route_census_local

# Criteria 1, 2 and 4, the stratum tables and the references, from the scores
$PY $R/analysis/contrasts.py --scores $R/scores --census $R/results/route_census_tierF.csv --out $R/results/contrasts

# Criterion 3: right share of each run's final masks by extent route, val split
$PY $R/analysis/side_share.py --split val --data-root "$ROOT" \
    --run L_route_s42=checkpoints/L_route_s42 --run L_route_s43=checkpoints/L_route_s43 \
    --run L_route_s44=checkpoints/L_route_s44 --run L_shared_s42=checkpoints/L_shared_s42 \
    --run L_shared_s43=checkpoints/L_shared_s43 --run L_shared_s44=checkpoints/L_shared_s44 \
    --run L_white_s42=checkpoints/L_white_s42 --run L_white_s43=checkpoints/L_white_s43 \
    --run L_white_s44=checkpoints/L_white_s44 --run F_white_s42=checkpoints/F_white_s42 \
    --out $R/results/side_share_val

# Figures: training curves, learned maps, one route-1 val slice's reconstructions, the scorer's step panels
$PY $R/analysis/e2_figures.py --runs /export/scratch/bkadota/erl_sync/runs --references /export/scratch/bkadota/sdd_sync/runs \
    --data-root "$ROOT"
