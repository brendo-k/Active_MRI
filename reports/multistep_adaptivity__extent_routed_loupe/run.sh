#!/usr/bin/env bash
# Regenerates every result file of reports/multistep_adaptivity__extent_routed_loupe from its score files and checkpoints.
#
# Inputs made on CoreHPC (jobs.txt; scripts/launch/hpc/multistep_adaptivity__extent_routed_loupe/), with the scorer
# scripts/eval/eval_multistep_adaptivity.py:
#   scores/*.json, *.npz, scores/figures/   train.sbatch (six runs) and score_reference.sbatch (Stage 1 references)
#   results/route_census_tierF.{csv,json}   census.sbatch (419 tier F train + val + test files)
#   results/platform_check/                 pre-launch scorer runs, not regenerated here (see report.md, Caveats)
# checkpoints/ at the repository root links to the synced run directories: the E2 runs in
# /export/scratch/bkadota/erl_sync/runs and the Stage 1 references (F_white_s42, L_white_s42..44) in
# /export/scratch/bkadota/sdd_sync/runs. Needs one GPU (GPU 0 here).
#
# Every step overwrites its outputs; delete results/contrasts.*, results/side_share_*, results/recon_route1.json and
# figures/ to force a clean recompute.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$PWD/.venv/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Route census over the 160 FLAIR files on this machine (tier S train + val + test)
python reports/multistep_adaptivity__extent_routed_loupe/analysis/route_census.py --tier S --out reports/multistep_adaptivity__extent_routed_loupe/results/route_census_local

# Criteria 1, 2 and 4, the stratum tables and the references, from the scores
python reports/multistep_adaptivity__extent_routed_loupe/analysis/contrasts.py --scores reports/multistep_adaptivity__extent_routed_loupe/scores --census reports/multistep_adaptivity__extent_routed_loupe/results/route_census_tierF.csv --out reports/multistep_adaptivity__extent_routed_loupe/results/contrasts

# Criterion 3: right share of each run's final masks by extent route, val split
python reports/multistep_adaptivity__extent_routed_loupe/analysis/side_share.py --split val --data-root 'hpc=/export/scratch/bkadota/fastmri_raw/{anatomy}' --run L_route_s42=checkpoints/L_route_s42 --run L_route_s43=checkpoints/L_route_s43 --run L_route_s44=checkpoints/L_route_s44 --run L_shared_s42=checkpoints/L_shared_s42 --run L_shared_s43=checkpoints/L_shared_s43 --run L_shared_s44=checkpoints/L_shared_s44 --run L_white_s42=checkpoints/L_white_s42 --run L_white_s43=checkpoints/L_white_s43 --run L_white_s44=checkpoints/L_white_s44 --run F_white_s42=checkpoints/F_white_s42 --out reports/multistep_adaptivity__extent_routed_loupe/results/side_share_val

# Figures: training curves, learned maps, one route-1 val slice's reconstructions, the scorer's step panels
python reports/multistep_adaptivity__extent_routed_loupe/analysis/e2_figures.py --runs /export/scratch/bkadota/erl_sync/runs --references /export/scratch/bkadota/sdd_sync/runs --data-root 'hpc=/export/scratch/bkadota/fastmri_raw/{anatomy}'
