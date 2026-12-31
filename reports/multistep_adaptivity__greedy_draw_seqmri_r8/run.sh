#!/usr/bin/env bash
# Regenerates every table and figure of reports/multistep_adaptivity__greedy_draw_seqmri_r8 from the trained networks. Needs:
#   - the five new runs in /export/scratch/bkadota/multistep_adaptivity__greedy_draw_seqmri_r8 (runs, scores);
#   - the five blue-noise controls, and the scores of the repeated fixed and learned maps, in
#     /export/scratch/bkadota/multistep_adaptivity__fixed_learned_map_r8;
#   - the four starting networks and their stored scores in /export/scratch/bkadota/sdd_sync (localise_settings.py links them beside the runs);
#   - HI_F_blue.npz and HI_L_blue.npz in /export/scratch/bkadota/seqmri_weight_map_20261228/results, for the check against the pilot;
#   - one GPU with about 12 GB free (GPU=<index>, default 0) and the local v1 raw data.
# Scores in results/scores are kept: delete results/scores/<name>.json to score that network again. Everything else is recomputed.
#
# The runs themselves were trained and scored at run state ec821f9, from a clean checkout of it, on the lab server's GPUs 0 and 1:
#   bash scripts/launch/local/multistep_adaptivity__greedy_draw_seqmri_r8/run_queue.sh 0 F_greedy_r1 L_greedy_s42
#   bash scripts/launch/local/multistep_adaptivity__greedy_draw_seqmri_r8/run_queue.sh 0 L_greedy_s44
#   bash scripts/launch/local/multistep_adaptivity__greedy_draw_seqmri_r8/run_queue.sh 1 F_greedy_r2 L_greedy_s43
set -euo pipefail
cd "$(dirname "$0")/../.."
export GPU=${GPU:-0} HDF5_USE_FILE_LOCKING=FALSE NUMBA_NUM_THREADS=16
bash reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/collect_scores.sh
export CUDA_VISIBLE_DEVICES=$GPU
.venv/bin/python -B reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/checks.py
.venv/bin/python -B reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/compare.py
.venv/bin/python -B reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/repeat_noise.py
.venv/bin/python -B reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/posthoc.py
.venv/bin/python -B reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/masks.py
.venv/bin/python -B reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/curves.py
.venv/bin/python -B reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/examples.py
.venv/bin/python -B reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/figures.py
