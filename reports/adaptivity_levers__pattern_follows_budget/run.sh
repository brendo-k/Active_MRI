#!/usr/bin/env bash
# Regenerates every result and figure of reports/adaptivity_levers__pattern_follows_budget (the early stop, seed 42). Needs:
#   - the T2 plan's control files at 4738379 (branch exp/adaptivity_levers__skyra_t2_first_look_budget), extracted by the first step;
#   - T2_follow_s42's ladder and run folder in $DATA (trained and scored on CoreHPC with scripts/launch/hpc/<topic>/train.sbatch and
#     score_ladder.sbatch at a6ae721), and T2_range_s42's run folder in ~/data/seqmri_checkpoints;
#   - one free GPU for about 5 minutes (GPU=<index>, default 0) and the lab server's fastMRI brain scans, for swap_masks.py.
# Every step recomputes and overwrites its files.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=/export/scratch/bkadota/envs/dl/bin:$PATH HDF5_USE_FILE_LOCKING=FALSE
TOPIC=adaptivity_levers__pattern_follows_budget
PLAN=reports/adaptivity_levers__skyra_t2_first_look_budget
DATA=/export/scratch/bkadota/$TOPIC
mkdir -p "$DATA/t2_plan_4738379"
git archive 4738379 "$PLAN/ladders" "$PLAN/results/frozen_predictors.json" | tar -x -C "$DATA/t2_plan_4738379" --strip-components=2
python -B scripts/eval/analyze_pattern_follows_budget.py early-stop --control "$DATA/t2_plan_4738379/ladders" --follow "$DATA/ladders" \
    --predictors "$DATA/t2_plan_4738379/results/frozen_predictors.json" --out "reports/$TOPIC/results"
CUDA_VISIBLE_DEVICES=${GPU:-0} python -B reports/adaptivity_levers__pattern_follows_budget/analysis/swap_masks.py --work "$DATA/swap_masks"
python -B reports/adaptivity_levers__pattern_follows_budget/analysis/figures.py
