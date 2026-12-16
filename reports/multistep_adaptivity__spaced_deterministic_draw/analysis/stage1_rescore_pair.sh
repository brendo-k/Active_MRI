#!/usr/bin/env bash
# Rescore L_pair_s42's random draws (seeds 1-8) with a fresh U(0, 1) map per selection round (commit 3ed462c). The
# CoreHPC score reused one map across the 4 rounds; its files are in stage1/superseded_shared_round_map/.
# Usage: stage1_rescore_pair.sh <gpu>.  Delete stage1/scores/L_pair_s42__draws.* to recompute.
set -euo pipefail
cd "$(dirname "$0")/../../.."
GPU=$1
RUNS_DIR=${RUNS_DIR:-/export/scratch/bkadota/sdd_sync/runs}
OUT=reports/multistep_adaptivity__spaced_deterministic_draw/stage1/scores
[ -f "$OUT/L_pair_s42__draws.json" ] && exit 0
CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python scripts/eval/eval_multistep_adaptivity.py score \
  --run "$RUNS_DIR/L_pair_s42" --name L_pair_s42__draws --out "$OUT" \
  --draw-seeds 1 2 3 4 5 6 7 8 --no-swap --no-sensitivity --figures 0 --no-wandb
