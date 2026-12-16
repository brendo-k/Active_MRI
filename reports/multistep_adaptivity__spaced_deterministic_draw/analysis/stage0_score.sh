#!/usr/bin/env bash
# Stage 0: evaluation-only selection swaps on existing upright tier-F checkpoints (no training).
# Usage: stage0_score.sh <gpu> <short name>...   (short names: L_fscr1 F_lrs F_fscr1)
# Draw seed 0 is the fixed mask of blue_noise / capped (top-k); seeds 1-8 are random draws.
set -euo pipefail
cd "$(dirname "$0")/../../.."
GPU=$1; shift
RUNS_DIR=${RUNS_DIR:-/export/scratch/bkadota/lrb_r8_sync/runs}
OUT=reports/multistep_adaptivity__spaced_deterministic_draw/stage0/scores
declare -A RUN=([L_fscr1]=L_1_s42_fscr1_tF_r150 [F_lrs]=F_4_s42_lrs_tF [F_fscr1]=F_4_s42_fscr1_tF_r150)
score() {  # short selection seeds...
  local short=$1 selection=$2; shift 2
  [ -f "$OUT/${short}__${selection}.json" ] && return 0
  CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python scripts/eval/eval_multistep_adaptivity.py score \
    --run "$RUNS_DIR/${RUN[$short]}" --name "${short}__${selection}" --out "$OUT" --selection "$selection" \
    --draw-seeds "$@" --no-swap --no-sensitivity --figures 0 --no-wandb
}
for short in "$@"; do
  score "$short" bernoulli 1 2 3 4 5 6 7 8
  score "$short" blue_noise 0 1 2 3 4 5 6 7 8
  score "$short" capped 0
done
