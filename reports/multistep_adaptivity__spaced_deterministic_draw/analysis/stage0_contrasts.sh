#!/usr/bin/env bash
# Stage 0 readouts and contrasts from stage0_score.sh's scores.
set -euo pipefail
cd "$(dirname "$0")/../../.."
R=reports/multistep_adaptivity__spaced_deterministic_draw
args=()
for short in L_fscr1 F_lrs F_fscr1; do
  args+=(--readout "${short}_coin=${short}__bernoulli" --readout "${short}_blue_fixed=${short}__blue_noise:fixed"
         --readout "${short}_blue_random=${short}__blue_noise:random" --readout "${short}_topk=${short}__capped:fixed"
         --contrast "${short}_blue_fixed-${short}_coin" --contrast "${short}_blue_random-${short}_coin"
         --contrast "${short}_topk-${short}_coin" --contrast "${short}_blue_fixed-${short}_blue_random")
done
for f in F_lrs F_fscr1; do
  args+=(--contrast "${f}_coin-L_fscr1_coin" --contrast "${f}_blue_fixed-L_fscr1_blue_fixed")
done
.venv/bin/python $R/analysis/selection_contrasts.py --scores $R/stage0/scores "${args[@]}" --out $R/stage0/contrasts.json
