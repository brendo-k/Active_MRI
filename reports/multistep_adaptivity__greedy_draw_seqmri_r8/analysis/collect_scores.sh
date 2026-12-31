#!/usr/bin/env bash
# Every score the comparison needs, in results/scores (FLAIR dev half, each sampler's fixed test draw):
#   the 5 new runs and the 5 blue-noise controls, copied from where their queues scored them;
#   the 5 controls and the 4 starting networks drawn with the new draw only at test (<name>__new_draw_at_test);
#   the 4 starting networks with their own blue-noise draw, to check that this branch still reproduces their stored scores.
# A score that is already there is kept: delete it to score again. One GPU with about 12 GB free (GPU=<index>, default 0).
#
#   GPU=0 bash reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/collect_scores.sh [references]
#
# `references` stops after the scores that need no new run: those of the starting networks.
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=reports/multistep_adaptivity__greedy_draw_seqmri_r8/results/scores
NEW=/export/scratch/bkadota/multistep_adaptivity__greedy_draw_seqmri_r8
CONTROL=/export/scratch/bkadota/multistep_adaptivity__fixed_learned_map_r8
export CUDA_VISIBLE_DEVICES="${GPU:-0}" OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=16 HDF5_USE_FILE_LOCKING=FALSE
mkdir -p "$OUT"

score() {
    local run="$1" name="$2"
    shift 2
    [[ -e "$OUT/$name.json" ]] || .venv/bin/python scripts/eval/eval_multistep_adaptivity.py score --run "$run" --name "$name" \
        --out "$OUT" --draw-seeds 0 --no-swap --no-sensitivity --no-wandb --figures 0 "$@"
}
NEW_DRAW=(--selection kernel_halftone --spacing-sigma 0.87)

.venv/bin/python -B reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/localise_settings.py
for run in "$NEW"/starting_networks/{F_blue_s42,L_blue_s42,L_blue_s43,L_blue_s44}; do
    score "$run" "$(basename "$run")"
    score "$run" "$(basename "$run")__new_draw_at_test" "${NEW_DRAW[@]}"
done
[[ "${1:-}" == references ]] && exit
for control in F_shifted_r1 F_shifted_r2 L_shifted_s42 L_shifted_s43 L_shifted_s44; do
    score "$CONTROL/runs/$control" "${control}__new_draw_at_test" "${NEW_DRAW[@]}"
    cp "$CONTROL/scores/$control.json" "$CONTROL/scores/$control.npz" "$OUT/"
done
for arm in F_greedy_r1 F_greedy_r2 L_greedy_s42 L_greedy_s43 L_greedy_s44; do
    cp "$NEW/scores/$arm.json" "$NEW/scores/$arm.npz" "$OUT/"
done
