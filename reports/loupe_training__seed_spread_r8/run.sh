#!/usr/bin/env bash
# Regenerates the result files of reports/loupe_training__seed_spread_r8/ for one operating point:
#   bash reports/loupe_training__seed_spread_r8/run.sh p20    on the lab server, RTX A6000 (addendum_2026-12-03_p20_lab_server.md)
#   bash reports/loupe_training__seed_spread_r8/run.sh full   on CoreHPC, RTX PRO 6000 (the proposal's one card type)
# RUNS holds that scale's 16 run directories. The 20% runs trained on the lab server and the full-data runs on CoreHPC
# (~/scratch/loupe_training__seed_spread_r8/runs there), all through scripts/launch/hpc/loupe_training__seed_spread_r8/train.sbatch at
# run state 6b6d27a. All 32 are also in /export/scratch/bkadota/loupe_training__seed_spread_r8/runs on the lab server
# (checkpoints/ssr8_* link to them). The results were produced at 9cedfb8 by that folder's score.sbatch, which runs the same
# guard, score, masks and summary commands. Pick the GPU with CUDA_VISIBLE_DEVICES.
# The score step reuses <scale>.per_slice.npz: delete it to force a rescore (55 min on an RTX PRO 6000, 2 h 22 min on an A6000).
# The two p20-only checks at the end need the card that produced p20.per_slice.npz (an A6000).
set -euo pipefail
cd "$(dirname "$0")/../.."
SCALE=${1:?usage: run.sh p20|full}
REPORT=reports/loupe_training__seed_spread_r8
SUFFIX=
[[ "$SCALE" == p20 ]] && SUFFIX=_p20
if [[ "$SCALE" == p20 ]]; then
    RUNS=${RUNS:-/export/scratch/bkadota/loupe_training__seed_spread_r8/runs}
else
    RUNS=${RUNS:-$HOME/scratch/loupe_training__seed_spread_r8/runs}
fi

GUARDS=$REPORT/guards_$SCALE.txt
: > "$GUARDS"
guard() {
    local result=FAIL
    python scripts/diagnostics/seed_spread_r8_checks.py "$@" >> "$GUARDS" 2>&1 && result=pass
    echo "GUARD $result: $*" | tee -a "$GUARDS"
}
ALL_RUNS=()
for m in 42 43 44; do
    ALL_RUNS+=("$RUNS/J_s$m$SUFFIX" "$RUNS/C_s$m$SUFFIX")
    for v in 42 43 44; do
        guard frozen --run "$RUNS/F_m${m}_v${v}$SUFFIX" --source "$RUNS/J_s$m$SUFFIX"
        ALL_RUNS+=("$RUNS/F_m${m}_v${v}$SUFFIX")
    done
done
for arm in C_s42 C_s43 C_s44 C_s42_rep; do
    guard caipi-fraction --run "$RUNS/$arm$SUFFIX"
done
guard run-info --commit 6b6d27ae61699d405b1e6662ae6be9ab2bc8c28e --runs "${ALL_RUNS[@]}" "$RUNS/C_s42_rep$SUFFIX"

python scripts/eval/seed_spread_r8_score.py --runs-dir "$RUNS" --scale "$SCALE" --out "$REPORT/$SCALE.json"
python scripts/plots/seed_spread_r8_masks.py --runs-dir "$RUNS" --scale "$SCALE" --out "$REPORT/masks_$SCALE.json"
python scripts/eval/seed_spread_r8_summary.py --scores "$REPORT/$SCALE.json" --masks "$REPORT/masks_$SCALE.json" --out "$REPORT/summary_$SCALE.json"

if [[ "$SCALE" == p20 ]]; then
    python scripts/diagnostics/seed_spread_r8_scorer_crosscheck.py --run "$RUNS/J_s42_p20" --cache "$REPORT/p20.per_slice.npz" --out "$REPORT/scorer_crosscheck_p20.json"
    python scripts/diagnostics/seed_spread_r8_checks.py same-draws --runs "$RUNS/J_s42_p20" "$RUNS/F_m42_v43_p20" > "$REPORT/same_draws_p20.txt"
fi
