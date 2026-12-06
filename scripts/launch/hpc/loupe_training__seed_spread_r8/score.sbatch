#!/bin/bash
# Scores one operating point of loupe_training__seed_spread_r8 (reports/loupe_training__seed_spread_r8/proposal.md):
# every finished run on its own mask and every J and F network on the other J masks (seed_spread_r8_score.py), the J
# masks' agreement (seed_spread_r8_masks.py) and the Gate 1 summary (seed_spread_r8_summary.py). Runs from a separate
# code copy (CODE_DIR) so the training runs keep the run-state commit they launched from. Submit from $EXP_DIR
# (~/scratch/loupe_training__seed_spread_r8) once every run of that scale has finished:
#
#   sbatch --gres=gpu:nvidia_rtx_pro_6000:1 \
#       --export=ALL,SCALE=full,CODE_DIR=$PWD/code_score,TRAIN_COMMIT=<run-state hash>,GPU_NAME='RTX PRO 6000' \
#       code_score/scripts/launch/hpc/loupe_training__seed_spread_r8/score.sbatch
#
# It first records the proposal's validity guards on the real runs in scores/guards_<scale>.log (frozen mask identity, CAIPI
# fraction, recorded commit); the summary adds the per-run SSIM floor (0.80 at full data, 0.75 at p20).
#
#SBATCH --job-name=seed_spread_score
#SBATCH --partition=gpu
#SBATCH --account=hpc_core
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96GB
#SBATCH --time=10:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
TOPIC=loupe_training__seed_spread_r8
USAGE="submit with --export=ALL,SCALE=<full|p20>,CODE_DIR=<scoring code copy>,TRAIN_COMMIT=<run-state hash>,GPU_NAME=<card>"
: "${CODE_DIR:?$USAGE}" "${SCALE:?$USAGE}" "${TRAIN_COMMIT:?$USAGE}"
source "$CODE_DIR/scripts/launch/hpc/$TOPIC/common.sh"
start_job
SCORES_DIR="$EXP_DIR/scores"
mkdir -p "$SCORES_DIR"
suffix=
[[ "$SCALE" == p20 ]] && suffix=_p20

# The proposal's validity guards on the real runs; each result is recorded, none stops the scoring.
GUARDS="$SCORES_DIR/guards_$SCALE.log"
: > "$GUARDS"
guard() {
    local result=FAIL
    python scripts/diagnostics/seed_spread_r8_checks.py "$@" >> "$GUARDS" 2>&1 && result=pass
    echo "GUARD $result: $*" | tee -a "$GUARDS"
}
for m in "${SEEDS[@]}"; do
    for v in "${SEEDS[@]}"; do
        guard frozen --run "$RUNS_DIR/F_m${m}_v${v}$suffix" --source "$RUNS_DIR/J_s$m$suffix"
    done
done
for arm in C_s42 C_s43 C_s44 C_s42_rep; do
    guard caipi-fraction --run "$RUNS_DIR/$arm$suffix"
done
ALL_RUNS=()
for s in "${SEEDS[@]}"; do
    ALL_RUNS+=("$RUNS_DIR/J_s$s$suffix" "$RUNS_DIR/C_s$s$suffix")
    for v in "${SEEDS[@]}"; do ALL_RUNS+=("$RUNS_DIR/F_m${s}_v$v$suffix"); done
done
guard run-info --commit "$TRAIN_COMMIT" --runs "${ALL_RUNS[@]}" "$RUNS_DIR/C_s42_rep$suffix"

python scripts/eval/seed_spread_r8_score.py --runs-dir "$RUNS_DIR" --scale "$SCALE" --out "$SCORES_DIR/$SCALE.json"
python scripts/plots/seed_spread_r8_masks.py --runs-dir "$RUNS_DIR" --scale "$SCALE" --out "$SCORES_DIR/masks_$SCALE.json"
python scripts/eval/seed_spread_r8_summary.py --scores "$SCORES_DIR/$SCALE.json" --masks "$SCORES_DIR/masks_$SCALE.json" \
    --out "$SCORES_DIR/summary_$SCALE.json"
