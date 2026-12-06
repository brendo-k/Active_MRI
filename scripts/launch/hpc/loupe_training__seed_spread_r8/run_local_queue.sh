#!/bin/bash
# Runs loupe_training__seed_spread_r8 arms back to back on one lab-server GPU, through the same train.sbatch and arm
# arguments as CoreHPC (reports/loupe_training__seed_spread_r8/addendum_2026-12-03_p20_lab_server.md). Training runs from
# the clean run-state clone in $EXP_DIR/code, scoring from the checkout this script sits in. Each item is an arm, or
# score:<scale>, which waits until every arm of that scale has ended and runs score.sbatch if all of them finished.
# An F arm waits until its J arm has ended and is skipped if that failed. A failed arm is rerun once, in full. Logs and
# <arm>.done / <arm>.failed markers go to $EXP_DIR/local_log. One queue per GPU, from an activated env:
#
#   CUDA_VISIBLE_DEVICES=0 EXP_DIR=/export/scratch/bkadota/loupe_training__seed_spread_r8 TRAIN_COMMIT=<run state> \
#       bash $EXP_DIR/code_score/scripts/launch/hpc/loupe_training__seed_spread_r8/run_local_queue.sh J_s42_p20 ... score:p20

set -uo pipefail
TOPIC=loupe_training__seed_spread_r8
USAGE="set CUDA_VISIBLE_DEVICES to one GPU, EXP_DIR and TRAIN_COMMIT (the run-state hash the runs must record)"
: "${CUDA_VISIBLE_DEVICES:?$USAGE}" "${EXP_DIR:?$USAGE}" "${TRAIN_COMMIT:?$USAGE}"
export EXP_DIR TRAIN_COMMIT LAB_SERVER_TEST=1 GPU_NAME="${GPU_NAME:-RTX A6000}"
SCORE_CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
LOG_DIR="$EXP_DIR/local_log"
mkdir -p "$LOG_DIR"

log() {
    echo "$(date '+%F %T') gpu$CUDA_VISIBLE_DEVICES $*" | tee -a "$LOG_DIR/queue.log"
}

ended() {
    [[ -e "$LOG_DIR/$1.done" || -e "$LOG_DIR/$1.failed" ]]
}

arms_of_scale() {
    local suffix= seed varnet
    [[ "$1" == p20 ]] && suffix=_p20
    for seed in 42 43 44; do
        printf '%s\n' "J_s$seed$suffix" "C_s$seed$suffix"
        for varnet in 42 43 44; do
            printf '%s\n' "F_m${seed}_v$varnet$suffix"
        done
    done
    printf '%s\n' "C_s42_rep$suffix"
}

train_arm() {
    local arm="$1" attempt
    rm -f "$LOG_DIR/$arm.done" "$LOG_DIR/$arm.failed"
    for attempt in 1 2; do
        log "$arm attempt $attempt start"
        if ARM="$arm" CODE_DIR="$EXP_DIR/code" bash "$EXP_DIR/code/scripts/launch/hpc/$TOPIC/train.sbatch" \
                >> "$LOG_DIR/$arm.log" 2>&1; then
            touch "$LOG_DIR/$arm.done"
            log "$arm done"
            return
        fi
        log "$arm attempt $attempt FAILED"
    done
    touch "$LOG_DIR/$arm.failed"
}

score_scale() {
    local scale="$1" arms arm
    mapfile -t arms < <(arms_of_scale "$scale")
    for arm in "${arms[@]}"; do
        until ended "$arm"; do sleep 300; done
    done
    for arm in "${arms[@]}"; do
        if [[ -e "$LOG_DIR/$arm.failed" ]]; then
            log "score $scale skipped: $arm failed"
            return
        fi
    done
    log "score $scale start"
    if SCALE="$scale" CODE_DIR="$SCORE_CODE_DIR" bash "$SCORE_CODE_DIR/scripts/launch/hpc/$TOPIC/score.sbatch" \
            > "$LOG_DIR/score_$scale.log" 2>&1; then
        log "score $scale done"
    else
        log "score $scale FAILED"
    fi
}

for item in "$@"; do
    if [[ "$item" =~ ^score:(full|p20)$ ]]; then
        score_scale "${BASH_REMATCH[1]}"
    elif [[ "$item" =~ ^F_m([0-9]+)_v[0-9]+(_p20)?$ ]]; then
        joint="J_s${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
        until ended "$joint"; do sleep 120; done
        if [[ -e "$LOG_DIR/$joint.failed" ]]; then
            touch "$LOG_DIR/$item.failed"
            log "$item skipped: $joint failed"
        else
            train_arm "$item"
        fi
    else
        train_arm "$item"
    fi
done
