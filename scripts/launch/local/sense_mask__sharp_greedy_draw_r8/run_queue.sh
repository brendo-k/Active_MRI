#!/bin/bash
# Trains sense_mask__sharp_greedy_draw_r8 arms back to back on one lab-server GPU, from the run-state snapshot this
# script sits in. A failed arm is moved aside and rerun once, in full; an arm that already has a .done or .failed marker is
# skipped. Logs and markers go to $EXP_DIR/local_log. One queue per GPU, from an activated env:
#
#   CUDA_VISIBLE_DEVICES=0 TRAIN_COMMIT=<run state> bash <snapshot>/scripts/launch/local/sense_mask__sharp_greedy_draw_r8/run_queue.sh greedy_sharp_s42 greedy_sharp_s44

set -uo pipefail
USAGE="set CUDA_VISIBLE_DEVICES to one GPU and TRAIN_COMMIT to the run-state hash"
: "${CUDA_VISIBLE_DEVICES:?$USAGE}" "${TRAIN_COMMIT:?$USAGE}"
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
source "$CODE_DIR/scripts/launch/local/sense_mask__sharp_greedy_draw_r8/common.sh"
LOG_DIR="$EXP_DIR/local_log"
mkdir -p "$LOG_DIR" "$RUNS_DIR"
run_environment

log() {
    echo "$(date '+%F %T') gpu$CUDA_VISIBLE_DEVICES $*" | tee -a "$LOG_DIR/queue.log"
}

cd "$CODE_DIR"
if [[ "$(git rev-parse HEAD)" != "$TRAIN_COMMIT"* ]] || [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    log "snapshot $CODE_DIR is not a clean checkout of $TRAIN_COMMIT"
    exit 1
fi

train_arm() {
    local arm="$1" attempt run_dir="$RUNS_DIR/$1"
    if [[ -e "$LOG_DIR/$arm.done" || -e "$LOG_DIR/$arm.failed" ]]; then
        log "$arm already has a marker, skipped"
        return
    fi
    arm_args "$arm" || { touch "$LOG_DIR/$arm.failed"; return; }
    for attempt in 1 2; do
        if [[ -e "$run_dir" ]]; then
            mv "$run_dir" "$run_dir.attempt-$(date +%Y%m%d-%H%M%S)"
        fi
        log "$arm attempt $attempt start"
        if python train.py "${RECIPE[@]}" "${ARM_ARGS[@]}" "output.out_dir=$run_dir" >> "$LOG_DIR/$arm.log" 2>&1 \
                && require_finished "$run_dir/last_model.pt" >> "$LOG_DIR/$arm.log" 2>&1; then
            touch "$LOG_DIR/$arm.done"
            log "$arm done"
            return
        fi
        log "$arm attempt $attempt FAILED"
    done
    touch "$LOG_DIR/$arm.failed"
}

for arm in "$@"; do
    train_arm "$arm"
done
log "queue finished: $*"
