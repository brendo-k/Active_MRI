#!/bin/bash
# The reuse condition of reports/sense_mask__cascade_supervision_r8/proposal.md: with loss.cascade_weight at its default
# (0) the reused arms train bit-identically at this run state and at the code they were trained with (null_region at
# 0270e32, outline_region at 6c09905), and the new flag changes training. Runs the first steps
# (training.limit_batches=0.1, one epoch, cuDNN autotuner off, wandb off) as two chains, one per GPU, so each pair that
# must match runs on the same card:
#   GPU_A (default 0): old_null, new_null, new_null_cascade
#   GPU_B (default 1): old_outline, new_outline, new_outline_cascade
# Then compare with reports/sense_mask__cascade_supervision_r8/analysis/identity.py.
#
#   bash scripts/launch/local/sense_mask__cascade_supervision_r8/identity_check.sh <clean checkout of 0270e32> <clean checkout of 6c09905>

set -uo pipefail
OLD_NULL_CODE="${1:?give a clean checkout of 0270e32 (the null_region training code)}"
OLD_OUTLINE_CODE="${2:?give a clean checkout of 6c09905 (the outline_region training code)}"
NEW_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
source "$NEW_CODE/scripts/launch/local/sense_mask__cascade_supervision_r8/common.sh"
OUT="$EXP_DIR/identity"
GPU_A="${GPU_A:-0}" GPU_B="${GPU_B:-1}"
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled
SHORT=(training.num_epochs=1 training.limit_batches=0.1 training.cudnn_benchmark=false)

for code in "$OLD_NULL_CODE" "$OLD_OUTLINE_CODE" "$NEW_CODE"; do
    if [[ -n "$(git -C "$code" status --porcelain --untracked-files=no)" ]]; then
        echo "$code has uncommitted changes" >&2
        exit 1
    fi
done
[[ "$(git -C "$OLD_NULL_CODE" rev-parse HEAD)" == 0270e32* ]] || { echo "$OLD_NULL_CODE is not 0270e32" >&2; exit 1; }
[[ "$(git -C "$OLD_OUTLINE_CODE" rev-parse HEAD)" == 6c09905* ]] || { echo "$OLD_OUTLINE_CODE is not 6c09905" >&2; exit 1; }

short_run() {
    local gpu="$1" code="$2" arm="$3" label="$4" rc
    arm_args "$arm" || return 1
    rm -rf "${OUT:?}/$label"
    (cd "$code" && CUDA_VISIBLE_DEVICES="$gpu" python train.py "${RECIPE[@]}" "${ARM_ARGS[@]}" "${SHORT[@]}" \
        "output.out_dir=$OUT/$label" > "$OUT/$label.log" 2>&1)
    rc=$?
    echo "$(date '+%F %T') gpu$gpu $label rc=$rc" | tee -a "$OUT/identity.log"
}

chain_null() {
    short_run "$GPU_A" "$OLD_NULL_CODE" null_region_s42 old_null
    short_run "$GPU_A" "$NEW_CODE" null_region_s42 new_null
    short_run "$GPU_A" "$NEW_CODE" null_cascade_s42 new_null_cascade
}

chain_outline() {
    short_run "$GPU_B" "$OLD_OUTLINE_CODE" outline_region_s42 old_outline
    short_run "$GPU_B" "$NEW_CODE" outline_region_s42 new_outline
    short_run "$GPU_B" "$NEW_CODE" outline_cascade_s42 new_outline_cascade
}

chain_null &
chain_outline &
wait
echo "$(date '+%F %T') identity chains finished" | tee -a "$OUT/identity.log"
