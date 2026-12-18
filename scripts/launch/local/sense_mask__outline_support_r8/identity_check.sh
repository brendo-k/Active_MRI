#!/bin/bash
# The reuse condition of reports/sense_mask__outline_support_r8/proposal.md: the reused null_region / pre_region arms
# train bit-identically at this run state and at 0270e32, the code they were trained with. Runs the first steps
# (training.limit_batches=0.1, one epoch, cuDNN autotuner off, wandb off) of null_region_s42 and pre_region_s42 with
# train.py from OLD_CODE and from this checkout, plus outline_region_s42 from this checkout (the new support must change
# training), one after another on GPU (default 0). Then compare with
# reports/sense_mask__outline_support_r8/analysis/identity.py.
#
#   bash scripts/launch/local/sense_mask__outline_support_r8/identity_check.sh <OLD_CODE: clean checkout of 0270e32>

set -uo pipefail
OLD_CODE="${1:?give the old code directory (a clean checkout of 0270e32)}"
NEW_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
source "$NEW_CODE/scripts/launch/local/sense_mask__outline_support_r8/common.sh"
OUT="$EXP_DIR/identity"
GPU="${GPU:-0}"
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled
SHORT=(training.num_epochs=1 training.limit_batches=0.1 training.cudnn_benchmark=false)

short_run() {
    local code="$1" arm="$2" label="$3"
    arm_args "$arm" || return 1
    rm -rf "$OUT/$label"
    (cd "$code" && CUDA_VISIBLE_DEVICES="$GPU" python train.py "${RECIPE[@]}" "${ARM_ARGS[@]}" "${SHORT[@]}" \
        "output.out_dir=$OUT/$label" > "$OUT/$label.log" 2>&1)
    echo "$label rc=$?"
}

short_run "$OLD_CODE" pre_region_s42 old_pre
short_run "$NEW_CODE" pre_region_s42 new_pre
short_run "$OLD_CODE" null_region_s42 old_null
short_run "$NEW_CODE" null_region_s42 new_null
short_run "$NEW_CODE" outline_region_s42 new_outline
