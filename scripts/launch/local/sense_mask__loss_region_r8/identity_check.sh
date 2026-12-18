#!/bin/bash
# The reuse condition of reports/sense_mask__loss_region_r8/proposal.md: with the default whole-image loss, this code
# trains bit-identically to the code the reused runs were trained with. Runs the first steps of arm pre_whole_s42
# (training.limit_batches=0.1, one epoch, cuDNN autotuner off, wandb off) with train.py from OLD_CODE twice (the step is
# reproducible) and from this checkout once, plus pre_region_s42 from this checkout (the option changes training).
# Two chains on GPU_A and GPU_B (default 0 and 1; one after the other when equal). Then compare with reports/sense_mask__loss_region_r8/analysis/identity.py.
#
#   bash scripts/launch/local/sense_mask__loss_region_r8/identity_check.sh <OLD_CODE: export of main 4641714>

set -uo pipefail
OLD_CODE="${1:?give the old code directory (git archive 4641714)}"
NEW_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
source "$NEW_CODE/scripts/launch/local/sense_mask__loss_region_r8/common.sh"
OUT="$EXP_DIR/identity"
GPU_A="${GPU_A:-0}" GPU_B="${GPU_B:-1}"
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled
SHORT=(training.num_epochs=1 training.limit_batches=0.1 training.cudnn_benchmark=false)

short_run() {
    local gpu="$1" code="$2" arm="$3" label="$4"
    arm_args "$arm" || return 1
    rm -rf "$OUT/$label"
    (cd "$code" && CUDA_VISIBLE_DEVICES="$gpu" python train.py "${RECIPE[@]}" "${ARM_ARGS[@]}" "${SHORT[@]}" \
        "output.out_dir=$OUT/$label" > "$OUT/$label.log" 2>&1)
    echo "$label rc=$?"
}

chain_a() { short_run "$GPU_A" "$OLD_CODE" pre_whole_s42 old_a; short_run "$GPU_A" "$NEW_CODE" pre_whole_s42 new_whole; }
chain_b() { short_run "$GPU_B" "$OLD_CODE" pre_whole_s42 old_b; short_run "$GPU_B" "$NEW_CODE" pre_region_s42 new_region; }
if [[ "$GPU_A" == "$GPU_B" ]]; then
    chain_a; chain_b
else
    chain_a & chain_b & wait
fi
