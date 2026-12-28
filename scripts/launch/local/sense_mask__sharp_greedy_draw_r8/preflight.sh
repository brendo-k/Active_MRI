#!/bin/bash
# Short runs (training.limit_batches=0.1, one epoch, cuDNN autotuner off, wandb off) into a new folder OUT:
#   average_s42      with its own arguments; must be bit-identical to the short run its experiment's identity check stored,
#                    so the reused arms still belong to this code and environment
#   greedy_sharp_s42  this experiment's arm; must train, and differently
# Then compare with reports/sense_mask__sharp_greedy_draw_r8/analysis/preflight.py --runs OUT.
#
#   bash scripts/launch/local/sense_mask__sharp_greedy_draw_r8/preflight.sh <OUT>

set -uo pipefail
OUT="${1:?give a new output folder}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
if [[ -e "$OUT" ]]; then
    echo "$OUT already exists; give a new folder" >&2
    exit 1
fi
mkdir -p "$OUT"
SHORT=(training.num_epochs=1 training.limit_batches=0.1 training.cudnn_benchmark=false)

short_run() {
    local gpu="$1" experiment="$2" arm="$3"
    (source "$CODE/scripts/launch/local/$experiment/common.sh"
     run_environment
     arm_args "$arm" || exit 1
     cd "$CODE" && WANDB_MODE=disabled CUDA_VISIBLE_DEVICES="$gpu" python train.py "${RECIPE[@]}" "${ARM_ARGS[@]}" "${SHORT[@]}" \
        "output.out_dir=$OUT/$arm" > "$OUT/$arm.log" 2>&1)
    echo "$arm rc=$?"
}

short_run "${GPU_A:-0}" sense_mask__sharp_greedy_draw_r8 greedy_sharp_s42 &
short_run "${GPU_B:-1}" sense_mask__support_spacing_joint_r8 average_s42 &
wait
