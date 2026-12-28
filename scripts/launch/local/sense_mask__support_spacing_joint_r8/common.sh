# Settings for sense_mask__support_spacing_joint_r8 (reports/sense_mask__support_spacing_joint_r8/proposal.md), lab server.
# Arms, seed s in 42, 43, 44; the greedy halftone draw spaces the samples by a kernel built from
#   own_s<s>      this patient's coils and object support
#   average_s<s>  the protocol's average kernel (non-adaptive twin)
#   other_s<s>    this patient's coils and another patient's support
#   control_s<s>  exactly the train.py arguments of null_region_s<s> of sense_mask__loss_region_r8, the reused blue-noise
#                 baseline (trained here only by identity_check.sh)
# Everything else is null_region's recipe, taken from that experiment's own settings file.

EXP_DIR="${EXP_DIR:-/export/scratch/bkadota/sense_mask__support_spacing_joint_r8}"
RUNS_DIR="${RUNS_DIR:-$EXP_DIR/runs}"
KERNELS_DIR="${KERNELS_DIR:-$EXP_DIR/kernels}"
source "$(dirname "${BASH_SOURCE[0]}")/../sense_mask__loss_region_r8/common.sh"  # RECIPE, require_finished
SEEDS=(42 43 44)

# The train.py arguments of one arm, in ARM_ARGS (after RECIPE; a repeated key's last value counts).
arm_args() {
    local arm="$1"
    if [[ ! "$arm" =~ ^(own|average|other|control)_s([0-9]+)$ ]]; then
        echo "unknown sense_mask__support_spacing_joint_r8 arm '$arm'" >&2
        return 1
    fi
    local spacing="${BASH_REMATCH[1]}" seed="${BASH_REMATCH[2]}"
    if [[ " ${SEEDS[*]} " != *" $seed "* ]]; then
        echo "$arm: seed $seed is not one of ${SEEDS[*]}" >&2
        return 1
    fi
    ARM_ARGS=(sampler.sense_mask_method=null loss.loss_region=metric --seed "$seed")
    if [[ "$spacing" == control ]]; then
        ARM_ARGS+=("output.run_name=loss_region_null_region_s$seed")
    else
        ARM_ARGS+=(sampler.selection=kernel_halftone "sampler.spacing_kernels=$KERNELS_DIR/$spacing.npz"
                   "output.run_name=support_spacing_$arm")
    fi
}

run_environment() {
    export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=16 HDF5_USE_FILE_LOCKING=FALSE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
}
