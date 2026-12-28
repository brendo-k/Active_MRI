# Settings for sense_mask__sharp_greedy_draw_r8 (reports/sense_mask__sharp_greedy_draw_r8/proposal.md), lab server.
# Arm, seed s in 42, 43, 44:
#   greedy_sharp_s<s>  greedy draw (sampler.selection=kernel_halftone) with one sharp generic Gaussian kernel (sigma 0.87 px)
#                      for every slice (scripts/data/build_blue_noise_kernel.py --sigma 0.87)
# Everything else is the recipe of sense_mask__support_spacing_joint_r8, taken from its own settings file. Reused arms:
# average_s<s> from that experiment, null_region_s<s> from sense_mask__loss_region_r8, and the wide-kernel arm (sigma 1.5 px)
# greedy_blue_s<s> from sense_mask__greedy_blue_noise_joint_r8.

EXP_DIR="${EXP_DIR:-/export/scratch/bkadota/sense_mask__sharp_greedy_draw_r8}"
RUNS_DIR="${RUNS_DIR:-$EXP_DIR/runs}"
KERNELS_DIR="${KERNELS_DIR:-$EXP_DIR/kernels}"
source "$(dirname "${BASH_SOURCE[0]}")/../sense_mask__support_spacing_joint_r8/common.sh"  # RECIPE, SEEDS, require_finished, run_environment

# The train.py arguments of one arm, in ARM_ARGS (after RECIPE; a repeated key's last value counts).
arm_args() {
    local arm="$1"
    if [[ ! "$arm" =~ ^greedy_sharp_s([0-9]+)$ ]]; then
        echo "unknown sense_mask__sharp_greedy_draw_r8 arm '$arm'" >&2
        return 1
    fi
    local seed="${BASH_REMATCH[1]}"
    if [[ " ${SEEDS[*]} " != *" $seed "* ]]; then
        echo "$arm: seed $seed is not one of ${SEEDS[*]}" >&2
        return 1
    fi
    ARM_ARGS=(sampler.sense_mask_method=null loss.loss_region=metric --seed "$seed"
              sampler.selection=kernel_halftone "sampler.spacing_kernels=$KERNELS_DIR/greedy_sharp.npz"
              "output.run_name=support_spacing_$arm")
}
