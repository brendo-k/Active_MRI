# Settings for sense_mask__loss_region_r8 (reports/sense_mask__loss_region_r8/proposal.md), lab server.
# Arms, seed s in 42, 43, 44:
#   null_region_s<s>  maps RSS-normalised over the whole field of view, L1 only inside the metric mask
#   pre_region_s<s>   maps zeroed outside the RSS of the 10 x 10 k-space centre, L1 only inside the metric mask
#   null_whole_s<s>, pre_whole_s<s>  the same with the whole-image L1: exactly the train.py arguments of the
#                     sense_mask__support_maps_loupe_r8 runs null_s<s> / pre_s<s>, which this experiment reuses
#                     (trained here only by identity_check.sh)
# Everything else is the recipe below, the parked experiment's: joint LOUPE + VarNet, blue-noise draw, random-mask
# warm-up, 20% data, 40 epochs.

EXP_DIR="${EXP_DIR:-/export/scratch/bkadota/sense_mask__loss_region_r8}"
RUNS_DIR="${RUNS_DIR:-$EXP_DIR/runs}"
REUSED_RUNS_DIR=/export/scratch/bkadota/sense_mask__support_maps_loupe_r8/runs
SEEDS=(42 43 44)

RECIPE=(--model sequential --recon varnet --dataset fastmri_local_v1_flair_knee --acceleration 8 --batch-size 16
        'misc.resolution=[320,320]' sampler.budget_over=acquired sampler.preselect_num=10
        recon.num_cascades=6 recon.chans=18 training.lr=0.001 training.lr_scheduler=step training.lr_gamma=0.1
        training.val_every=5 training.num_step=1 datasets.roots.local_batch2=/export/scratch/bkadota/fastmri_raw/knee
        sampler.sampler_type=loupe_2d sampler.anatomy_conditioning=false sampler.loupe_vd_init_power=0
        sampler.slope=10 sampler.lr=0.001
        datasets.limit_volumes=0.2 training.num_epochs=40 training.lr_step_size=36
        sampler.selection=blue_noise sampler.flat_mask_fraction=0.25 sampler.flat_mask_decay_epochs=12)

# The train.py arguments of one arm, in ARM_ARGS (after RECIPE).
arm_args() {
    local arm="$1"
    if [[ ! "$arm" =~ ^(null|pre)_(whole|region)_s([0-9]+)$ ]]; then
        echo "unknown sense_mask__loss_region_r8 arm '$arm'" >&2
        return 1
    fi
    local method="${BASH_REMATCH[1]}" region="${BASH_REMATCH[2]}" seed="${BASH_REMATCH[3]}"
    if [[ " ${SEEDS[*]} " != *" $seed "* ]]; then
        echo "$arm: seed $seed is not one of ${SEEDS[*]}" >&2
        return 1
    fi
    local maps="$method"
    [[ "$method" == pre ]] && maps=pre_network
    if [[ "$region" == whole ]]; then
        ARM_ARGS=("sampler.sense_mask_method=$maps" --seed "$seed" "output.run_name=support_maps_${method}_s$seed")
    else
        ARM_ARGS=("sampler.sense_mask_method=$maps" loss.loss_region=metric --seed "$seed" "output.run_name=loss_region_$arm")
    fi
}

# Exit non-zero unless the checkpoint exists and reached its run's last epoch.
require_finished() {
    python - "$1" <<'PY'
import sys
import torch

path = sys.argv[1]
try:
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
except FileNotFoundError:
    sys.exit(f'{path} does not exist')
epoch, epochs = checkpoint['epoch'] + 1, checkpoint['options'].num_epochs
if epoch != epochs:
    sys.exit(f'{path} stopped at epoch {epoch} of {epochs}')
print(f'{path}: finished, epoch {epoch} of {epochs}')
PY
}
