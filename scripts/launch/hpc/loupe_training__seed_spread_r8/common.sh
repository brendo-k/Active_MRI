# Settings for the loupe_training__seed_spread_r8 CoreHPC jobs (reports/loupe_training__seed_spread_r8/proposal.md).
# Sourced by the sbatch scripts, never run on the login node. Seeds s, m and v are 42, 43 or 44:
#   J_s<s>        joint LOUPE + VarNet: loupe_2d from a uniform-noise start, one shared mask, no flat-mask batches
#   C_s<s>        fixed 2D CAIPI 2x4 (R=8) cut to each slice's acquired region; only the VarNet trains
#   C_s42_rep     C_s42 again, unchanged: run-to-run nondeterminism
#   F_m<m>_v<v>   J_s<m>'s final mask frozen in every condition slot, and a fresh VarNet with seed v
# A _p20 suffix runs an arm at 20% of the data (datasets.limit_volumes=0.2) for 40 epochs, with the lr step at 36; its F
# arms freeze the _p20 J masks.
#
# Every run uses one card type: submit with its gres and set GPU_NAME to (part of) the device name torch reports.
# LAB_SERVER_TEST=1 runs the same scripts on the lab server, against its own data copy and the active Python env.

EXP_DIR="${EXP_DIR:-$HOME/scratch/loupe_training__seed_spread_r8}"
CODE_DIR="${CODE_DIR:-$EXP_DIR/code}"
RUNS_DIR="${RUNS_DIR:-$EXP_DIR/runs}"
JOINT_RUNS_DIR="${JOINT_RUNS_DIR:-$RUNS_DIR}"
SEEDS=(42 43 44)
CONDITIONS=(brain knee-PD knee-PDFS)
: "${GPU_NAME:?set GPU_NAME to (part of) the pinned card name torch reports, e.g. GPU_NAME='RTX PRO 6000'}"

if [[ "${LAB_SERVER_TEST:-0}" == 1 ]]; then
    DATA_OVERRIDES=(datasets.roots.local_batch2=/export/scratch/bkadota/fastmri_raw/knee)
else
    DATA_OVERRIDES=("datasets.roots.hpc=\"$HOME/scratch/data/fastmri/{anatomy}/data\""
                    "datasets.roots.local_batch2=$HOME/scratch/data/fastmri/knee/data")
fi
RECIPE=(--model sequential --recon varnet --dataset fastmri_local_v1_flair_knee --acceleration 8 --batch-size 16
        'misc.resolution=[320,320]' sampler.budget_over=acquired sampler.preselect_num=10
        recon.num_cascades=6 recon.chans=18 training.lr=0.001 training.lr_scheduler=step training.lr_gamma=0.1
        training.val_every=5 training.num_step=1 "${DATA_OVERRIDES[@]}")

start_job() {
    export WANDB_MODE=offline WANDB_DIR="$EXP_DIR/wandb" OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    mkdir -p "$WANDB_DIR"
    if [[ "${LAB_SERVER_TEST:-0}" != 1 ]]; then
        source /mnt/software/ohpc/pub/miniforge3/25.11.0/etc/profile.d/conda.sh
        conda activate dl
    fi
    local card
    card="$(python -c 'import torch; print(torch.cuda.get_device_name(0))')"
    if [[ "$card" != *"$GPU_NAME"* ]]; then
        echo "this job got a '$card', not the pinned '$GPU_NAME'" >&2
        exit 1
    fi
    cd "$CODE_DIR"
    echo "host=$(hostname) gpu=$card commit=$(git rev-parse HEAD)" \
         "$(python -c 'import sys, torch; print(f"python={sys.version.split()[0]} torch={torch.__version__}")')"
}

is_seed() {
    [[ " ${SEEDS[*]} " == *" $1 "* ]]
}

# The train.py arguments of one arm, in ARM_ARGS (after RECIPE). F arms also set FROZEN_SOURCE, the joint checkpoint
# whose mask they freeze.
arm_args() {
    local arm="$1"
    if [[ ! "$arm" =~ ^(J_s([0-9]+)|C_s([0-9]+)(_rep)?|F_m([0-9]+)_v([0-9]+))(_p20)?$ ]]; then
        echo "unknown loupe_training__seed_spread_r8 arm '$arm'" >&2
        exit 1
    fi
    local joint_seed="${BASH_REMATCH[2]}" caipi_seed="${BASH_REMATCH[3]}" repeat="${BASH_REMATCH[4]}"
    local mask_seed="${BASH_REMATCH[5]}" varnet_seed="${BASH_REMATCH[6]}" scale="${BASH_REMATCH[7]}"
    local seed slots=() condition
    FROZEN_SOURCE=
    if [[ -n "$joint_seed" ]]; then
        seed="$joint_seed"
        ARM_ARGS=(sampler.sampler_type=loupe_2d sampler.anatomy_conditioning=false sampler.loupe_vd_init_power=0
                  sampler.slope=10 sampler.lr=0.001)
    elif [[ -n "$caipi_seed" ]]; then
        seed="$caipi_seed"
        if [[ -n "$repeat" && "$caipi_seed" != 42 ]]; then
            echo "$arm: only C_s42 has a repeat" >&2
            exit 1
        fi
        ARM_ARGS=(sampler.sampler_type=caipi_2d sampler.caipi_accel_y=2 sampler.caipi_accel_z=4
                  sampler.anatomy_conditioning=false)
    else
        seed="$varnet_seed"
        if ! is_seed "$mask_seed"; then
            echo "$arm: mask seed $mask_seed is not one of ${SEEDS[*]}" >&2
            exit 1
        fi
        FROZEN_SOURCE="$JOINT_RUNS_DIR/J_s${mask_seed}${scale}/last_model.pt"
        for condition in "${CONDITIONS[@]}"; do
            slots+=("$condition:'$FROZEN_SOURCE'")
        done
        ARM_ARGS=(sampler.sampler_type=loupe_2d sampler.anatomy_conditioning=true sampler.loupe_vd_init_power=0
                  sampler.slope=10 "sampler.fixed_mask_checkpoints={$(IFS=,; echo "${slots[*]}")}")
    fi
    if ! is_seed "$seed"; then
        echo "$arm: seed $seed is not one of ${SEEDS[*]}" >&2
        exit 1
    fi
    ARM_ARGS+=(--seed "$seed" "output.run_name=seed_spread_$arm")
    if [[ -n "$scale" ]]; then
        ARM_ARGS+=(datasets.limit_volumes=0.2 training.num_epochs=40 training.lr_step_size=36)
    else
        ARM_ARGS+=(datasets.limit_volumes=1 training.num_epochs=100 training.lr_step_size=90)
    fi
}

# Exit unless the checkpoint exists and reached its run's last epoch.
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
