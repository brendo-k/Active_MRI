# Settings for the loupe_training__spacing_width_r8 CoreHPC jobs (reports/loupe_training__spacing_width_r8/proposal.md). Sourced by
# the sbatch scripts, never run on the login node. Arms, seed s in 42, 43, 44:
#   width_1.0px_s<s>, width_1.5px_s<s>   greedy draw (sampler.selection=kernel_halftone) with one Gaussian spacing kernel of that
#                                        sigma for every slice (scripts/data/build_blue_noise_kernel.py --sigma)
# Everything else is the blue-noise baseline's recipe, taken from its own settings file, with CoreHPC's data folders.

TOPIC=loupe_training__spacing_width_r8
EXP_DIR="${EXP_DIR:-$HOME/scratch/$TOPIC}"
CODE_DIR="${CODE_DIR:-$EXP_DIR/code}"
RUNS_DIR="${RUNS_DIR:-$EXP_DIR/runs}"
KERNELS_DIR="${KERNELS_DIR:-$EXP_DIR/kernels}"
source "$(dirname "${BASH_SOURCE[0]}")/../../local/sense_mask__loss_region_r8/common.sh"  # RECIPE, SEEDS, require_finished
RECIPE+=("datasets.roots.hpc=\"$HOME/scratch/data/fastmri/{anatomy}/data\""
         "datasets.roots.local_batch2=$HOME/scratch/data/fastmri/knee/data")
WIDTHS=(1.0px 1.5px)

# The train.py arguments of one arm, in ARM_ARGS (after RECIPE; a repeated key's last value counts).
arm_args() {
    local arm="$1"
    if [[ ! "$arm" =~ ^width_(1\.0px|1\.5px)_s(42|43|44)$ ]]; then
        echo "unknown $TOPIC arm '$arm'" >&2
        return 1
    fi
    ARM_ARGS=(sampler.sense_mask_method=null loss.loss_region=metric --seed "${BASH_REMATCH[2]}"
              sampler.selection=kernel_halftone "sampler.spacing_kernels=$KERNELS_DIR/width_${BASH_REMATCH[1]}.npz"
              "output.run_name=spacing_$arm")
}

# The job's environment, in a clean checkout of the run state it was submitted for.
start_job() {
    : "${EXPECTED_COMMIT:?submit with --export=ALL,...,EXPECTED_COMMIT=<run-state hash>}"
    export WANDB_MODE=offline WANDB_DIR="$EXP_DIR/wandb" HDF5_USE_FILE_LOCKING=FALSE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS="$SLURM_CPUS_PER_TASK" NUMBA_CACHE_DIR="/tmp/numba_$SLURM_JOB_ID"
    trap 'rm -rf "$NUMBA_CACHE_DIR"' EXIT
    mkdir -p "$WANDB_DIR"
    source /mnt/software/ohpc/pub/miniforge3/25.11.0/etc/profile.d/conda.sh
    conda activate dl
    cd "$CODE_DIR"
    if [[ "$(git rev-parse HEAD)" != "$EXPECTED_COMMIT" || -n "$(git status --porcelain --untracked-files=no)" ]]; then
        echo "$CODE_DIR is not a clean checkout of $EXPECTED_COMMIT" >&2
        return 1
    fi
    echo "host=$(hostname) commit=$EXPECTED_COMMIT" \
         "$(python -c 'import sys, torch; print(f"python={sys.version.split()[0]} torch={torch.__version__}")')"
}
