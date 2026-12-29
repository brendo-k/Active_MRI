# Settings for the multistep_adaptivity__seqmri_original_code_check CoreHPC jobs (reports/<topic>/proposal.md). Sourced
# by the sbatch scripts, never run on the login node. Layout under $EXP_DIR (~/scratch/<topic>):
#   code/  this branch    orig/  a clean checkout of cf503ae    data/knee/  h5 files    runs/  results/
EXP_DIR="${EXP_DIR:-$HOME/scratch/multistep_adaptivity__seqmri_original_code_check}"
ESC_ROOT="$HOME/scratch/multistep_adaptivity__seqmri_paper_replication/esc"
ORIG="$EXP_DIR/orig"
KNEE="$EXP_DIR/data/knee"
ORIG_ENV="$HOME/scratch/conda/seqmri_orig_py38"  # relocatable Python 3.8 + torch 1.7.1+cu110 (scripts/seqmri_original/env_freeze.txt),
                                                # built on the lab server because compute nodes have no internet

start_job() {  # start_job <dl|orig>
    if [[ "$1" == orig ]]; then
        export PATH="$ORIG_ENV/bin:$PATH" PYTHONNOUSERSITE=1
    else
        source /mnt/software/ohpc/pub/miniforge3/25.11.0/etc/profile.d/conda.sh
        conda activate "$1"
    fi
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg HDF5_USE_FILE_LOCKING=FALSE
    echo "host=$(hostname) code=$(git -C "$EXP_DIR/code" rev-parse HEAD) orig=$(git -C "$ORIG" rev-parse HEAD) start=$(date -Is)"
    [[ -z "$(git -C "$ORIG" status --porcelain --untracked-files=no)" ]] || { echo "orig/ has edits" >&2; exit 1; }
}
