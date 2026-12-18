# Settings for the multistep_adaptivity__seqmri_paper_replication CoreHPC jobs
# (reports/multistep_adaptivity__seqmri_paper_replication/proposal.md). Sourced by the sbatch scripts, never run on the
# login node. Layout under $EXP_DIR (~/scratch/multistep_adaptivity__seqmri_paper_replication):
#   code/  this branch          esc/  the emulated single-coil set          runs/<arm>_s<seed>_<rot|up>/
EXP_DIR="${EXP_DIR:-$HOME/scratch/multistep_adaptivity__seqmri_paper_replication}"
KNEE_ROOT="$HOME/scratch/data/fastmri/knee/data"
ESC_ROOT="$EXP_DIR/esc"
RUNS_DIR="$EXP_DIR/runs"

start_job() {
    source /mnt/software/ohpc/pub/miniforge3/25.11.0/etc/profile.d/conda.sh
    conda activate dl
    export WANDB_MODE=offline PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
    cd "$EXP_DIR/code"
    echo "host=$(hostname) commit=$(git rev-parse HEAD) start=$(date -Is)"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
}
