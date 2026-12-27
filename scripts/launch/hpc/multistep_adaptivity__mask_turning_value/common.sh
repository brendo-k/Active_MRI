# Settings for the multistep_adaptivity__mask_turning_value CoreHPC jobs (reports/<topic>/proposal.md). Sourced by the
# sbatch scripts, never run on the login node. Layout under $EXP_DIR (~/scratch/<topic>):
#   code/  this branch     runs/<T|An>_s<seed>_rot/  new trainings     parked_runs/<F|Fb|L>_s<seed>_rot/  existing
#   checkpoints     results/  scores. The dataset stays in the parked replication's folder.
EXP_DIR="${EXP_DIR:-$HOME/scratch/multistep_adaptivity__mask_turning_value}"
ESC_ROOT="$HOME/scratch/multistep_adaptivity__seqmri_paper_replication/esc"
RUNS_DIR="$EXP_DIR/runs"
PARKED_RUNS="$EXP_DIR/parked_runs"
RESULTS="$EXP_DIR/results"

start_job() {
    source /mnt/software/ohpc/pub/miniforge3/25.11.0/etc/profile.d/conda.sh
    conda activate dl
    export WANDB_MODE=offline PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
    cd "$EXP_DIR/code"
    echo "host=$(hostname) commit=$(git rev-parse HEAD) start=$(date -Is)"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
}
