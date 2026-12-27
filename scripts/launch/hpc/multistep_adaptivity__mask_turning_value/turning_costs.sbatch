#!/bin/bash
# Exploratory: cost of the centre hole and of the interpolation blur when a map is turned (turning_costs.py).
#SBATCH --job-name=mtv_cost
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
source "${EXP_DIR:-$HOME/scratch/multistep_adaptivity__mask_turning_value}/code/scripts/launch/hpc/multistep_adaptivity__mask_turning_value/common.sh"
start_job
cd "$EXP_DIR/code_costs"  # own checkout: queued trainings keep the commit in code/
echo "costs commit=$(git rev-parse HEAD)"
for seed in 42 43 44; do
    for run in "$RUNS_DIR/T_s${seed}_rot" "$PARKED_RUNS"/{L,Fb,F}_s${seed}_rot; do
        python scripts/seqmri_paper/turning_costs.py --run "$run" --data-root "$ESC_ROOT" --out "$RESULTS"
    done
done
echo "done $(date -Is)"
