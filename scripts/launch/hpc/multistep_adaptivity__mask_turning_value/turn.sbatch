#!/bin/bash
# Part A: score the 9 parked checkpoints with densities turned by +θ and -θ, and rescore L as a health check.
#SBATCH --job-name=mtv_turn
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
source "${EXP_DIR:-$HOME/scratch/multistep_adaptivity__mask_turning_value}/code/scripts/launch/hpc/multistep_adaptivity__mask_turning_value/common.sh"
start_job
for seed in 42 43 44; do
    python scripts/seqmri_paper/evaluate.py score --run "$PARKED_RUNS/L_s${seed}_rot" --data-root "$ESC_ROOT" \
        --out "$RESULTS" --name "L_s${seed}_rot__test_tilted"
    for arm in Fb F L; do
        python scripts/seqmri_paper/turning.py --run "$PARKED_RUNS/${arm}_s${seed}_rot" --data-root "$ESC_ROOT" --out "$RESULTS"
    done
done
echo "done $(date -Is)"
