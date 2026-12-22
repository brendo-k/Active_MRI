#!/bin/bash
# Checks on a compute node before the training runs start: the budget, launcher and selection-rule tests on the node's own
# torch and Python, with CUDA visible. The training jobs depend on it (--dependency=afterok).
#SBATCH --job-name=vbs_validate
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=01:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
TOPIC=adaptivity_levers__variable_budget_stopping
source "${EXP_DIR:-$HOME/scratch/$TOPIC}/code/scripts/launch/hpc/$TOPIC/common.sh"
start_job
python -m pytest -q tests/test_acquired_budget.py tests/test_selection_rules.py tests/test_variable_budget_launch.py \
    tests/test_run_naming.py
