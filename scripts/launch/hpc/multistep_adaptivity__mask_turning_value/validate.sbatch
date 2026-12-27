#!/bin/bash
# Gate for the other jobs: tests, a 20-batch T training, and 8-slice scores. Submit from $EXP_DIR.
#SBATCH --job-name=mtv_check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=1:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
source "${EXP_DIR:-$HOME/scratch/multistep_adaptivity__mask_turning_value}/code/scripts/launch/hpc/multistep_adaptivity__mask_turning_value/common.sh"
start_job
python -m pytest -q tests/test_mask_turning.py tests/test_seqmri_paper.py
SMOKE="$EXP_DIR/smoke/$SLURM_JOB_ID"
python scripts/seqmri_paper/train.py --arm T --seed 42 --rotate --data-root "$ESC_ROOT" --out "$SMOKE/T_s42_rot" \
    --epochs 1 --limit-train-batches 20 --workers 10 --no-wandb
python scripts/seqmri_paper/evaluate.py score --run "$SMOKE/T_s42_rot" --data-root "$ESC_ROOT" --out "$SMOKE/results" --limit 8
for arm in Fb F L; do
    python scripts/seqmri_paper/turning.py --run "$PARKED_RUNS/${arm}_s42_rot" --data-root "$ESC_ROOT" --out "$SMOKE/results" --limit 8
done
echo "done $(date -Is)"
