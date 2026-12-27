#!/bin/bash
# Part B: train one arm and score it. sbatch --export=ALL,ARM=<T|An>,SEED=<seed> code/scripts/launch/hpc/multistep_adaptivity__mask_turning_value/train.sbatch
#SBATCH --job-name=mtv_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
source "${EXP_DIR:-$HOME/scratch/multistep_adaptivity__mask_turning_value}/code/scripts/launch/hpc/multistep_adaptivity__mask_turning_value/common.sh"
: "${ARM:?}" "${SEED:?}"
start_job
NAME="${ARM}_s${SEED}_rot"
RUN_DIR="$RUNS_DIR/$NAME"
if [[ -e "$RUN_DIR/model.pt" ]]; then
    echo "$RUN_DIR already holds a run; move it aside to rerun (crashed runs are rerun in full)" >&2
    exit 1
fi
python scripts/seqmri_paper/train.py --arm "$ARM" --seed "$SEED" --rotate --data-root "$ESC_ROOT" --out "$RUN_DIR" --workers 10
python scripts/seqmri_paper/evaluate.py score --run "$RUN_DIR" --data-root "$ESC_ROOT" --out "$RESULTS" --name "${NAME}__test_tilted"
python scripts/seqmri_paper/turning.py --run "$RUN_DIR" --data-root "$ESC_ROOT" --out "$RESULTS"
echo "done $(date -Is)"
