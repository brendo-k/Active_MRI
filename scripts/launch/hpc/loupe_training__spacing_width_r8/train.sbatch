#!/bin/bash
# One loupe_training__spacing_width_r8 run on CoreHPC, then its scores on all local v1 val slices. SCORE_ALSO names a finished
# network folder to score in the same job. Submit from $EXP_DIR (~/scratch/loupe_training__spacing_width_r8), after check.sbatch
# has passed:
#
#   sbatch --job-name=width_1.0px_s42 --export=ALL,ARM=width_1.0px_s42,EXPECTED_COMMIT=<run-state hash> \
#       code/scripts/launch/hpc/loupe_training__spacing_width_r8/train.sbatch
#
# A crashed run is rerun in full by submitting it again; its unfinished folder is moved aside to <run>.attempt-<time>.
#
#SBATCH --job-name=spacing_width
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_rtx_pro_6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96GB
#SBATCH --time=02:30:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
source "${EXP_DIR:-$HOME/scratch/loupe_training__spacing_width_r8}/code/scripts/launch/hpc/loupe_training__spacing_width_r8/common.sh"
: "${ARM:?submit with --export=ALL,ARM=<arm>,EXPECTED_COMMIT=<hash>}"
start_job
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
arm_args "$ARM"

RUN_DIR="$RUNS_DIR/$ARM"
if [[ -e "$RUN_DIR/last_model.pt" ]] && require_finished "$RUN_DIR/last_model.pt"; then
    echo "$RUN_DIR already holds a finished run" >&2
    exit 1
fi
if [[ -e "$RUN_DIR" ]]; then
    mv "$RUN_DIR" "$RUN_DIR.attempt-$(date +%Y%m%d-%H%M%S)"
fi
echo "arm=$ARM run=$RUN_DIR job=$SLURM_JOB_ID"
python train.py "${RECIPE[@]}" "${ARM_ARGS[@]}" "output.out_dir=$RUN_DIR"
require_finished "$RUN_DIR/last_model.pt"
python -B "reports/$TOPIC/analysis/score.py" --networks "$RUN_DIR" ${SCORE_ALSO:+"$SCORE_ALSO"} --kernels "$KERNELS_DIR" \
    --data-of "$RUN_DIR" --out "$EXP_DIR/scores"
