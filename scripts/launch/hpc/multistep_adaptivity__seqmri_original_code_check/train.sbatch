#!/bin/bash
# Train and score the authors' LOUPE (README 2D 8x command) on our data. Submit from $EXP_DIR; EPOCHS=1 is a smoke run.
#SBATCH --job-name=spc_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96GB
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
source "${EXP_DIR:-$HOME/scratch/multistep_adaptivity__seqmri_original_code_check}/code/scripts/launch/hpc/multistep_adaptivity__seqmri_original_code_check/common.sh"
start_job orig
python3.8 "$EXP_DIR/code/scripts/seqmri_original/check_gpu.py"
EPOCHS="${EPOCHS:-50}"
NAME="orig_L_s42_up$([[ "$EPOCHS" == 50 ]] || echo "_smoke$SLURM_JOB_ID")"
RUN_DIR="$EXP_DIR/runs/$NAME"
[[ ! -e "$RUN_DIR/model.pt" ]] || { echo "$RUN_DIR already holds a run; move it aside" >&2; exit 1; }
cd "$ORIG"
mkdir -p datasets && ln -sfn "$KNEE" datasets/knee
mkdir -p "$EXP_DIR/runs" && ln -sfn "$EXP_DIR/runs" checkpoints  # their tester only accepts a relative run path
export PYTHONPATH="$ORIG"
python3.8 examples/loupe/train_loupe.py --exp-dir "checkpoints/$NAME" --dataset-name real-knee --accelerations 8 --model LOUPE \
    --input_chans 2 --line-constrained 0 --batch-size 16 --noise-type gaussian --loss_type ssim --save-model True \
    --preselect 1 --preselect_num 16 --lr 1e-3 --lr-step-size 10 --lr-gamma 0.5 --resolution 128 128 \
    --random_rotate 0 --device cuda:0 --random_baseline 0 --poisson 0 --spectrum 0 --equispaced 0 --num-epochs "$EPOCHS"
python3.8 "$EXP_DIR/code/scripts/seqmri_original/score.py" --run "checkpoints/$NAME" --data "$KNEE" --out "$EXP_DIR/results/$NAME.npz"
echo "done $(date -Is)"
