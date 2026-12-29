#!/bin/bash
# Local counterpart of scripts/launch/hpc/<topic>/train.sbatch: a one-epoch trial, then the full 50 epochs only if the
# trial trains and scores. Same commands and data; the CoreHPC jobs waited two days for an L40S.
#   GPU=2 bash scripts/launch/local/multistep_adaptivity__seqmri_original_code_check/train.sh
# $EXP_DIR: env/ (relocatable torch 1.7.1+cu110, scripts/seqmri_original/env_freeze.txt), orig/ (clean cf503ae), data/knee/
set -eo pipefail
CODE="$(cd "$(dirname "$0")/../../../.." && pwd)"
EXP_DIR="${EXP_DIR:-/export/scratch/bkadota/seqmri_original_code_check}"
ORIG="$EXP_DIR/orig"
KNEE="$EXP_DIR/data/knee"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" PATH="$EXP_DIR/env/bin:$PATH" PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg HDF5_USE_FILE_LOCKING=FALSE PYTHONPATH="$ORIG"
echo "host=$(hostname) gpu=$GPU code=$(git -C "$CODE" rev-parse HEAD) orig=$(git -C "$ORIG" rev-parse HEAD) start=$(date -Is)"
[[ -z "$(git -C "$CODE" status --porcelain)" ]] || { echo "uncommitted changes in $CODE" >&2; exit 1; }
[[ -z "$(git -C "$ORIG" status --porcelain --untracked-files=no)" ]] || { echo "orig/ has edits" >&2; exit 1; }
python3.8 "$CODE/scripts/seqmri_original/check_gpu.py"
cd "$ORIG"
mkdir -p datasets && ln -sfn "$KNEE" datasets/knee
ln -sfn "$EXP_DIR/runs" checkpoints  # their tester only accepts a relative run path

train_and_score() {  # train_and_score <epochs> <run name>
    [[ ! -e "$EXP_DIR/runs/$2/model.pt" ]] || { echo "runs/$2 already holds a run; move it aside" >&2; exit 1; }
    echo "=== $2: $1 epoch(s), $(date -Is)"
    python3.8 examples/loupe/train_loupe.py --exp-dir "checkpoints/$2" --dataset-name real-knee --accelerations 8 --model LOUPE \
        --input_chans 2 --line-constrained 0 --batch-size 16 --noise-type gaussian --loss_type ssim --save-model True \
        --preselect 1 --preselect_num 16 --lr 1e-3 --lr-step-size 10 --lr-gamma 0.5 --resolution 128 128 \
        --random_rotate 0 --device cuda:0 --random_baseline 0 --poisson 0 --spectrum 0 --equispaced 0 --num-epochs "$1"
    python3.8 "$CODE/scripts/seqmri_original/score.py" --run "checkpoints/$2" --data "$KNEE" --out "$EXP_DIR/results/$2.npz"
    echo "=== $2 done $(date -Is)"
}

train_and_score 1 orig_L_s42_up_smoke_local
train_and_score 50 orig_L_s42_up
