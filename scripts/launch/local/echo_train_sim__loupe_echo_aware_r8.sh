#!/usr/bin/env bash
# echo_train_sim__loupe_echo_aware_r8 (reports/echo_train_sim__loupe_echo_aware_r8/proposal.md): one-step LOUPE + VarNet
# on local tier S FLAIR, trained without (U_s<seed>, unaware) or with (E_s<seed>, aware) the option B echo train.
#
#   scripts/launch/local/echo_train_sim__loupe_echo_aware_r8.sh train <GPU> <ARM>...   train the arms one after another
#   scripts/launch/local/echo_train_sim__loupe_echo_aware_r8.sh score <GPU> <SEED>...  score E_s, U_s in E_s's echo world,
#                                                                                       and U_s in its own (echo off)
#   scripts/launch/local/echo_train_sim__loupe_echo_aware_r8.sh cross <GPU> <SEED>...  decode E_s's and U_s's masks with
#                                                                                       both VarNets in E_s's echo world
#   SMOKE=1 ... train 0 U_s42 E_s42   one short epoch on 5% of the volumes, no wandb, into $EXP_DIR/smoke
set -euo pipefail
cd "$(dirname "$0")/../../.."

EXP_DIR="${EXP_DIR:-/export/scratch/bkadota/echo_train_sim__loupe_echo_aware_r8}"
RUNS_DIR="$EXP_DIR/runs"
SCORES_DIR="$EXP_DIR/scores"
CROSS_DIR="$EXP_DIR/cross"
PYTHON=.venv/bin/python
export OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE

RECIPE=(--model loupe --recon varnet --dataset fastmri_local_v1_flair --acceleration 8 --batch-size 16
        'misc.resolution=[320,320]' sampler.budget_over=acquired training.num_step=1 training.num_epochs=100
        training.lr_step_size=90 recon.num_cascades=6 recon.chans=18 recon.checkpoint_cascades=true
        sampler.preselect_num=10 sampler.anatomy_conditioning=false datasets.val_half=dev
        echo_train.tissue_model=segmented)

arm_args() {
    local arm="$1"
    if [[ ! "$arm" =~ ^(U|E)_s([0-9]+)$ ]]; then
        echo "unknown arm '$arm' (U_s<seed> or E_s<seed>)" >&2
        exit 1
    fi
    local enabled=false
    [[ "${BASH_REMATCH[1]}" == E ]] && enabled=true
    ARM_ARGS=(--seed "${BASH_REMATCH[2]}" "echo_train.enabled=$enabled" "output.run_name=etla_$arm")
    if [[ "${SMOKE:-0}" == 1 ]]; then
        ARM_ARGS+=(training.num_epochs=1 datasets.limit_volumes=0.05)
    fi
}

train() {
    local gpu="$1"; shift
    local runs="$RUNS_DIR"
    if [[ "${SMOKE:-0}" == 1 ]]; then
        runs="$EXP_DIR/smoke"
        export WANDB_MODE=disabled
    fi
    for arm in "$@"; do
        arm_args "$arm"
        local run_dir="$runs/$arm"
        if [[ -e "$run_dir/last_model.pt" && "${SMOKE:-0}" != 1 ]]; then
            echo "$run_dir already holds a run; move it aside to rerun (crashed runs are rerun in full)" >&2
            exit 1
        fi
        echo "$(date -Is) train $arm on GPU $gpu at $(git rev-parse --short HEAD) -> $run_dir"
        CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" train.py "${RECIPE[@]}" "${ARM_ARGS[@]}" "output.out_dir=$run_dir"
    done
}

score() {
    local gpu="$1"; shift
    for seed in "$@"; do
        local aware="$RUNS_DIR/E_s$seed" unaware="$RUNS_DIR/U_s$seed"
        local common=(--out "$SCORES_DIR" --val-half all --workers 8 --figures 2)
        CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" scripts/eval/eval_multistep_adaptivity.py score --run "$aware" \
            --name "E_s$seed" "${common[@]}"
        CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" scripts/eval/eval_multistep_adaptivity.py score --run "$unaware" \
            --name "U_s${seed}_echo" --echo-world "$aware" "${common[@]}"
        CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" scripts/eval/eval_multistep_adaptivity.py score --run "$unaware" \
            --name "U_s${seed}_off" "${common[@]}"
    done
}

cross() {
    local gpu="$1"; shift
    for seed in "$@"; do
        local aware="$RUNS_DIR/E_s$seed" unaware="$RUNS_DIR/U_s$seed"
        CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" scripts/eval/eval_multistep_adaptivity.py cross \
            --masks "E_s$seed=$aware" --masks "U_s${seed}_echo=$unaware" \
            --decoders "E_s$seed=$aware" --decoders "U_s${seed}_echo=$unaware" \
            --echo-world "$aware" --name "etla_cross_s$seed" --out "$CROSS_DIR" --reference "$SCORES_DIR" \
            --val-half all --workers 8 --no-swap
    done
}

command="$1"; shift
case "$command" in
    train | score | cross) "$command" "$@" ;;
    *) echo "usage: $0 train|score|cross <GPU> ..." >&2; exit 1 ;;
esac
