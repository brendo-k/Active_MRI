#!/bin/bash
# The loupe_training__seed_spread_r8 validation job (reports/loupe_training__seed_spread_r8/proposal.md). Training jobs
# are submitted with --dependency=afterok on it, so they start only if every check passes:
# - the shipped commit, with a clean tree, and the test suite on the node (CUDA visible);
# - smokes of J_s42, J_s42_p20, C_s42 and F_m42_v42, each 10% of one epoch exactly as train.sbatch runs them; the F
#   smoke freezes the J smoke's mask;
# - the F smoke's mask is the J smoke's, bit for bit, in every condition slot, and both draw the same scorer masks;
# - the CAIPI smoke samples 1/8 of each slice's acquired k-space;
# - SSIM at least 0.3 on the full-data smokes (a bug catcher after 10% of an epoch, not a quality bar);
# - every smoke recorded the shipped commit.
# Submit from $EXP_DIR (~/scratch/loupe_training__seed_spread_r8):
#
#   sbatch --gres=gpu:nvidia_rtx_pro_6000:1 --export=ALL,GPU_NAME='RTX PRO 6000',EXPECTED_COMMIT=<shipped hash> \
#       code/scripts/launch/hpc/loupe_training__seed_spread_r8/validate.sbatch
#
#SBATCH --job-name=seed_spread_validate
#SBATCH --partition=gpu
#SBATCH --account=hpc_core
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96GB
#SBATCH --time=03:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -uo pipefail
TOPIC=loupe_training__seed_spread_r8
source "${EXP_DIR:-$HOME/scratch/$TOPIC}/code/scripts/launch/hpc/$TOPIC/common.sh"
: "${EXPECTED_COMMIT:?submit with --export=ALL,GPU_NAME=<card>,EXPECTED_COMMIT=<hash>}"
start_job
OUT="$EXP_DIR/validate/${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
CHECKS=()
declare -A RESULT

check() {
    local name="$1"
    shift
    if "$@" > "$OUT/$name.log" 2>&1; then RESULT[$name]=pass; else RESULT[$name]=FAIL; fi
    CHECKS+=("$name")
    echo "$(date +%H:%M:%S) $name: ${RESULT[$name]}"
}

shipped_commit() {
    git rev-parse HEAD
    [[ "$(git rev-parse HEAD)" == "$EXPECTED_COMMIT" && -z "$(git status --porcelain --untracked-files=no)" ]]
}

smoke() {
    (JOINT_RUNS_DIR="$OUT" && arm_args "$1" && python train.py "${RECIPE[@]}" "${ARM_ARGS[@]}" "output.out_dir=$OUT/$1" \
        training.num_epochs=1 training.limit_batches=0.1 datasets.val_limit_volumes=0.05)
}

checks() {
    python scripts/diagnostics/seed_spread_r8_checks.py "$@"
}

check commit shipped_commit
if [[ "${SKIP_TESTS:-0}" != 1 ]]; then
    check tests python -m pytest -q tests
fi
for arm in J_s42 J_s42_p20 C_s42 F_m42_v42; do
    check "smoke_$arm" smoke "$arm"
done
check frozen checks frozen --run "$OUT/F_m42_v42" --source "$OUT/J_s42"
check same_draws checks same-draws --runs "$OUT/J_s42" "$OUT/F_m42_v42"
check caipi_fraction checks caipi-fraction --run "$OUT/C_s42"
check ssim checks ssim --floor 0.3 --runs "$OUT/J_s42" "$OUT/C_s42" "$OUT/F_m42_v42"
check run_info checks run-info --commit "$EXPECTED_COMMIT" --runs "$OUT/J_s42" "$OUT/J_s42_p20" "$OUT/C_s42" \
    "$OUT/F_m42_v42"

echo
failed=0
for name in "${CHECKS[@]}"; do
    printf '  %-24s %s\n' "$name" "${RESULT[$name]}"
    [[ "${RESULT[$name]}" == pass ]] || failed=1
done
echo "logs: $OUT"
exit "$failed"
