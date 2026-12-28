#!/bin/bash
# Checks on a CoreHPC CPU node before any loupe_training__spacing_width_r8 training is submitted; the job fails if one does:
# - a clean checkout of the run state (start_job);
# - all 112 volumes are byte for byte Yippee's ($EXP_DIR/reference/volumes.md5);
# - the draw, sampler, loss-region and launcher tests with this machine's Python and torch;
# - settings, slices, kernels and one scored batch against greedy_blue, the 1.5 px runs trained on Yippee
#   (reports/loupe_training__spacing_width_r8/analysis/preflight.py, which writes $EXP_DIR/preflight.json).
# Submit from $EXP_DIR (~/scratch/loupe_training__spacing_width_r8):
#
#   sbatch --export=ALL,EXPECTED_COMMIT=<run-state hash> code/scripts/launch/hpc/loupe_training__spacing_width_r8/check.sbatch
#
#SBATCH --job-name=spacing_width_check
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=96GB
#SBATCH --time=01:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
source "${EXP_DIR:-$HOME/scratch/loupe_training__spacing_width_r8}/code/scripts/launch/hpc/loupe_training__spacing_width_r8/common.sh"
start_job
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
(cd "$HOME/scratch/data/fastmri" \
    && xargs -d '\n' -P 16 -n 7 sh -c 'printf "%s\n" "$@" | md5sum -c --quiet' sh < "$EXP_DIR/reference/volumes.md5")
echo "$(wc -l < "$EXP_DIR/reference/volumes.md5") volumes are byte for byte the same"
python -B -m pytest -q -p no:cacheprovider tests/test_kernel_halftone.py tests/test_spacing_width_launch.py \
    tests/test_multistep_sampling.py tests/test_selection_rules.py tests/test_loss_region.py tests/test_limit_volumes.py
python -B "reports/$TOPIC/analysis/preflight.py" --exp-dir "$EXP_DIR" --reference "$EXP_DIR/reference"
echo "all checks passed"
