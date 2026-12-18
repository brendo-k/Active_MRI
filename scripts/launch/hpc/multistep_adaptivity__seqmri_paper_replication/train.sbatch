#!/bin/bash
# One arm of the replication. Submit from $EXP_DIR:
#   sbatch --export=ALL,ARM=F,SEED=42,ROT=1 code/scripts/launch/hpc/multistep_adaptivity__seqmri_paper_replication/train.sbatch
# ARM in L, F, Fb (scripts/seqmri_paper/train.py); ROT=1 trains on ±15° tilted slices, ROT=0 upright.
#SBATCH --job-name=spr
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
TOPIC=multistep_adaptivity__seqmri_paper_replication
source "${EXP_DIR:-$HOME/scratch/$TOPIC}/code/scripts/launch/hpc/$TOPIC/common.sh"
: "${ARM:?submit with --export=ALL,ARM=<L|F|Fb>,SEED=<seed>,ROT=<0|1>}"
: "${SEED:?}" "${ROT:?}"
start_job
NAME="${ARM}_s${SEED}_$([[ "$ROT" == 1 ]] && echo rot || echo up)"
RUN_DIR="$RUNS_DIR/$NAME"
if [[ -e "$RUN_DIR/model.pt" ]]; then
    echo "$RUN_DIR already holds a run; move it aside to rerun (crashed runs are rerun in full)" >&2
    exit 1
fi
ROT_FLAG=()
[[ "$ROT" == 1 ]] && ROT_FLAG=(--rotate)
python scripts/seqmri_paper/train.py --arm "$ARM" --seed "$SEED" "${ROT_FLAG[@]}" --data-root "$ESC_ROOT" \
    --out "$RUN_DIR" --workers 10
echo "done $(date -Is)"
