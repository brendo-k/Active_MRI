#!/bin/bash
# Build the emulated single-coil knee set (scripts/seqmri_paper/build_esc_knee.py) for train, val and test.
# Submit from $EXP_DIR:  sbatch code/scripts/launch/hpc/multistep_adaptivity__seqmri_paper_replication/build_esc.sbatch
#SBATCH --job-name=esc_build
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=160GB
#SBATCH --time=12:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
TOPIC=multistep_adaptivity__seqmri_paper_replication
source "${EXP_DIR:-$HOME/scratch/$TOPIC}/code/scripts/launch/hpc/$TOPIC/common.sh"
start_job
for split in val test train; do
    python scripts/seqmri_paper/build_esc_knee.py build --source-root "$KNEE_ROOT" --out "$ESC_ROOT" --split "$split" --workers 30
done
python scripts/seqmri_paper/build_esc_knee.py summarise --out "$ESC_ROOT"
python scripts/seqmri_paper/build_esc_knee.py check-rotation --source-root "$KNEE_ROOT" --split val --files 5
echo "done $(date -Is)"
