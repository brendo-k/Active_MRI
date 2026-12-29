#!/bin/bash
# Write the emulated knee set as h5 files for the original loader. Submit from $EXP_DIR.
#SBATCH --job-name=spc_data
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64GB
#SBATCH --time=4:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
source "${EXP_DIR:-$HOME/scratch/multistep_adaptivity__seqmri_original_code_check}/code/scripts/launch/hpc/multistep_adaptivity__seqmri_original_code_check/common.sh"
start_job dl
python "$EXP_DIR/code/scripts/seqmri_original/write_h5.py" --esc-root "$ESC_ROOT" --out "$KNEE"
echo "done $(date -Is)"
