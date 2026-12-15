#!/bin/bash
# The route census on CoreHPC's copy of every tier F train, val and test FLAIR file (CPU only): the extent route must
# agree with the manifest's acq_lines / readout on every file. Submit from $EXP_DIR:
#
#   sbatch code/scripts/launch/hpc/multistep_adaptivity__extent_routed_loupe/census.sbatch
#
#SBATCH --job-name=erl_census
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=0-04:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -eo pipefail
EXP_DIR="${EXP_DIR:-$HOME/scratch/multistep_adaptivity__extent_routed_loupe}"
export OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE
source /mnt/software/ohpc/pub/miniforge3/25.11.0/etc/profile.d/conda.sh
conda activate dl
cd "$EXP_DIR/code"
echo "host=$(hostname) commit=$(git rev-parse HEAD)"
python reports/multistep_adaptivity__extent_routed_loupe/analysis/route_census.py --tier F \
    --data-root 'hpc="~/scratch/data/fastmri/{anatomy}/data"' --out "$EXP_DIR/census/route_census_tierF"
