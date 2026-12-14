#!/bin/bash
# sbatch --array=0-19 --export=CLS=T1POST image.sbatch   (rows_<CLS>.csv from make_rows.py)
#SBATCH --job-name=t1_image
#SBATCH --partition=cpu
#SBATCH --account=hpc_core
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.log
set -euo pipefail
source /mnt/software/ohpc/pub/miniforge3/25.11.0/etc/profile.d/conda.sh
conda activate dl
export OMP_NUM_THREADS=1
root=$PWD
cd code/scripts/data
"$root/venv/bin/python" image_census.py --cls "$CLS" --rows "$root/rows_${CLS}.csv" --root ~/scratch/data/fastmri/brain/data \
    --workers 4 --sif "$root/synthstrip.sif" --shard "${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}" \
    --out "$root/results/${CLS}_image_metrics_${SLURM_ARRAY_TASK_ID}.csv"
