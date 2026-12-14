#!/bin/bash
#SBATCH --job-name=t1_headers
#SBATCH --partition=cpu
#SBATCH --account=hpc_core
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
source /mnt/software/ohpc/pub/miniforge3/25.11.0/etc/profile.d/conda.sh
conda activate dl
data=~/scratch/data/fastmri/brain/data
python code/scripts/data/fastmri_header_census.py --out census_t1.json \
    "$data/multicoil_train/file_brain_AXT1*.h5" "$data/multicoil_val/file_brain_AXT1*.h5"
python -c "import SimpleITK, scipy, torch, h5py, pandas; print('deps ok', SimpleITK.Version())"
cd code/scripts/data && python -c "import image_census; print('import ok')"
