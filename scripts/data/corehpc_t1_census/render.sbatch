#!/bin/bash
#SBATCH --job-name=t1_render
#SBATCH --partition=cpu
#SBATCH --account=hpc_core
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
source /mnt/software/ohpc/pub/miniforge3/25.11.0/etc/profile.d/conda.sh
conda activate dl
root=$PWD
for cls in T1 T1PRE T1POST; do
  "$root/venv/bin/python" - "$cls" <<'PY'
import glob, sys, pandas as pd
cls = sys.argv[1]
parts = sorted(glob.glob(f'results/{cls}_image_metrics_*.csv'))
frame = pd.concat([pd.read_csv(p) for p in parts]).sort_values('file')
frame.to_csv(f'{cls}_image_metrics.csv', index=False)
print(cls, len(parts), 'shards', len(frame), 'volumes')
PY
  "$root/venv/bin/python" code/reports/contrast_dataset_census/render_examples.py --cls "$cls" \
      --metrics "$root/${cls}_image_metrics.csv" --rows "$root/rows_${cls}.csv" \
      --root ~/scratch/data/fastmri/brain/data --sif "$root/synthstrip.sif" --out "$root/figures/examples_${cls}.png"
done
