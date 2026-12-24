#!/usr/bin/env bash
# Regenerates every result in this folder. CPU only.
# T2 / PD / PDFS image censuses run here on the local fastMRI v1 volumes (32 workers; T2 ~15 min with SynthStrip,
# knee ~10 min each). Brain needs apptainer and /export/scratch/bkadota/tools/synthstrip/synthstrip.sif;
# delete results/<cls>_image_metrics.csv to recompute one.
# T1 / T1PRE / T1POST run as CPU jobs on CoreHPC (scripts/data/corehpc_t1_census/README.md: headers.sbatch,
# make_rows.py, image.sbatch, render.sbatch); results/census_t1.json.gz, results/T1*_image_metrics.csv,
# results/corehpc_logs/ and figures/examples_T1*.png are copied back from there.
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
[ -f reports/contrast_dataset_census/results/T2_image_metrics.csv ] || \
python scripts/data/image_census.py --cls T2 --workers 32 --out reports/contrast_dataset_census/results/T2_image_metrics.csv
[ -f reports/contrast_dataset_census/results/PD_image_metrics.csv ] || \
python scripts/data/image_census.py --cls PD --workers 32 --out reports/contrast_dataset_census/results/PD_image_metrics.csv
[ -f reports/contrast_dataset_census/results/PDFS_image_metrics.csv ] || \
python scripts/data/image_census.py --cls PDFS --workers 32 --out reports/contrast_dataset_census/results/PDFS_image_metrics.csv
python reports/contrast_dataset_census/analysis.py
python reports/contrast_dataset_census/render_examples.py --cls T2 --metrics reports/contrast_dataset_census/results/T2_image_metrics.csv
python reports/contrast_dataset_census/render_examples.py --cls PD --metrics reports/contrast_dataset_census/results/PD_image_metrics.csv
python reports/contrast_dataset_census/render_examples.py --cls PDFS --metrics reports/contrast_dataset_census/results/PDFS_image_metrics.csv
