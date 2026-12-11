#!/usr/bin/env bash
# Regenerates every result in this folder. CPU only (24 workers, ~25 min for the image census).
# Delete image_metrics.csv to recompute the image statistics; the rest is recomputed every run.
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
[ -f reports/flair_dataset_census/image_metrics.csv ] || \
python scripts/data/flair_image_census.py --out reports/flair_dataset_census/image_metrics.csv --workers 24
python reports/flair_dataset_census/analysis.py
python reports/flair_dataset_census/render_examples.py
