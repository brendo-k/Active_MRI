# T1 image census on CoreHPC (CPU jobs)

The brain T1 series (AXT1, AXT1PRE, AXT1POST) exist only on CoreHPC. From an experiment folder there holding `code/`
(a snapshot of `activemri/`, `scripts/_path.py`, `scripts/data/{image_census,flair_image_census,fastmri_header_census}.py`
and `reports/contrast_dataset_census/render_examples.py`) and `venv/` (`python -m venv --system-site-packages venv;
venv/bin/pip install SimpleITK` on top of the `dl` env, which lacks SimpleITK) and `synthstrip.sif` (the SynthStrip
apptainer image, `apptainer pull synthstrip.sif docker://freesurfer/synthstrip:latest`; brain masks):

1. `sbatch headers.sbatch` -> `census_t1.json` (header census of every AXT1* file, train + val)
2. `python make_rows.py census_t1.json .` -> `rows_T1.csv`, `rows_T1PRE.csv`, `rows_T1POST.csv`
3. `sbatch --array=0-10 --export=ALL,CLS=T1 image.sbatch` (T1PRE 0-10, T1POST 0-39) -> `results/<CLS>_image_metrics_<i>.csv`
4. `sbatch render.sbatch` -> merged `<CLS>_image_metrics.csv` and `figures/examples_<CLS>.png`

2026-12-11 run: `~/scratch/t1_dataset_census`, jobs 3583310 (headers), 3583410-12 (image), 3583853 (render).
2026-12-11 first run (deep-region brain statistics, superseded): jobs 3584472-75.
2026-12-18 SynthStrip run (the reported one): pilot 3767730 (2 volumes per scanner per series), image 3768200 (T1),
3768201 (T1PRE), 3768202 (T1POST), render 3778090.
