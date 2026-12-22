#!/bin/bash
# Regenerates every result file in this folder. Needs: the 11 checkpoints under checkpoints/seqmri_paper_replication/
# (trained by scripts/launch/local/multistep_adaptivity__seqmri_paper_replication/train_all.sh), the emulated
# single-coil set (scripts/seqmri_paper/build_esc_knee.py; here ~/data/seqmri_paper_replication/esc), raw fastMRI
# multicoil knee headers for the strata, the FLAIR LOUPE checkpoint L_1_s42_fscr1_tF, and one GPU.
# Delete results/, summary/, figures/ or flair_ceiling/ to force a recompute of that part.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPORT=reports/multistep_adaptivity__seqmri_paper_replication
RUNS="${RUNS:-$HOME/data/seqmri_checkpoints/seqmri_paper_replication}"
ESC="${ESC:-$HOME/data/seqmri_paper_replication/esc}"
KNEE_ROOT="${KNEE_ROOT:-$HOME/scratch/data/fastmri/knee/data}"
FLAIR_RUN="${FLAIR_RUN:-/export/scratch/bkadota/seqmri_rotation15_sync/runs_local/L_1_s42_fscr1_tF}"
PY=.venv/bin/python
OUT=$REPORT/results

for run in F_s42_rot F_s43_rot F_s44_rot Fb_s42_rot Fb_s43_rot Fb_s44_rot L_s42_rot L_s43_rot L_s44_rot; do
    $PY scripts/seqmri_paper/evaluate.py score --run $RUNS/$run --data-root $ESC --out $OUT --name ${run}__test_tilted --angles paper
    $PY scripts/seqmri_paper/evaluate.py probe --run $RUNS/$run --data-root $ESC --out $OUT --name ${run}__probe
done
for run in F_s42_rot F_s43_rot F_s44_rot Fb_s42_rot Fb_s43_rot Fb_s44_rot; do
    $PY scripts/seqmri_paper/evaluate.py probe --thresholds fixed --run $RUNS/$run --data-root $ESC --out $OUT --name ${run}__probe_fixedu
done
for run in F_s42_up L_s42_up; do
    $PY scripts/seqmri_paper/evaluate.py score --run $RUNS/$run --data-root $ESC --out $OUT --name ${run}__test_upright --angles 0
    $PY scripts/seqmri_paper/evaluate.py score --run $RUNS/$run --data-root $ESC --out $OUT --name ${run}__test_tilted --angles paper
done
$PY scripts/seqmri_paper/evaluate.py ceiling --run $RUNS/L_s42_up --data-root $ESC --out $OUT --name L_s42_up__ceiling
# strata: ran as a CPU job on CoreHPC (job 3925873), where the raw knee files live
$PY scripts/seqmri_paper/knee_strata.py --knee-root $KNEE_ROOT --split test --out $OUT/strata_test.csv
$PY scripts/seqmri_paper/flair_ceiling.py --run $FLAIR_RUN --name L_fscr1 --out $REPORT/flair_ceiling --workers 6 > $REPORT/flair_ceiling/L_fscr1.log 2>&1
$PY scripts/seqmri_paper/summarize.py --results $OUT --strata $OUT/strata_test.csv --out $REPORT/summary
$PY scripts/seqmri_paper/figures.py --runs $RUNS --data-root $ESC --results $OUT --summary $REPORT/summary/summary.json --out $REPORT/figures
