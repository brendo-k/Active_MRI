#!/bin/bash
# Regenerates every result file in this folder. Needs: the six T/An checkpoints (scripts/launch/hpc/
# multistep_adaptivity__mask_turning_value/train.sbatch; RUNS), the nine F/Fb/L checkpoints of the parked replication
# (PARKED), the emulated single-coil set (scripts/seqmri_paper/build_esc_knee.py; ESC) and one GPU. results/strata_test.csv
# is copied from reports/multistep_adaptivity__seqmri_paper_replication/results/ (scripts/seqmri_paper/knee_strata.py).
# The scores here ran on CoreHPC (jobs.txt). Delete results/*.npz, results/*.json, summary/ or figures/ to force a recompute.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPORT=reports/multistep_adaptivity__mask_turning_value
RUNS="${RUNS:-/export/scratch/bkadota/mask_turning_value_sync/runs}"
PARKED="${PARKED:-$HOME/data/seqmri_checkpoints/seqmri_paper_replication}"
ESC="${ESC:-$HOME/data/seqmri_paper_replication/esc}"
PY="${PY:-.venv/bin/python}"
OUT=$REPORT/results

for seed in 42 43 44; do
    for run in $PARKED/L_s${seed}_rot $RUNS/T_s${seed}_rot $RUNS/An_s${seed}_rot; do
        $PY scripts/seqmri_paper/evaluate.py score --run $run --data-root $ESC --out $OUT --name $(basename $run)__test_tilted
    done
    for run in $PARKED/{Fb,F,L}_s${seed}_rot $RUNS/{T,An}_s${seed}_rot; do
        $PY scripts/seqmri_paper/turning.py --run $run --data-root $ESC --out $OUT
    done
    for run in $PARKED/{Fb,F,L}_s${seed}_rot $RUNS/T_s${seed}_rot; do
        $PY scripts/seqmri_paper/turning_costs.py --run $run --data-root $ESC --out $OUT
    done
done
$PY scripts/seqmri_paper/summarize_turning.py --results $OUT --strata $OUT/strata_test.csv --out $REPORT/summary
$PY scripts/seqmri_paper/summarize_turning_costs.py --results $OUT --strata $OUT/strata_test.csv --out $REPORT/summary
$PY scripts/seqmri_paper/figures_turning.py --runs $RUNS --parked-runs $PARKED --data-root $ESC --results $OUT --summary $REPORT/summary --out $REPORT/figures
