#!/bin/bash
# Regenerates results/, summary/ and figures/ from the two trained runs. Training itself:
#   GPU=2 bash scripts/launch/local/multistep_adaptivity__seqmri_original_code_check/train.sh   (about 3 h, RTX A6000)
# which also writes $EXP_DIR/results/orig_L_s42_up.npz, the authors' own tester's per-slice scores.
# Needs one GPU, $EXP_DIR (env/, orig/ at cf503ae, runs/), the port's checkpoint L_s42_up and the emulated single-coil set.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPORT=reports/multistep_adaptivity__seqmri_original_code_check
EXP_DIR="${EXP_DIR:-/export/scratch/bkadota/seqmri_original_code_check}"
PORT_RUN="${PORT_RUN:-$HOME/data/seqmri_checkpoints/seqmri_paper_replication/L_s42_up}"
ESC="${ESC:-$HOME/data/seqmri_paper_replication/esc}"
PORT="$EXP_DIR/port_32523e2"  # the port's code and stored scores, exactly as in the parked replication
PY=.venv/bin/python
mkdir -p "$PORT" $REPORT/results
git archive 32523e2 activemri scripts/seqmri_paper reports/multistep_adaptivity__seqmri_paper_replication/results | tar -x -C "$PORT"

cp "$EXP_DIR/results/orig_L_s42_up.npz" $REPORT/results/
"$EXP_DIR/env/bin/python3.8" scripts/seqmri_original/curves.py --run "$EXP_DIR/runs/orig_L_s42_up" --out $REPORT/results/curves.json
$PY scripts/seqmri_original/rescore.py --port "$PORT" --data-root "$ESC" --authors "$EXP_DIR/runs/orig_L_s42_up/best_model.pt" --ours "$PORT_RUN/best_model.pt" --out $REPORT/results/rescore.npz
$PY scripts/seqmri_original/summarize.py --port "$PORT" --port-run "$PORT_RUN" --report $REPORT
