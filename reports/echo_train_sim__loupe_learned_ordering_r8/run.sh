#!/usr/bin/env bash
# Regenerates every result file in reports/echo_train_sim__loupe_learned_ordering_r8 from the nine trained runs in
# $EXP_DIR/runs (train them with scripts/launch/local/echo_train_sim__loupe_learned_ordering_r8.sh train <GPU> <ARM>...)
# and the parent experiment's echo-off U runs ($PARENT_RUNS, reports/echo_train_sim__loupe_echo_aware_r8/).
# Scoring needs a GPU (~40 min per seed on an A6000); the centre-echo readout runs on CPU (~1 h).
# To force a recompute delete $EXP_DIR/scores and $EXP_DIR/cross, and here scores/, cross/, centre_echo.*, summary.json,
# curves.json, recons_s*.json and figures/.
set -euo pipefail
cd "$(dirname "$0")/../.."
EXP_DIR="${EXP_DIR:-/export/scratch/bkadota/echo_train_sim__loupe_learned_ordering_r8}"
REPORT=reports/echo_train_sim__loupe_learned_ordering_r8

scripts/launch/local/echo_train_sim__loupe_learned_ordering_r8.sh score 0 42 43 44
mkdir -p $REPORT/scores && cp "$EXP_DIR"/scores/{E_lin,E_pin,G,U}_s4[234]*.{json,npz} $REPORT/scores/
scripts/launch/local/echo_train_sim__loupe_learned_ordering_r8.sh cross 0 42 43 44
mkdir -p $REPORT/cross && cp "$EXP_DIR"/cross/*__via__*.{json,npz} "$EXP_DIR"/cross/etlo_cross_s4[234]_summary.json $REPORT/cross/
.venv/bin/python scripts/eval/echo_train_sim__loupe_learned_ordering_r8_centre_echo.py --runs "$EXP_DIR/runs" --report $REPORT --device cpu
.venv/bin/python scripts/eval/echo_train_sim__loupe_learned_ordering_r8_summary.py --runs "$EXP_DIR/runs" --scores $REPORT/scores --cross $REPORT/cross --report $REPORT
.venv/bin/python scripts/plots/echo_train_sim__loupe_learned_ordering_r8_curves.py --runs "$EXP_DIR/runs" --report $REPORT
for seed in 42 43 44; do CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/plots/echo_train_sim__loupe_learned_ordering_r8_recons.py --runs "$EXP_DIR/runs" --scores $REPORT/scores --report $REPORT --seed $seed; done
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/plots/echo_train_sim__loupe_learned_ordering_r8_ordering.py --runs "$EXP_DIR/runs" --out $REPORT/figures/ordering_s42.png --seed 42 --index 23 --device cuda
