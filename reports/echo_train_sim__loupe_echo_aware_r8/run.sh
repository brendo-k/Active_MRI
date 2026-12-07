#!/usr/bin/env bash
# Regenerates every result file in reports/echo_train_sim__loupe_echo_aware_r8 from the six trained runs in
# $EXP_DIR/runs (train them with scripts/launch/local/echo_train_sim__loupe_echo_aware_r8.sh train <GPU> <ARM>...).
# Scoring needs a GPU (~25 min per seed on an A6000). To force a recompute delete $EXP_DIR/scores (scores),
# $EXP_DIR/cross (cross-decodes), scores/ and cross/ here (copies), cross.json, summary.json, curves.json, recons_s42.json and figures/.
set -euo pipefail
cd "$(dirname "$0")/../.."
EXP_DIR="${EXP_DIR:-/export/scratch/bkadota/echo_train_sim__loupe_echo_aware_r8}"
REPORT=reports/echo_train_sim__loupe_echo_aware_r8

scripts/launch/local/echo_train_sim__loupe_echo_aware_r8.sh score 0 42 43 44
mkdir -p $REPORT/scores && cp "$EXP_DIR"/scores/{E,U}_s4[234]*.{json,npz} $REPORT/scores/
scripts/launch/local/echo_train_sim__loupe_echo_aware_r8.sh cross 0 42 43 44
mkdir -p $REPORT/cross && cp "$EXP_DIR"/cross/*__via__*.{json,npz} "$EXP_DIR"/cross/etla_cross_s4[234]_summary.json $REPORT/cross/
.venv/bin/python scripts/eval/echo_train_sim__loupe_echo_aware_r8_summary.py --runs "$EXP_DIR/runs" --scores $REPORT/scores --report $REPORT
.venv/bin/python scripts/plots/echo_train_sim__loupe_echo_aware_r8_curves.py --runs "$EXP_DIR/runs" --report $REPORT
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/plots/echo_train_sim__loupe_echo_aware_r8_recons.py --runs "$EXP_DIR/runs" --scores $REPORT/scores --report $REPORT --seed 42
.venv/bin/python scripts/eval/echo_train_sim__loupe_echo_aware_r8_tissue.py --runs "$EXP_DIR/runs" --scores $REPORT/scores --report $REPORT
.venv/bin/python scripts/eval/echo_train_sim__loupe_echo_aware_r8_cross_summary.py --cross $REPORT/cross --report $REPORT
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/plots/echo_train_sim__loupe_echo_aware_r8_ordering.py --runs "$EXP_DIR/runs" --scores $REPORT/scores --out $REPORT/figures/ordering_s42.png --seed 42 --index 23
