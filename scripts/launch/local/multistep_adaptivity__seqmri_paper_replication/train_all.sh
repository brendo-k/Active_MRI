#!/bin/bash
# The 11 replication runs on the lab server (moved from CoreHPC 2026-12-18; the gpu queue had not started them).
# Usage: bash train_all.sh            starts every run whose train.log does not end in "done", packed over $GPUS
# Each run: <RUNS_DIR>/<arm>_s<seed>_<rot|up>/, log train.log beside it; crashed runs are moved aside and rerun in full.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
ESC_ROOT="${ESC_ROOT:-$HOME/data/seqmri_paper_replication/esc}"
RUNS_DIR="${RUNS_DIR:-$HOME/data/seqmri_checkpoints/seqmri_paper_replication}"
read -r -a GPUS <<< "${GPUS:-1 2 3}"
RUNS=(F:42:1 Fb:42:1 L:42:1 L:42:0 F:42:0 F:43:1 Fb:43:1 L:43:1 F:44:1 Fb:44:1 L:44:1)
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
mkdir -p "$RUNS_DIR"
i=0
for spec in "${RUNS[@]}"; do
    IFS=: read -r arm seed rot <<< "$spec"
    name="${arm}_s${seed}_$([[ "$rot" == 1 ]] && echo rot || echo up)"
    out="$RUNS_DIR/$name"
    if [[ -e "$out/train.log" ]] && tail -1 "$out/train.log" | grep -q '^done'; then echo "skip $name (finished)"; continue; fi
    if [[ -e "$out" ]]; then mv "$out" "$out.crashed-$(date +%Y%m%d-%H%M%S)"; echo "moved aside unfinished $name"; fi
    gpu="${GPUS[$((i % ${#GPUS[@]}))]}"; i=$((i + 1))
    rot_flag=(); [[ "$rot" == 1 ]] && rot_flag=(--rotate)
    mkdir -p "$out"
    CUDA_VISIBLE_DEVICES="$gpu" nohup bash -c '"$@" && echo "done $(date -Is)"' _ \
        .venv/bin/python scripts/seqmri_paper/train.py --arm "$arm" --seed "$seed" "${rot_flag[@]}" \
        --data-root "$ESC_ROOT" --out "$out" --workers 6 > "$out/train.log" 2>&1 &
    echo "started $name on GPU $gpu pid $!"
done
