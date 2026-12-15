#!/usr/bin/env bash
# E1 scoring passes (proposal.md "Arms"), one after another on one GPU. Usage: bash run_e1.sh [GPU]
set -euo pipefail
cd "$(dirname "$0")"
GPU="${1:-0}"
PY=/export/scratch/bkadota/envs/dl/bin/python
SNAPSHOT=/home/bkadota/code/active_mri/SeqMRI-worktrees/phase_fov_geometry__run-3ed462c
RUNS=/export/scratch/bkadota/multistep_adaptivity__phase_fov_geometry/runs
OUT=../scores
mkdir -p "$OUT/logs"
score() {
    local run="$1" map="$2"; shift 2
    local name="${run}__${map}"
    if [[ -f "$OUT/$name.json" && -f "$OUT/${name}__side.npz" ]]; then echo "skip $name"; return; fi
    echo "start $name $(date +%H:%M:%S)"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" score_geometry.py --snapshot "$SNAPSHOT" --geometry geometry.csv --map "$map" \
        --run "$RUNS/$run" --name "$name" --out "$OUT" --draw-seeds "$@" > "$OUT/logs/$name.log" 2>&1
    echo "done  $name $(date +%H:%M:%S)"
}
for map in none phys extent mirror; do
    score L_white_s42 "$map" 1 2 3 4
    score L_blue_s42 "$map" 0
done
score F_white_s42 none 1 2 3 4
score F_blue_s42 none 0
echo "all E1 passes finished"
