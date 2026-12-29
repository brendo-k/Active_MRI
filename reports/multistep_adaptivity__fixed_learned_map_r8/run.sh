#!/bin/bash
# Regenerates every result file in this folder from the 15 fine-tuned networks (RUNS) and their four starting networks
# (STARTS, trained on CoreHPC; their .hydra/config.yaml must point to the local data folders). Needs one GPU with 48 GB,
# about 1.5 h. Delete scores/ (but keep scores/narrow_draw/, copied from exp/multistep_adaptivity__greedy_draw_seqmri_r8 @ cbcda97),
# *.json, *.npz, contrasts_dev.*, epochs.*, parts.*, draw_comparison.* or figures/ to force a recompute.
# The networks themselves come from
#   scripts/launch/local/multistep_adaptivity__fixed_learned_map_r8/run_queue.sh <gpu> <runs>   (about 12 GPU-hours)
set -euo pipefail
cd "$(dirname "$0")/../.."
REPORT=reports/multistep_adaptivity__fixed_learned_map_r8
RUNS="${RUNS:-/export/scratch/bkadota/multistep_adaptivity__fixed_learned_map_r8/runs}"
STARTS="${STARTS:-/export/scratch/bkadota/sdd_sync}"  # the analysis scripts read this path too
EXAMPLES="${EXAMPLES:-/export/scratch/bkadota/multistep_adaptivity__fixed_learned_map_r8/masks_examples.npz}"  # example slices for the figures, 15 MB
PY="${PY:-.venv/bin/python}"

$PY reports/multistep_adaptivity__fixed_learned_map_r8/analysis/start_check.py
for run in L_{shifted,fixed,learned}_s4{2,3,4} F_{shifted,fixed,learned}_r{1,2}; do
    [ -e $REPORT/scores/$run.npz ] || $PY scripts/eval/eval_multistep_adaptivity.py score --run "$RUNS/$run" --name $run --out $REPORT/scores --draw-seeds 0 --no-swap --no-sensitivity
done
$PY reports/multistep_adaptivity__fixed_learned_map_r8/analysis/summarise.py --scores $REPORT/scores --starts "$STARTS/scores" --out $REPORT/contrasts_dev
$PY reports/multistep_adaptivity__fixed_learned_map_r8/analysis/epochs.py --runs "$RUNS" --out $REPORT/epochs

for repeat in L:s42 L:s43 L:s44 F:r1 F:r2; do
    pairs=()
    for version in shifted fixed learned; do
        name=${repeat%:*}_${version}_${repeat#*:}
        pairs+=(--masks "$name=$RUNS/$name" --decoders "$name=$RUNS/$name")
    done
    $PY scripts/eval/eval_multistep_adaptivity.py cross "${pairs[@]}" --name cross_${repeat/:/_} --out $REPORT/scores/cross --reference $REPORT/scores --draw-seeds 0 --no-swap
done
for run in L_shifted_s4{2,3,4} F_shifted_r{1,2}; do
    $PY reports/multistep_adaptivity__fixed_learned_map_r8/analysis/better_draw.py --run "$RUNS/$run" --name $run --out $REPORT/scores/better_draw
done
$PY reports/multistep_adaptivity__fixed_learned_map_r8/analysis/parts.py --scores $REPORT/scores --out $REPORT/parts
$PY reports/multistep_adaptivity__fixed_learned_map_r8/analysis/draw_comparison.py --scores $REPORT/scores --out $REPORT/draw_comparison

$PY reports/multistep_adaptivity__fixed_learned_map_r8/analysis/value_by_state.py
$PY reports/multistep_adaptivity__fixed_learned_map_r8/analysis/gradient_check.py --sampler LOUPE --cases shifted fixed exact missing10 missing25 local10
$PY reports/multistep_adaptivity__fixed_learned_map_r8/analysis/gradient_check.py --sampler SeqMRI --cases missing10 local10
$PY reports/multistep_adaptivity__fixed_learned_map_r8/analysis/masks.py --runs "$RUNS" --out $REPORT/masks --examples "$EXAMPLES"
$PY reports/multistep_adaptivity__fixed_learned_map_r8/analysis/figures.py --runs "$RUNS" --examples "$EXAMPLES"
