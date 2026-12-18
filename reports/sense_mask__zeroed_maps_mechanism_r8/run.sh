#!/bin/bash
# Regenerates every result and figure of reports/sense_mask__zeroed_maps_mechanism_r8 from the six region-loss runs of
# sense_mask__loss_region_r8 (checkpoints/null_region_s4*, pre_region_s4*) and the val images its scorer saved
# (/export/scratch/bkadota/sense_mask__loss_region_r8/scores, /export/scratch/bkadota/sense_mask__support_maps_loupe_r8/scores).
# Needs GPU 0 (about 15 GB per job) and the local v1 data. Each script overwrites its results/ files; delete results/ and
# figures/ to force a full recompute. Run from the repo root with the dl env active.
set -euo pipefail
cd "$(dirname "$0")/../.."
export HDF5_USE_FILE_LOCKING=FALSE
python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/decompose.py
CUDA_VISIBLE_DEVICES=0 python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/maps_probes.py --device cuda:0 --seed 42
CUDA_VISIBLE_DEVICES=0 python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/maps_probes.py --device cuda:0 --seed 43
CUDA_VISIBLE_DEVICES=0 python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/maps_probes.py --device cuda:0 --seed 44
CUDA_VISIBLE_DEVICES=0 python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/map_seeds.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/coil_state.py --device cuda:0 --seed 42
CUDA_VISIBLE_DEVICES=0 python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/coil_state.py --device cuda:0 --seed 43
CUDA_VISIBLE_DEVICES=0 python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/coil_state.py --device cuda:0 --seed 44
CUDA_VISIBLE_DEVICES=0 python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/cg_sense.py --device cuda:0 --seed 42
python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/output.py
python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/offset.py
python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/dc_weights.py
python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/probes_table.py
python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/figures.py
