"""Shared names for the sense_mask__loss_region_r8 analysis.

Arms: maps (null = over the whole FOV, pre = zeroed outside the pre_network support) x training loss (whole = L1 over
every pixel, region = L1 only inside the metric mask), seeds 42-44. The whole-loss arms are the runs null_s<seed> and
pre_s<seed> of the parked sense_mask__support_maps_loupe_r8; their scores come from that report's results, made by the
same scorer this report runs on the region arms.
"""
import json
import os
from pathlib import Path

import pandas as pd

REPORT = Path(__file__).resolve().parents[1]
REPO = REPORT.parents[1]
RESULTS = REPORT / 'results'
FIGURES = REPORT / 'figures'
PARKED = REPO / 'reports' / 'sense_mask__support_maps_loupe_r8'
PARKED_RESULTS = PARKED / 'results'
EXP_DIR = Path(os.environ.setdefault('EXP_DIR', '/export/scratch/bkadota/sense_mask__loss_region_r8'))  # the parked scorer reads it at import
PARKED_EXP_DIR = Path('/export/scratch/bkadota/sense_mask__support_maps_loupe_r8')
MANIFEST = REPO / 'configs/datasets/fastmri_local_v1/manifest.csv'

SEEDS = (42, 43, 44)
METHODS = ('null', 'pre')
LOSSES = ('whole', 'region')
PROTOCOLS = ('brain', 'knee-PD', 'knee-PDFS')
ARMS = tuple(f'{method}_{loss}_s{seed}' for seed in SEEDS for loss in LOSSES for method in METHODS)
REGION_ARMS = tuple(arm for arm in ARMS if '_region_' in arm)
LABELS = {'null_whole': 'null maps, whole-image L1 (control)', 'pre_whole': 'pre maps, whole-image L1',
          'null_region': 'null maps, L1 in metric mask', 'pre_region': 'pre maps, L1 in metric mask'}
COLOURS = {'null_whole': '#2b6cb0', 'pre_whole': '#c05621', 'null_region': '#63b3ed', 'pre_region': '#f6ad55'}
WHOLE_WANDB_IDS = {'null_whole_s42': 'o10zrz55', 'null_whole_s43': 'bvo2db2s', 'null_whole_s44': 'w7rejy97',
                   'pre_whole_s42': 'fyjxm9ag', 'pre_whole_s43': 'wb0bhjz4', 'pre_whole_s44': '9lcv80n5'}


def split(arm):
    method, loss, seed = arm.split('_')
    return method, loss, int(seed[1:])


def parked_name(arm):
    method, _, seed = split(arm)
    return f'{method}_s{seed}'


def run_dir(arm):
    _, loss, _ = split(arm)
    return PARKED_EXP_DIR / 'runs' / parked_name(arm) if loss == 'whole' else EXP_DIR / 'runs' / arm


def scores_dir(arm):
    _, loss, _ = split(arm)
    return PARKED_EXP_DIR / 'scores' if loss == 'whole' else EXP_DIR / 'scores'


def result_path(arm, suffix):
    """results/<arm><suffix> of the report that scored the arm, e.g. suffix '_slices.json'."""
    _, loss, _ = split(arm)
    return PARKED_RESULTS / f'{parked_name(arm)}{suffix}' if loss == 'whole' else RESULTS / f'{arm}{suffix}'


def image_file(arm):
    _, loss, _ = split(arm)
    name = parked_name(arm) if loss == 'whole' else arm
    return scores_dir(arm) / f'{name}_images.npz'


def slices(arm, suffix='_slices.json'):
    frame = pd.DataFrame(json.loads(result_path(arm, suffix).read_text()))
    frame['key'] = frame.fname + ':' + frame.slice_id.astype(str)
    return frame.set_index('key')


def wandb_id(arm):
    if arm in WHOLE_WANDB_IDS:
        return WHOLE_WANDB_IDS[arm]
    runs = sorted((run_dir(arm) / 'wandb').glob('run-*-*'))
    if len(runs) != 1:
        raise RuntimeError(f'{arm}: expected one wandb run folder, found {[r.name for r in runs]}')
    return runs[0].name.rsplit('-', 1)[1]
