"""Shared names for the sense_mask__zeroed_maps_mechanism_r8 analysis.

Runs: the region-loss arms of the merged sense_mask__loss_region_r8 (maps null = over the whole FOV, pre = zeroed outside
the pre_network support; L1 inside the metric mask), seeds 42-44. Their per-slice scores sit in that report's results.
"""
import json
import os
from pathlib import Path

import pandas as pd

REPORT = Path(__file__).resolve().parents[1]
REPO = REPORT.parents[1]
RESULTS = REPORT / 'results'
FIGURES = REPORT / 'figures'
SOURCE = REPO / 'reports' / 'sense_mask__loss_region_r8'
SOURCE_RESULTS = SOURCE / 'results'
EXP_DIR = Path(os.environ.setdefault('EXP_DIR', '/export/scratch/bkadota/sense_mask__loss_region_r8'))
SCRATCH = Path('/export/scratch/bkadota/sense_mask__zeroed_maps_mechanism_r8')
MANIFEST = REPO / 'configs/datasets/fastmri_local_v1/manifest.csv'

SEEDS = (42, 43, 44)
METHODS = ('null', 'pre')
PROTOCOLS = ('brain', 'knee-PD', 'knee-PDFS')
LABELS = {'null': 'null maps (whole FOV), L1 in metric mask', 'pre': 'pre maps (zeroed outside support), L1 in metric mask'}


def arm(method, seed):
    return f'{method}_region_s{seed}'


def run_dir(method, seed):
    return EXP_DIR / 'runs' / arm(method, seed)


def source_slices(method, seed):
    """Per-slice region scores of the merged report (score.py of the parked report), indexed by fname:slice."""
    frame = pd.DataFrame(json.loads((SOURCE_RESULTS / f'{arm(method, seed)}_slices.json').read_text()))
    frame['key'] = frame.fname + ':' + frame.slice_id.astype(str)
    return frame.set_index('key')


def scanners(fnames):
    manifest = pd.read_csv(MANIFEST, keep_default_na=False).set_index('file')
    return pd.Series(manifest.loc[list(fnames), 'model'].values, index=fnames.index)
