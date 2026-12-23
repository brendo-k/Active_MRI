"""Shared names for the sense_mask__cascade_supervision_r8 analysis.

Arms (L1 inside the metric mask in all four; seeds 42-44):
  null_region      maps over the whole FOV, loss on the output only            reused from sense_mask__loss_region_r8
  outline_region   maps zeroed outside the outline support, output loss only   reused from sense_mask__outline_support_r8
  null_cascade     maps over the whole FOV, loss on the output plus every cascade (loss.cascade_weight=1)   new
  outline_cascade  maps zeroed outside the outline support, output plus every cascade                     new
The reused arms' per-slice scores and val images were made by the parked scorer
(reports/sense_mask__support_maps_loupe_r8/analysis/score.py) and sit in their reports' results and EXP_DIRs; the new
arms are scored by the same function into this report. Every path is explicit per arm: nothing here reads EXP_DIR.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

REPORT = Path(__file__).resolve().parents[1]
REPO = REPORT.parents[1]
RESULTS = REPORT / 'results'
FIGURES = REPORT / 'figures'
PARKED_ANALYSIS = REPO / 'reports' / 'sense_mask__support_maps_loupe_r8' / 'analysis'
EXP_DIR = Path('/export/scratch/bkadota/sense_mask__cascade_supervision_r8')
REUSED = {
    'null_region': (Path('/export/scratch/bkadota/sense_mask__loss_region_r8'),
                    REPO / 'reports' / 'sense_mask__loss_region_r8' / 'results'),
    'outline_region': (Path('/export/scratch/bkadota/sense_mask__outline_support_r8'),
                       REPO / 'reports' / 'sense_mask__outline_support_r8' / 'results'),
}
MANIFEST = REPO / 'configs/datasets/fastmri_local_v1/manifest.csv'

sys.path.insert(0, str(REPO))

SEEDS = (42, 43, 44)
MAPS = ('null', 'outline')
LOSSES = ('region', 'cascade')
GROUPS = tuple(f'{maps}_{loss}' for loss in LOSSES for maps in MAPS)
ARMS = tuple(f'{group}_s{seed}' for seed in SEEDS for group in GROUPS)
NEW_ARMS = tuple(arm for arm in ARMS if '_cascade_' in arm)
PROTOCOLS = ('brain', 'knee-PD', 'knee-PDFS')
LABELS = {
    'null_region': 'maps over the whole FOV, output loss (control)',
    'outline_region': 'maps zeroed outside the outline, output loss',
    'null_cascade': 'maps over the whole FOV, loss on every cascade',
    'outline_cascade': 'maps zeroed outside the outline, loss on every cascade',
}
COLOURS = {'null_region': '#2b6cb0', 'outline_region': '#2f855a', 'null_cascade': '#90cdf4', 'outline_cascade': '#9ae6b4'}


def arm(group, seed):
    return f'{group}_s{seed}'


def group_of(name):
    return name.rsplit('_s', 1)[0]


def seed_of(name):
    return int(name.rsplit('_s', 1)[1])


def exp_dir(name):
    return REUSED[group_of(name)][0] if group_of(name) in REUSED else EXP_DIR


def results_dir(name):
    return REUSED[group_of(name)][1] if group_of(name) in REUSED else RESULTS


def run_dir(name):
    return exp_dir(name) / 'runs' / name


def image_file(name):
    return exp_dir(name) / 'scores' / f'{name}_images.npz'


def reference_file():
    """Targets and metric masks of every val slice, written by the parked scorer into the outline EXP_DIR."""
    return REUSED['outline_region'][0] / 'scores' / 'reference_images.npz'


def slices(name):
    """Per-slice region scores of the parked scorer, indexed by fname:slice."""
    frame = pd.DataFrame(json.loads((results_dir(name) / f'{name}_slices.json').read_text()))
    frame['key'] = frame.fname + ':' + frame.slice_id.astype(str)
    return frame.set_index('key')


def summary(name):
    return json.loads((results_dir(name) / f'{name}_summary.json').read_text())


def strata(fnames):
    """Scanner stratum (manifest model and field strength) of each file."""
    manifest = pd.read_csv(MANIFEST, keep_default_na=False).set_index('file')
    return pd.Series([f"{manifest.at[f, 'model']} {manifest.at[f, 'field']}" for f in fnames], index=fnames.index)


def checkpoint_options(name):
    return OmegaConf.load(run_dir(name) / '.hydra' / 'config.yaml')


def wandb_id(name):
    runs = sorted((run_dir(name) / 'wandb').glob('run-*-*'))
    if len(runs) != 1:
        raise RuntimeError(f'{name}: expected one wandb run folder, found {[r.name for r in runs]}')
    return runs[0].name.rsplit('-', 1)[1]
