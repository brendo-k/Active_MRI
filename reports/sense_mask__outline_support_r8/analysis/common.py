"""Shared names for the sense_mask__outline_support_r8 analysis.

Arms (L1 inside the metric mask in all three; seeds 42-44):
  null_region     maps over the whole FOV                                  reused from sense_mask__loss_region_r8
  pre_region      maps zeroed outside the pre_network support (0.1 threshold)  reused from sense_mask__loss_region_r8
  outline_region  maps zeroed outside the outline support (pre_outline)        new, this branch
The reused arms' per-slice scores and val images were made by the parked scorer
(reports/sense_mask__support_maps_loupe_r8/analysis/score.py) and sit in that report's results and EXP_DIR; the new arm
is scored by the same function into this report. Every path is explicit per arm: nothing here reads EXP_DIR.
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
CONTROL_REPORT = REPO / 'reports' / 'sense_mask__loss_region_r8'
CONTROL_RESULTS = CONTROL_REPORT / 'results'
CONTROL_EXP_DIR = Path('/export/scratch/bkadota/sense_mask__loss_region_r8')
OUTLINE_EXP_DIR = Path('/export/scratch/bkadota/sense_mask__outline_support_r8')
SUPPORTS = OUTLINE_EXP_DIR / 'scores' / 'supports.npz'
MANIFEST = REPO / 'configs/datasets/fastmri_local_v1/manifest.csv'

sys.path.insert(0, str(REPO))

SEEDS = (42, 43, 44)
METHODS = ('null', 'pre', 'outline')
PROTOCOLS = ('brain', 'knee-PD', 'knee-PDFS')
ARMS = tuple(f'{method}_region_s{seed}' for seed in SEEDS for method in METHODS)
NEW_ARMS = tuple(arm for arm in ARMS if arm.startswith('outline_'))
LABELS = {'null': 'maps over the whole FOV (control)', 'pre': 'maps zeroed outside the 0.1-threshold support',
          'outline': 'maps zeroed outside the outline support'}
COLOURS = {'null': '#2b6cb0', 'pre': '#c05621', 'outline': '#2f855a'}


def arm(method, seed):
    return f'{method}_region_s{seed}'


def method_of(name):
    return name.split('_')[0]


def exp_dir(name):
    return OUTLINE_EXP_DIR if method_of(name) == 'outline' else CONTROL_EXP_DIR


def run_dir(name):
    return exp_dir(name) / 'runs' / name


def results_dir(name):
    return RESULTS if method_of(name) == 'outline' else CONTROL_RESULTS


def image_file(name):
    return exp_dir(name) / 'scores' / f'{name}_images.npz'


def reference_file():
    """Targets, metric masks and 0.1 supports of every val slice, written by the first outline arm's scoring."""
    return OUTLINE_EXP_DIR / 'scores' / 'reference_images.npz'


def slices(name):
    """Per-slice region scores of the parked scorer, indexed by fname:slice."""
    frame = pd.DataFrame(json.loads((results_dir(name) / f'{name}_slices.json').read_text()))
    frame['key'] = frame.fname + ':' + frame.slice_id.astype(str)
    return frame.set_index('key')


def summary(name):
    return json.loads((results_dir(name) / f'{name}_summary.json').read_text())


def val_loader(name, num_workers=8):
    """The run's own val loader on all val volumes (as the parked scorer builds it)."""
    from activemri.training.builders import build_dataloaders
    cfg = OmegaConf.load(run_dir(name) / '.hydra' / 'config.yaml')
    cfg.datasets.val_limit_volumes = 1.0
    cfg.datasets.num_workers = num_workers
    return build_dataloaders(cfg)[1]


def train_loader(name, num_workers=8):
    from activemri.training.builders import build_dataloaders
    cfg = OmegaConf.load(run_dir(name) / '.hydra' / 'config.yaml')
    cfg.datasets.num_workers = num_workers
    return build_dataloaders(cfg)[0]


def strata(fnames):
    """Scanner stratum (manifest model and field strength) of each file."""
    manifest = pd.read_csv(MANIFEST, keep_default_na=False).set_index('file')
    return pd.Series([f"{manifest.at[f, 'model']} {manifest.at[f, 'field']}" for f in fnames], index=fnames.index)


def wandb_id(name):
    runs = sorted((run_dir(name) / 'wandb').glob('run-*-*'))
    if len(runs) != 1:
        raise RuntimeError(f'{name}: expected one wandb run folder, found {[r.name for r in runs]}')
    return runs[0].name.rsplit('-', 1)[1]
