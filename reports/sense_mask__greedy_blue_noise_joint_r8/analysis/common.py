"""Shared by the scripts of this folder: the parent experiment's scorer (its networks, val loader and metric code, unchanged),
pointed at this experiment's runs as well.

Arms: greedy_blue (new), average (parent), null_region (sense_mask__loss_region_r8). Seeds 42-44.
"""
import importlib.util
import sys
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1]
RESULTS = REPORT / 'results'
PARENT = REPORT.parent / 'sense_mask__support_spacing_joint_r8'
EXP_DIR = Path('/export/scratch/bkadota/sense_mask__greedy_blue_noise_joint_r8')
SEEDS = (42, 43, 44)
ARMS = ('greedy_blue', 'average', 'null_region')


def load_parent(name):
    spec = importlib.util.spec_from_file_location(f'parent_{name}', PARENT / 'analysis' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


parent = load_parent('score')
_parent_run_dir = parent.run_dir
parent.run_dir = lambda network: EXP_DIR / 'runs' / network if network.startswith('greedy_blue') else _parent_run_dir(network)


def kernels():
    """{spacing: SpacingKernels}: `blue` = the generic kernel file this experiment trained with, `average` = the parent's."""
    return {'blue': parent.SpacingKernels(EXP_DIR / 'kernels' / 'greedy_blue.npz'),
            'average': parent.SpacingKernels(parent.EXP_DIR / 'kernels' / 'average.npz')}


def own_spacing(arm):
    """The spacing an arm trained with; None for null_region, whose mask comes from a threshold map."""
    return {'greedy_blue': 'blue', 'average': 'average'}.get(arm)
