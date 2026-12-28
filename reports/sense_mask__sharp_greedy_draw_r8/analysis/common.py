"""Shared by the scripts of this folder: the scorer of sense_mask__support_spacing_joint_r8 (its networks, val loader and
metric code, unchanged), pointed at this experiment's runs as well.

Arms: greedy_sharp (new), greedy_blue (sense_mask__greedy_blue_noise_joint_r8), average (sense_mask__support_spacing_joint_r8),
null_region (sense_mask__loss_region_r8). Seeds 42-44. STORED holds each reused arm's per-slice scores.
"""
import importlib.util
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1]
RESULTS = REPORT / 'results'
WIDE = REPORT.parent / 'sense_mask__greedy_blue_noise_joint_r8'
SPACING = REPORT.parent / 'sense_mask__support_spacing_joint_r8'
EXP_DIR = Path('/export/scratch/bkadota/sense_mask__sharp_greedy_draw_r8')
WIDE_EXP_DIR = Path('/export/scratch/bkadota/sense_mask__greedy_blue_noise_joint_r8')
SEEDS = (42, 43, 44)
ARMS = ('greedy_sharp', 'greedy_blue', 'average', 'null_region')
STORED = {'greedy_blue': WIDE / 'results', 'average': SPACING / 'results', 'null_region': SPACING / 'results'}


def load_spacing_script(name):
    spec = importlib.util.spec_from_file_location(f'spacing_{name}', SPACING / 'analysis' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scorer = load_spacing_script('score')
_stored_run_dir = scorer.run_dir
scorer.run_dir = lambda network: EXP_DIR / 'runs' / network if network.startswith('greedy_sharp') else _stored_run_dir(network)


def kernels():
    """{draw: SpacingKernels}: `sharp` = the file greedy_sharp trained with, `blue` = greedy_blue's, `average` = average's."""
    return {'sharp': scorer.SpacingKernels(EXP_DIR / 'kernels' / 'greedy_sharp.npz'),
            'blue': scorer.SpacingKernels(WIDE_EXP_DIR / 'kernels' / 'greedy_blue.npz'),
            'average': scorer.SpacingKernels(scorer.EXP_DIR / 'kernels' / 'average.npz')}
