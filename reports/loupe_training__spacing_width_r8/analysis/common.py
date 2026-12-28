"""Paths and stored results shared by the scripts that run on Yippee once the runs and scores are back from CoreHPC.

SHARP_COMMIT holds the results of sense_mask__sharp_greedy_draw_r8 (sigma 0.87 px, trained on Yippee). That report is not on this
branch, so its files are read from git.
"""
import importlib.util
import io
import subprocess
from pathlib import Path

import pandas as pd

REPORT = Path(__file__).resolve().parents[1]
RESULTS = REPORT / 'results'
SPACING = REPORT.parent / 'sense_mask__support_spacing_joint_r8'
GREEDY = REPORT.parent / 'sense_mask__greedy_blue_noise_joint_r8'
SCRATCH = Path('/export/scratch/bkadota')
EXP_DIR = SCRATCH / 'loupe_training__spacing_width_r8'
SPACING_EXP_DIR = SCRATCH / SPACING.name
BASELINE_RUN = SCRATCH / 'sense_mask__loss_region_r8' / 'runs' / 'null_region_s42'
SHARP_EXP_DIR = SCRATCH / 'sense_mask__sharp_greedy_draw_r8'
THRESHOLD_MAP = 'blue_noise'  # the baseline's draw; the others are named after their kernel
KERNEL_FILES = {'0.87px': SHARP_EXP_DIR / 'kernels' / 'greedy_sharp.npz', '1.0px': EXP_DIR / 'kernels' / 'width_1.0px.npz',
                '1.5px': EXP_DIR / 'kernels' / 'width_1.5px.npz'}
SHARP_COMMIT = '26b6117'
SHARP_RESULTS = 'reports/sense_mask__sharp_greedy_draw_r8/results'
SEEDS = (42, 43, 44)
WIDTHS = ('1.0px', '1.5px')


def load_script(path):
    spec = importlib.util.spec_from_file_location(f'{path.parents[1].name}_{path.stem}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_sharp(name):
    shown = subprocess.run(['git', 'show', f'{SHARP_COMMIT}:{SHARP_RESULTS}/{name}'], cwd=REPORT, capture_output=True, check=True)
    return pd.read_csv(io.BytesIO(shown.stdout), compression='gzip' if name.endswith('.gz') else None)
