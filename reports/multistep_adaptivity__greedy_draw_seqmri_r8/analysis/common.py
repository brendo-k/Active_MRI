"""The runs, their pairs and their score files, shared by the analysis scripts."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # no __pycache__ in the report folder, whose files the manifest hashes
REPORT = Path(__file__).resolve().parents[1]
REPO = REPORT.parents[1]
RESULTS = REPORT / 'results'
SCORES = RESULTS / 'scores'
EXP_DIR = Path('/export/scratch/bkadota/multistep_adaptivity__greedy_draw_seqmri_r8')
CONTROL_DIR = Path('/export/scratch/bkadota/multistep_adaptivity__fixed_learned_map_r8')
BASELINE_DIR = Path('/export/scratch/bkadota/sdd_sync')
SIGMA = 0.87

# new run: (control with the same starting network and fine-tuning seed, starting network)
PAIRS = {'F_greedy_r1': ('F_shifted_r1', 'F_blue_s42'), 'F_greedy_r2': ('F_shifted_r2', 'F_blue_s42'),
         'L_greedy_s42': ('L_shifted_s42', 'L_blue_s42'), 'L_greedy_s43': ('L_shifted_s43', 'L_blue_s43'),
         'L_greedy_s44': ('L_shifted_s44', 'L_blue_s44')}
SEQMRI = ('F_greedy_r1', 'F_greedy_r2')
LOUPE = ('L_greedy_s42', 'L_greedy_s43', 'L_greedy_s44')
CONTROLS = tuple(control for control, _ in PAIRS.values())
STARTS = tuple(dict.fromkeys(start for _, start in PAIRS.values()))
AT_TEST = '__new_draw_at_test'  # suffix of a blue-noise network scored with the new draw


def run_dir(name):
    """The run folder of a new run, a control or a starting network (its copy with this server's data folders, localise_settings.py)."""
    if name in STARTS:
        return EXP_DIR / 'starting_networks' / name
    return (EXP_DIR if name in PAIRS else CONTROL_DIR) / 'runs' / name


def summary(name, folder=SCORES):
    return json.loads((folder / f'{name}.json').read_text())


def arrays(name, folder=SCORES):
    with np.load(folder / f'{name}.npz', allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}
