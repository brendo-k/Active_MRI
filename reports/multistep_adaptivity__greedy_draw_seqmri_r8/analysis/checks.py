"""The checks that block the analysis (proposal.md). Writes results/checks.json and exits non-zero if one fails.

  references  with blue noise the starting networks repeat their stored scores (0.002 dB), and with the new draw at test the two
              seed-42 networks repeat the scores of the evaluation-only pilot, whose rule this branch implements (0.005 dB)
  runs        a new run's settings differ from its control's in the draw only, both were trained from clean commits, both finished
              their 10 epochs, and every scored run keeps the SSIM, budget and acquired-region guards

    python reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/checks.py [--references-only]
"""
import argparse
import json
import sys

import numpy as np
from omegaconf import OmegaConf

from common import AT_TEST, BASELINE_DIR, PAIRS, RESULTS, STARTS, arrays, run_dir, summary

PILOT = '/export/scratch/bkadota/seqmri_weight_map_20261228/results/HI_{}.npz'
SAME_NETWORK_DB, SAME_RULE_DB, SSIM_GAP = 0.002, 0.005, 0.01
DRAW_SETTINGS = {'sampler.selection', 'sampler.spacing_sigma', 'sampler.blue_noise_map', 'sampler.blue_noise_map_lr'}
NAMES = {'output.out_dir', 'output.run_name'}


def leaves(tree, prefix=''):
    if not isinstance(tree, dict):
        return {prefix: tree}
    return {key: value for name, branch in tree.items() for key, value in leaves(branch, f'{prefix}.{name}' if prefix else name).items()}


def reference_check(start):
    here = arrays(start)
    stored = arrays(start, BASELINE_DIR / 'scores')
    column = stored['draw_seeds'].tolist().index(0)
    difference = here['psnr'][:, 0] - stored['psnr'][:, column]
    return {'psnr': float(here['psnr'][:, 0].mean()), 'minus_stored_mean': float(difference.mean()),
            'largest_slice_difference': float(np.abs(difference).max()), 'ok': bool(abs(difference.mean()) <= SAME_NETWORK_DB)}


def pilot_check(start):
    here, pilot = arrays(start + AT_TEST), np.load(PILOT.format(start.removesuffix('_s42')))
    difference = here['psnr'][:, 0] - pilot['psnr'][:, pilot['rules'].tolist().index('greedy')]
    return {'psnr': float(here['psnr'][:, 0].mean()), 'minus_pilot_mean': float(difference.mean()),
            'largest_slice_difference': float(np.abs(difference).max()), 'ok': bool(abs(difference.mean()) <= SAME_RULE_DB)}


def run_check(new, control):
    settings = {name: leaves(OmegaConf.to_container(OmegaConf.load(run_dir(name) / '.hydra' / 'config.yaml'), resolve=False))
                for name in (new, control)}
    differing = sorted(key for key in settings[new].keys() | settings[control].keys() if settings[new].get(key) != settings[control].get(key))
    info = {name: json.loads((run_dir(name) / 'run_info.json').read_text()) for name in (new, control)}
    scores = {name: summary(name) for name in (new, control, control + AT_TEST)}
    guards = {name: all(value for key, value in score['guards'].items() if isinstance(value, bool)) for name, score in scores.items()}
    gap = scores[new]['guards']['ssim_pooled'] - scores[control]['guards']['ssim_pooled']
    result = {'differing_settings': differing, 'commits': {name: i['commit'][:7] for name, i in info.items()},
              'dirty_files': {name: i['dirty_tracked_files'] for name, i in info.items()},
              'epochs': {name: scores[name]['epoch'] + 1 for name in (new, control)}, 'guards': guards, 'ssim_minus_control': gap}
    result['ok'] = bool(set(differing) <= DRAW_SETTINGS | NAMES and not any(result['dirty_files'].values())
                        and set(result['epochs'].values()) == {10} and all(guards.values()) and gap >= -SSIM_GAP)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--references-only', action='store_true', help='before the runs: only the starting networks')
    args = parser.parse_args()
    result = {'stored_scores': {start: reference_check(start) for start in STARTS},
              'pilot_rule': {start: pilot_check(start) for start in ('F_blue_s42', 'L_blue_s42')}}
    if not args.references_only:
        result['runs'] = {new: run_check(new, control) for new, (control, _) in PAIRS.items()}
        (RESULTS / 'checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=1))
    failed = [f'{group}: {name}' for group, entries in result.items() for name, entry in entries.items() if not entry['ok']]
    if failed:
        sys.exit(f'FAILED: {failed}')
    print('all checks passed')


if __name__ == '__main__':
    main()
