"""The frozen criteria of multistep_adaptivity__fixed_learned_map_r8 (proposal.md), and its descriptive contrasts.

Reads the per-slice scores `eval_multistep_adaptivity.py score` wrote for each run (<scores>/<run>.npz, map at zero
shift). A contrast is the per-slice PSNR difference of two versions, paired within a repeat (LOUPE: the starting network;
SeqMRI: the fine-tuning seed) and averaged over the repeats, with a 95% interval from resampling whole volumes. Runs that
are not scored yet are left out and named, and a criterion missing any of its runs gets no verdict.

    .venv/bin/python reports/multistep_adaptivity__fixed_learned_map_r8/analysis/summarise.py \
        --scores reports/multistep_adaptivity__fixed_learned_map_r8/scores/dev \
        --out reports/multistep_adaptivity__fixed_learned_map_r8/contrasts_dev
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from activemri.utils.multistep import cluster_bootstrap  # noqa: E402

STARTS = Path('/export/scratch/bkadota/sdd_sync/scores')
STRATA = REPO / 'configs' / 'datasets' / 'fastmri_local_v1' / 'flair_strata.csv'
BOOTSTRAP_DRAWS = 10_000
BAR_DB, SSIM_GUARD, SSIM_NEAR, FRACTION, FRACTION_TOLERANCE = 0.05, 0.80, 0.01, 0.125, 0.002
LOUPE, SEQMRI = ('s42', 's43', 's44'), ('r1', 'r2')
CRITERIA = {
    '1. LOUPE fixed - shifted': [(f'L_fixed_{s}', f'L_shifted_{s}') for s in LOUPE],
    '2. SeqMRI fixed - shifted': [(f'F_fixed_{r}', f'F_shifted_{r}') for r in SEQMRI],
    '3. SeqMRI learned - fixed': [(f'F_learned_{r}', f'F_fixed_{r}') for r in SEQMRI],
}
DESCRIPTIVE = {
    'SeqMRI learned - shifted': [(f'F_learned_{r}', f'F_shifted_{r}') for r in SEQMRI],
    'LOUPE learned - shifted': [(f'L_learned_{s}', f'L_shifted_{s}') for s in LOUPE],
    'LOUPE learned - fixed': [(f'L_learned_{s}', f'L_fixed_{s}') for s in LOUPE],
    'Noise: SeqMRI shifted, repeat 2 - repeat 1': [('F_shifted_r2', 'F_shifted_r1')],
    'LOUPE fixed - shifted, map at lr 1e-4': [(f'L_fixed_{s}_slow', f'L_shifted_{s}_slow') for s in LOUPE],
    'LOUPE shifted - starting network': [(f'L_shifted_{s}', f'L_blue_{s}') for s in LOUPE],
    'LOUPE fixed - starting network': [(f'L_fixed_{s}', f'L_blue_{s}') for s in LOUPE],
    'LOUPE learned - starting network': [(f'L_learned_{s}', f'L_blue_{s}') for s in LOUPE],
    'SeqMRI shifted - starting network': [(f'F_shifted_{r}', 'F_blue_s42') for r in SEQMRI],
    'SeqMRI fixed - starting network': [(f'F_fixed_{r}', 'F_blue_s42') for r in SEQMRI],
    'SeqMRI learned - starting network': [(f'F_learned_{r}', 'F_blue_s42') for r in SEQMRI],
    'SeqMRI - LOUPE, starting networks (seed 42)': [('F_blue_s42', 'L_blue_s42')],
    'SeqMRI - LOUPE, shifted (from seed 42)': [(f'F_shifted_{r}', 'L_shifted_s42') for r in SEQMRI],
    'SeqMRI - LOUPE, fixed (from seed 42)': [(f'F_fixed_{r}', 'L_fixed_s42') for r in SEQMRI],
    'SeqMRI - LOUPE, learned (from seed 42)': [(f'F_learned_{r}', 'L_learned_s42') for r in SEQMRI],
}
FACTORS = ('field', 'model', 'coil_group')


class Scores:
    """Per-slice metrics of every run scored on one set of slices."""

    def __init__(self, folder, starts):
        self.folder, self.starts, self.loaded = folder, starts, {}
        self.slices = None

    def __getitem__(self, name):
        if name not in self.loaded:
            path = (self.starts if '_blue_' in name else self.folder) / f'{name}.npz'
            if not path.exists():
                return None
            data = dict(np.load(path))
            slices = list(zip(data['volume'].tolist(), data['slice_id'].tolist()))
            self.slices = self.slices or slices
            if slices != self.slices:
                raise SystemExit(f'{path} was scored on other slices')
            if 0 not in data['draw_seeds']:
                raise SystemExit(f'{path} does not hold the zero-shift draw')
            column = int(np.flatnonzero(data['draw_seeds'] == 0)[0])
            self.loaded[name] = {key: data[key][:, column] for key in ('psnr', 'ssim', 'nmse', 'realised_fraction', 'outside_acquired')}
            self.volume, self.condition = data['volume'], data['condition']
        return self.loaded[name]


def interval(scores, difference, inside=None):
    inside = np.ones(len(difference), bool) if inside is None else inside
    stats = cluster_bootstrap(difference[inside], scores.volume[inside], scores.condition[inside], draws=BOOTSTRAP_DRAWS)
    return {'mean': stats['mean'], 'ci95': stats['ci95'], 'volumes': stats['n_volumes'], 'slices': stats['n_slices']}


def verdict(entry):
    if entry['missing']:
        return None
    low, high = entry['psnr_db']['ci95']
    if low > 0:
        passes = entry['psnr_db']['mean'] >= BAR_DB and all(r > 0 for r in entry['per_repeat_db'].values())
        return 'success' if passes else 'small'
    return 'harm' if high < 0 else 'no effect'


def contrast(scores, pairs, groups):
    present = [(a, b) for a, b in pairs if scores[a] is not None and scores[b] is not None]
    missing = sorted({name for pair in pairs for name in pair if scores[name] is None})
    if not present:
        return {'missing': missing, 'per_repeat_db': {}}
    differences = {metric: np.mean([scores[a][metric] - scores[b][metric] for a, b in present], axis=0)
                   for metric in ('psnr', 'ssim', 'nmse')}
    entry = {'missing': missing, 'per_repeat_db': {f'{a} - {b}': float((scores[a]['psnr'] - scores[b]['psnr']).mean())
                                                   for a, b in present},
             'psnr_db': interval(scores, differences['psnr']), 'ssim': interval(scores, differences['ssim']),
             'nmse': interval(scores, differences['nmse']),
             'volumes_above_0': int(sum(differences['psnr'][scores.volume == v].mean() > 0 for v in np.unique(scores.volume)))}
    entry['by_group'] = {factor: {level: interval(scores, differences['psnr'], labels == level) for level in sorted(set(labels))}
                         for factor, labels in groups.items()}
    return entry


def guards(scores, runs):
    checks = {}
    for run, control in runs.items():
        if scores[run] is None:
            continue
        mine = scores[run]
        checks[run] = {
            'psnr_db': float(mine['psnr'].mean()), 'ssim': float(mine['ssim'].mean()), 'nmse': float(mine['nmse'].mean()),
            'sampled_fraction': float(mine['realised_fraction'].mean()), 'samples_outside': int(mine['outside_acquired'].max())}
        near = scores[control] is None or abs(mine['ssim'].mean() - scores[control]['ssim'].mean()) <= SSIM_NEAR
        checks[run]['valid'] = bool(mine['ssim'].mean() >= SSIM_GUARD and near and mine['outside_acquired'].max() == 0
                                    and abs(mine['realised_fraction'].mean() - FRACTION) <= FRACTION_TOLERANCE)
    return checks


def cell(stats):
    return f"{stats['mean']:+.3f} [{stats['ci95'][0]:+.3f}, {stats['ci95'][1]:+.3f}]"


def markdown(result):
    lines = ['PSNR differences in dB: mean over slices and repeats [95% interval from resampling volumes].', '',
             '| Contrast | PSNR (dB) | Each repeat (dB) | Volumes above 0 | SSIM | Verdict |', '|---|---|---|---|---|---|']
    for name, entry in {**result['criteria'], **result['descriptive']}.items():
        if not entry['per_repeat_db']:
            continue
        lines.append(f"| {name} | {cell(entry['psnr_db'])} | {', '.join(f'{v:+.3f}' for v in entry['per_repeat_db'].values())} | "
                     f"{entry['volumes_above_0']}/{entry['psnr_db']['volumes']} | {entry['ssim']['mean']:+.4f} | "
                     f"{entry.get('verdict') or ('needs ' + ', '.join(entry['missing']) if entry['missing'] else '')} |")
    lines += ['', '| Run | PSNR (dB) | SSIM | NMSE | Sampled fraction | Valid |', '|---|---|---|---|---|---|']
    lines += [f"| {run} | {c['psnr_db']:.3f} | {c['ssim']:.4f} | {c['nmse']:.5f} | {c['sampled_fraction']:.4f} | "
              f"{'yes' if c['valid'] else 'NO'} |" for run, c in result['runs'].items()]
    for factor in FACTORS:
        entries = {n: e for n, e in {**result['criteria'], **result['descriptive']}.items() if e['per_repeat_db']}
        levels = sorted({level for entry in entries.values() for level in entry['by_group'][factor]})
        lines += ['', f'By {factor} (volumes in brackets):', '', '| Contrast | ' + ' | '.join(levels) + ' |', '|---|' + '---|' * len(levels)]
        lines += [f'| {name} | ' + ' | '.join(f"{cell(entry['by_group'][factor][level])} ({entry['by_group'][factor][level]['volumes']})"
                                               for level in levels) + ' |' for name, entry in entries.items()]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--starts', type=Path, default=STARTS, help='scores of the starting networks on the same slices')
    parser.add_argument('--out', type=Path, required=True, help='output stem: <out>.json and <out>.md')
    args = parser.parse_args()
    scores = Scores(args.scores, args.starts)
    controls = {run: f'{run[:2]}shifted_{run.split("_", 2)[2]}' for pairs in (*CRITERIA.values(), *DESCRIPTIVE.values())
                for pair in pairs for run in pair if '_blue_' not in run}
    for run in controls:
        scores[run]
    table = {row['file']: row for row in csv.DictReader(STRATA.open())}
    groups = {factor: np.array([table[v][factor] for v in scores.volume]) for factor in FACTORS}
    result = {'scores': str(args.scores), 'bootstrap_draws': BOOTSTRAP_DRAWS, 'bar_db': BAR_DB,
              'criteria': {name: contrast(scores, pairs, groups) for name, pairs in CRITERIA.items()},
              'descriptive': {name: contrast(scores, pairs, groups) for name, pairs in DESCRIPTIVE.items()},
              'runs': guards(scores, dict(sorted(controls.items())))}
    for entry in result['criteria'].values():
        entry['verdict'] = verdict(entry)
    args.out.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
    args.out.with_suffix('.md').write_text(markdown(result))
    print(markdown(result))


if __name__ == '__main__':
    main()
