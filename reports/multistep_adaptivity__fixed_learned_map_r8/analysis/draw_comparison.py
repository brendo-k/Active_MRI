"""The control networks with three test-time draws, and SeqMRI's lead over LOUPE with each (dev half, PSNR in dB, 95%
intervals from resampling volumes). Added after the report had been read.

  blue noise    what the networks were trained with
  narrow draw   one sample at a time, spaced by a Gaussian of sigma 0.87 px: the draw of `main`'s one-shot LOUPE baseline
  better draw   one sample at a time with the measured kernel, then small swaps (better_draw.py)

The lead averages every run of a sampler first (2 SeqMRI, 3 LOUPE). The 198-line protocol is the one with exactly 198
acquired columns x 320 rows. scores/narrow_draw/ is copied from exp/multistep_adaptivity__greedy_draw_seqmri_r8 @ cbcda97
(results/scores/<run>__new_draw_at_test.npz).

    .venv/bin/python reports/multistep_adaptivity__fixed_learned_map_r8/analysis/draw_comparison.py \
        --scores reports/multistep_adaptivity__fixed_learned_map_r8/scores \
        --out reports/multistep_adaptivity__fixed_learned_map_r8/draw_comparison
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # no __pycache__ in the report folder, whose files the manifest hashes

from parts import BOOTSTRAP_DRAWS, REPEATS, cluster_bootstrap, contrast, psnr  # noqa: E402

FOLDERS = {'blue noise': '.', 'narrow draw': 'narrow_draw', 'better draw': 'better_draw'}
CENTRE_SAMPLES = 10 * 10
PROTOCOL_BUDGET = 198 * 320 / 8


def interval(stats):
    return f"{stats['mean']:+.3f} [{stats['ci95'][0]:+.3f}, {stats['ci95'][1]:+.3f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='output stem: <out>.json and <out>.md')
    args = parser.parse_args()

    slices = np.load(args.scores / 'F_shifted_r1.npz')
    volumes, condition = slices['volume'], slices['condition']
    protocol = np.round(slices['step_budget'][:, :, 0].sum(axis=1) + CENTRE_SAMPLES) == PROTOCOL_BUDGET
    groups = {'All scans': np.ones(len(volumes), bool), '198-line protocol': protocol, 'Other scans': ~protocol}
    scored = {draw: {sampler: [psnr(args.scores / folder / f"{template.format('shifted')}.npz") for template in templates]
                     for sampler, templates in REPEATS.items()} for draw, folder in FOLDERS.items()}

    gains = {f'{sampler}: {first} - {second}': contrast(list(zip(scored[first][sampler], scored[second][sampler])), condition)
             for sampler in REPEATS for first, second in (('narrow draw', 'blue noise'), ('better draw', 'blue noise'), ('better draw', 'narrow draw'))}
    leads = {}
    for draw, runs in scored.items():
        seqmri, loupe = (np.mean([values for values, _ in runs[sampler]], axis=0) for sampler in ('SeqMRI', 'LOUPE'))
        leads[draw] = {group: cluster_bootstrap((seqmri - loupe)[inside], volumes[inside], condition[inside], draws=BOOTSTRAP_DRAWS)
                       for group, inside in groups.items()}

    lines = ['| Same networks, two draws | PSNR (dB) | Each run (dB) | Volumes above 0 |', '|---|---|---|---|']
    lines += [f"| {name} | {interval(entry)} | {', '.join(f'{run:+.3f}' for run in entry['repeats'])} | {entry['volumes_above_0']}/20 |"
              for name, entry in gains.items()]
    heads = [f"{group} ({entry['n_volumes']} volumes, {entry['n_slices']} slices)" for group, entry in leads['blue noise'].items()]
    lines += ['', f"| SeqMRI - LOUPE (dB) | {' | '.join(heads)} |", '|---' * (len(heads) + 1) + '|']
    lines += [f"| {draw} | {' | '.join(interval(entry) for entry in by_group.values())} |" for draw, by_group in leads.items()]
    args.out.with_suffix('.json').write_text(json.dumps({'gains': gains, 'seqmri_minus_loupe': leads}, indent=2) + '\n')
    args.out.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
