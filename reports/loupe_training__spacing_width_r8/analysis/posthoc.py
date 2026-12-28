"""Readouts added after the frozen comparison had been read. None of them enters a criterion.

  results/by_width.csv       per kernel and seed: PSNR gain over the same-seed null_region (dB), and the shares of samples that touch
                             another sample and that lie where the learned density is under 0.05
  results/narrow_widths.csv  0.87 px (greedy_sharp, trained on Yippee) against 1.0 px, the baseline and both sets of 1.5 px networks,
                             and 1.0 px against the 1.5 px networks trained on Yippee
  results/volumes.csv        how many val volumes score higher than with null_region, by the seed mean of their slice differences
  results/slice_spread.csv   per seed: standard deviation over the slices of 1.0 px - null_region and of the same-setup repeat on the
                             other machine (1.5 px - greedy_blue), and the share of slices with a positive difference
  results/example_slices.csv 1.0 px - null_region on the slices shown in the figures, and the share of their protocol's slices that do
                             no better with that seed

    python reports/loupe_training__spacing_width_r8/analysis/posthoc.py
"""
import numpy as np
import pandas as pd

import compare
from common import RESULTS, SEEDS, SPACING_EXP_DIR, WIDTHS, read_sharp

KERNELS = {'null_region': ('none (threshold map)', 'Yippee'), 'greedy_blue': ('1.5 px', 'Yippee'), 'width_1.5px': ('1.5 px', 'CoreHPC'),
           'width_1.0px': ('1.0 px', 'CoreHPC'), 'greedy_sharp': ('0.87 px', 'Yippee'), 'average': ('coil-and-outline', 'Yippee')}
CONTRASTS = (('width_1.0px', 'greedy_sharp'), ('greedy_sharp', 'null_region'), ('greedy_sharp', 'width_1.5px'), ('greedy_sharp', 'greedy_blue'),
             ('width_1.0px', 'greedy_blue'))


def with_sharp(scores):
    slices = scores.drop_duplicates('key').set_index('key')[['volume', 'support_area', 'scanner']]
    sharp = [read_sharp(f'greedy_sharp_s{seed}_scores.csv.gz').query('spacing == "trained"').assign(arm='greedy_sharp', seed=seed)
             for seed in SEEDS]
    return pd.concat([scores, pd.concat(sharp).join(slices, on='key')], ignore_index=True)


def mask_shares():
    stored = read_sharp('mask_stats.csv').query('draw == "trained"').rename(columns={'taken_low_p': 'low_density'})
    new = [pd.read_csv(RESULTS / f'width_{width}_s{seed}_scores.csv.gz').query('width == @width')[['touching', 'low_density']].mean()
           .to_frame().T.assign(arm=f'width_{width}', seed=seed) for width in WIDTHS for seed in SEEDS]
    return pd.concat([stored, *new]).set_index(['arm', 'seed'])[['touching', 'low_density']]


def by_width(table):
    shares = mask_shares()
    return pd.DataFrame([{'kernel': kernel, 'machine': machine, 'arm': arm, 'seed': seed,
                          'gain_db': (table[arm, seed] - table['null_region', seed]).mean(), **shares.loc[arm, seed]}
                         for arm, (kernel, machine) in KERNELS.items() for seed in SEEDS])


def narrow_widths(table, groups, volume):
    rows = []
    for name, keep in groups.items():
        for pair in CONTRASTS:
            seeds = compare.per_seed(table, pair, keep)
            low, high = compare.volume_interval(sum(table[pair[0], s] - table[pair[1], s] for s in SEEDS)[keep] / len(SEEDS), volume[keep])
            seed_low, seed_high = compare.seed_interval(seeds)
            rows.append({'group': name, 'contrast': f'{pair[0]} - {pair[1]}', **{f's{s}': value for s, value in zip(SEEDS, seeds)},
                         'mean': sum(seeds) / len(seeds), 'low': low, 'high': high, 'seed_low': seed_low, 'seed_high': seed_high})
    return pd.DataFrame(rows)


def volumes_better(table, info):
    rows = []
    for arm in KERNELS:
        if arm != 'null_region':
            difference = sum(table[arm, seed] - table['null_region', seed] for seed in SEEDS) / len(SEEDS)
            volumes = difference.groupby([info.protocol, info.volume]).mean().rename('gain').reset_index()
            for protocol, gains in (*volumes.groupby('protocol').gain, ('all', volumes.gain)):
                rows.append({'arm': arm, 'protocol': protocol, 'volumes': len(gains), 'better': int((gains > 0).sum())})
    return pd.DataFrame(rows)


def slice_spread(table):
    rows = []
    for pair in (compare.GAIN, compare.MACHINE):
        for seed in SEEDS:
            difference = table[pair[0], seed] - table[pair[1], seed]
            rows.append({'contrast': f'{pair[0]} - {pair[1]}', 'seed': seed, 'sd_db': difference.std(), 'share_positive': (difference > 0).mean()})
    return pd.DataFrame(rows)


def example_slices(table, info):
    with np.load(SPACING_EXP_DIR / 'examples.npz') as stored:
        examples = dict(zip(stored['names'].tolist(), stored['keys'].tolist()))
    gains = pd.DataFrame({seed: table['width_1.0px', seed] - table['null_region', seed] for seed in SEEDS})
    rows = []
    for name, key in examples.items():
        same_protocol = gains[info.protocol == info.protocol[key]]
        rows.append({'example': name, 'key': key, **{f's{seed}': gains.loc[key, seed] for seed in SEEDS},
                     **{f'no_better_s{seed}': (same_protocol[seed] <= gains.loc[key, seed]).mean() for seed in SEEDS}})
    return pd.DataFrame(rows)


def main():
    scores = with_sharp(compare.load())
    table = compare.by_network(scores, 'psnr')
    assert table.notna().all().all()
    info = scores.drop_duplicates('key').set_index('key').loc[table.index]
    groups = {'all': info.protocol.notna(), **{name: info.protocol == name for name in sorted(info.protocol.unique())},
              'object < 25% of FOV': info.support_area < compare.SMALL}
    for name, frame in (('by_width', by_width(table)), ('narrow_widths', narrow_widths(table, groups, info.volume)),
                        ('volumes', volumes_better(table, info)), ('slice_spread', slice_spread(table)),
                        ('example_slices', example_slices(table, info))):
        frame.to_csv(RESULTS / f'{name}.csv', index=False, float_format='%.4f')
        print(frame.round(3).to_string(index=False), '\n')


if __name__ == '__main__':
    main()
