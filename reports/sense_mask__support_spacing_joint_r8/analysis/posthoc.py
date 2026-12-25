"""Post-hoc tables, chosen after looking at the frozen readouts (they do not enter the criteria). PSNR differences in dB.

  results/coil_groups.csv       own - average, own - other and other - average by protocol and receive-coil count
  results/small_by_protocol.csv the same contrasts on objects under 25% of the field of view, by protocol
  results/trio_volumes.csv      the four TrioTim brain volumes one by one
  results/mask_and_network.csv  own - average split per seed: the same `own` network with own - average masks, and the
                                `own` - `average` networks on the same average masks
  results/seed_intervals.csv    95% Student-t interval of the three paired seed differences (2 degrees of freedom)

    python reports/sense_mask__support_spacing_joint_r8/analysis/posthoc.py
"""
import numpy as np
import pandas as pd
from scipy import stats

from compare import CONTRASTS, MANIFEST, RESULTS, SEEDS, SMALL, as_trained, interval, load, per_seed, swap

PAIRS = (('own', 'average'), ('own', 'other'), ('other', 'average'))


def group_rows(table, info, labels):
    rows = []
    for name, keys in info.groupby(labels).groups.items():
        keep = pd.Series(table.index.isin(keys), index=table.index)
        volume = info.volume[keep]
        for first, second in PAIRS:
            seeds = per_seed(table, first, second, keep)
            difference = sum(table[first, seed] - table[second, seed] for seed in SEEDS)[keep] / len(SEEDS)
            low, high = interval(difference, volume)
            rows.append({'group': name if isinstance(name, str) else ', '.join(map(str, name)), 'slices': int(keep.sum()),
                         'volumes': volume.nunique(), 'contrast': f'{first} - {second}', **dict(zip(map('s{}'.format, SEEDS), seeds)),
                         'mean': float(np.mean(seeds)), 'low': low, 'high': high})
    return pd.DataFrame(rows)


def mask_and_network(scores, info, small):
    average_masks = scores[scores.spacing == 'average'].pivot(index='key', columns=['arm', 'seed'], values='psnr')
    rows = []
    for name, keep in (('all', None), ('object < 25% of FOV', small)):
        part = average_masks if keep is None else average_masks[keep.reindex(average_masks.index)]
        for seed, mask_gain in zip(SEEDS, swap(scores, 'own', 'average', keep)):
            network_gain = float((part['own', seed] - part['average', seed]).mean())
            rows.append({'slices': name, 'seed': seed, 'own_masks_minus_average_masks': mask_gain,
                         'own_network_minus_average_network': network_gain, 'total': mask_gain + network_gain})
    return pd.DataFrame(rows)


def seed_intervals(table, small):
    rows = []
    for name, keep in (('all', slice(None)), ('object < 25% of FOV', small)):
        for first, second in CONTRASTS:
            seeds = per_seed(table, first, second, keep)
            half = stats.t.ppf(0.975, len(seeds) - 1) * stats.sem(seeds)
            rows.append({'slices': name, 'contrast': f'{first} - {second}', 'mean': np.mean(seeds), 'sd_over_seeds': np.std(seeds, ddof=1),
                         'low': np.mean(seeds) - half, 'high': np.mean(seeds) + half})
    return pd.DataFrame(rows)


def main():
    scores = load()
    table = as_trained(scores)
    info = scores.drop_duplicates('key').set_index('key').loc[table.index]
    info['coils'] = info.volume.map(pd.read_csv(MANIFEST).drop_duplicates('file').set_index('file').coils)
    small = info.support_area < SMALL
    tables = {
        'coil_groups': group_rows(table, info, [info.protocol, info.coils.astype(int).astype(str) + ' coils']),
        'small_by_protocol': group_rows(table[small], info[small], info.protocol[small]),
        'trio_volumes': group_rows(table, info[info.scanner.str.contains('Trio')], ['volume', 'coils']),
        'mask_and_network': mask_and_network(scores, info, small),
        'seed_intervals': seed_intervals(table, small),
    }
    for name, frame in tables.items():
        frame.to_csv(RESULTS / f'{name}.csv', index=False, float_format='%.4f')
        print(f'\n{name}\n{frame.round(3).to_string(index=False)}')
    print('\ncoils by split\n', pd.read_csv(MANIFEST).groupby(['cls', 'split', 'coils']).size())


if __name__ == '__main__':
    main()
