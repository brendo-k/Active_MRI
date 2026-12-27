"""The frozen criteria and the tables of this report, from this folder's and the parent's per-slice scores.

A network's score is its mean over slices of the per-slice PSNR (dB) in the trainer's metric mask, each network with its own
evaluation masks; contrasts are paired by seed. Two kinds of interval, neither of which enters the criteria:
  low, high        95% bootstrap over val volumes (2,000 draws) of the seed-mean slice difference: describes the volumes
  seed_low, _high  95% Student-t over the three seeds: describes the seeds

    python reports/sense_mask__greedy_blue_noise_joint_r8/analysis/compare.py
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from common import ARMS, PARENT, RESULTS, SEEDS

MANIFEST = PARENT.parents[1] / 'configs/datasets/fastmri_local_v1/manifest.csv'
CONTRASTS = (('greedy_blue', 'null_region'), ('average', 'greedy_blue'), ('average', 'null_region'))
DRAW_BAR, KERNEL_BAR, SSIM_BAR, SSIM_DROP, NEAR = 0.10, 0.05, 0.80, 0.01, 0.03
SMALL, MIN_STRATUM_SLICES = 0.25, 30


def load():
    folder = {arm: RESULTS if arm == 'greedy_blue' else PARENT / 'results' for arm in ARMS}
    scores = pd.concat([pd.read_csv(folder[arm] / f'{arm}_s{seed}_scores.csv.gz').assign(arm=arm, seed=seed)
                        for arm in ARMS for seed in SEEDS], ignore_index=True)
    slices = pd.read_csv(PARENT / 'results' / 'kernel_slices.csv')
    slices = slices[slices.split == 'val'].set_index('key')
    scores = scores.join(slices[['volume', 'support_area']], on='key')
    manifest = pd.read_csv(MANIFEST).drop_duplicates('file').set_index('file')
    scores['scanner'] = scores.volume.map(manifest.model + ' ' + manifest.field)
    assert scores.support_area.notna().all() and scores.scanner.notna().all()
    assert (scores.groupby(['arm', 'seed', 'spacing']).key.nunique() == len(slices)).all()
    return scores


def as_trained(scores, metric='psnr'):
    return scores[scores.spacing == 'trained'].pivot(index='key', columns=['arm', 'seed'], values=metric)


def per_seed(table, first, second, keep=slice(None)):
    return [float((table[first, seed] - table[second, seed])[keep].mean()) for seed in SEEDS]


def seed_interval(values):
    half = stats.t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values))
    return float(np.mean(values) - half), float(np.mean(values) + half)


def volume_interval(difference, volume):
    groups = [difference[volume == name].to_numpy() for name in volume.unique()]
    rng = np.random.default_rng(0)
    means = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(2000)]
    return tuple(float(value) for value in np.percentile(means, [2.5, 97.5]))


def criteria(scores, table):
    draw, kernel = per_seed(table, 'greedy_blue', 'null_region'), per_seed(table, 'average', 'greedy_blue')
    d = float(np.mean(draw))
    outcome = {'drawing_method_earns_it': d >= DRAW_BAR and min(draw) > 0,
               'kernel_earns_it': d <= KERNEL_BAR and min(kernel) > 0,
               'shared': KERNEL_BAR < d < DRAW_BAR and min(draw) > 0 and min(kernel) > 0}
    ssim = as_trained(scores, 'ssim').mean()
    return {'draw_db': {'per_seed': draw, 'mean': d, 'seed_interval': seed_interval(draw)},
            'kernel_db': {'per_seed': kernel, 'mean': float(np.mean(kernel)), 'seed_interval': seed_interval(kernel)},
            **outcome, 'inconclusive': not any(outcome.values()),
            'close_to_a_boundary': [bar for bar in (KERNEL_BAR, DRAW_BAR) if abs(d - bar) <= NEAR],
            'ssim': {f'{arm}_s{seed}': float(ssim[arm, seed]) for arm in ARMS for seed in SEEDS},
            'invalid_runs': [f'greedy_blue_s{seed}' for seed in SEEDS if ssim['greedy_blue', seed] < SSIM_BAR
                             or ssim['greedy_blue', seed] < ssim['null_region', seed] - SSIM_DROP]}


def grouped(table, groups, volume):
    rows = []
    for name, keep in groups.items():
        for first, second in CONTRASTS:
            seeds = per_seed(table, first, second, keep)
            difference = sum(table[first, seed] - table[second, seed] for seed in SEEDS)[keep] / len(SEEDS)
            low, high = volume_interval(difference, volume[keep])
            seed_low, seed_high = seed_interval(seeds)
            rows.append({'group': name, 'slices': int(keep.sum()), 'volumes': volume[keep].nunique(), 'contrast': f'{first} - {second}',
                         **{f's{seed}': value for seed, value in zip(SEEDS, seeds)}, 'mean': float(np.mean(seeds)),
                         'low': low, 'high': high, 'seed_low': seed_low, 'seed_high': seed_high})
    return pd.DataFrame(rows)


def main():
    scores = load()
    table = as_trained(scores)
    info = scores.drop_duplicates('key').set_index('key').loc[table.index]
    result = criteria(scores, table)
    (RESULTS / 'criteria.json').write_text(json.dumps(result, indent=1) + '\n')
    groups = {'all': info.protocol.notna(), **{name: info.protocol == name for name in sorted(info.protocol.unique())},
              'object < 25% of FOV': info.support_area < SMALL}
    for (protocol, scanner), keys in info.groupby(['protocol', 'scanner']).groups.items():
        if len(keys) >= MIN_STRATUM_SLICES:
            groups[f'{protocol}, {scanner}'] = info.index.isin(keys) & info.protocol.notna()
    contrasts = grouped(table, groups, info.volume)
    contrasts.to_csv(RESULTS / 'contrasts.csv', index=False, float_format='%.4f')
    pooled = scores[scores.spacing.isin(['trained', 'blue', 'average'])].groupby(['arm', 'seed', 'spacing'])[['psnr', 'ssim', 'nmse']].mean()
    pooled.reset_index().to_csv(RESULTS / 'pooled.csv', index=False, float_format='%.5f')
    protocol = scores[scores.spacing == 'trained'].groupby(['protocol', 'arm', 'seed'])[['psnr', 'ssim', 'nmse']].mean()
    protocol.reset_index().to_csv(RESULTS / 'protocol_table.csv', index=False, float_format='%.5f')
    print(json.dumps(result, indent=1))
    print(pooled.reset_index().pivot_table(index=['arm', 'seed'], columns='spacing', values='psnr').round(3))
    print(contrasts.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
