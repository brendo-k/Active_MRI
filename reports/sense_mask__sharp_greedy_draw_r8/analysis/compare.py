"""The frozen criteria and the tables of this report, from this folder's and the reused arms' per-slice scores.

A network's score is its mean over slices of the per-slice PSNR (dB) in the trainer's metric mask, each network with its own
evaluation masks; contrasts are paired by seed. Two kinds of interval, neither of which enters the criteria:
  low, high        95% bootstrap over val volumes (2,000 draws) of the seed-mean slice difference: describes the volumes
  seed_low, _high  95% Student-t over the three seeds: describes the seeds

    python reports/sense_mask__sharp_greedy_draw_r8/analysis/compare.py
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from common import ARMS, RESULTS, SEEDS, SPACING, STORED

MANIFEST = SPACING.parents[1] / 'configs/datasets/fastmri_local_v1/manifest.csv'
CONTRASTS = (('greedy_sharp', 'null_region'), ('average', 'greedy_sharp'), ('greedy_sharp', 'greedy_blue'))
BAR, SSIM_BAR, SSIM_DROP, NEAR = 0.10, 0.80, 0.01, 0.03
SMALL, MIN_STRATUM_SLICES = 0.25, 30


def load():
    scores = pd.concat([pd.read_csv(STORED.get(arm, RESULTS) / f'{arm}_s{seed}_scores.csv.gz').assign(arm=arm, seed=seed)
                        for arm in ARMS for seed in SEEDS], ignore_index=True)
    slices = pd.read_csv(SPACING / 'results' / 'kernel_slices.csv')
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
    contrasts = {f'{first} - {second}': per_seed(table, first, second) for first, second in CONTRASTS}
    gain, shape = contrasts['greedy_sharp - null_region'], contrasts['average - greedy_sharp']
    e = float(np.mean(gain))
    outcome = {'sharpness_is_enough': e >= BAR and min(gain) > 0, 'shape_matters_in_training': e < BAR and min(shape) > 0}
    ssim = as_trained(scores, 'ssim').mean()
    return {**{name: {'per_seed': values, 'mean': float(np.mean(values)), 'seed_interval': seed_interval(values)}
               for name, values in contrasts.items()},
            **outcome, 'inconclusive': not any(outcome.values()), 'close_to_the_bar': abs(e - BAR) <= NEAR,
            'ssim': {f'{arm}_s{seed}': float(ssim[arm, seed]) for arm in ARMS for seed in SEEDS},
            'invalid_runs': [f'greedy_sharp_s{seed}' for seed in SEEDS if ssim['greedy_sharp', seed] < SSIM_BAR
                             or ssim['greedy_sharp', seed] < ssim['null_region', seed] - SSIM_DROP]}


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
    pooled = scores[scores.spacing.isin(['trained', 'sharp', 'blue', 'average'])].groupby(['arm', 'seed', 'spacing'])[['psnr', 'ssim', 'nmse']].mean()
    pooled.reset_index().to_csv(RESULTS / 'pooled.csv', index=False, float_format='%.5f')
    protocol = scores[scores.spacing == 'trained'].groupby(['protocol', 'arm', 'seed'])[['psnr', 'ssim', 'nmse']].mean()
    protocol.reset_index().to_csv(RESULTS / 'protocol_table.csv', index=False, float_format='%.5f')
    print(json.dumps(result, indent=1))
    print(pooled.reset_index().pivot_table(index=['arm', 'seed'], columns='spacing', values='psnr').round(3))
    print(contrasts.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
