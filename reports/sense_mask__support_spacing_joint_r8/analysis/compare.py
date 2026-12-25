"""The frozen criteria and the tables of sense_mask__support_spacing_joint_r8, from results/<network>_scores.csv.gz.

A network's score is its mean over slices of the per-slice PSNR (dB) in the trainer's metric mask; contrasts are paired by
seed. "As trained" = each network with its own evaluation mask. Small objects = oracle support under 25% of the field of
view (results/kernel_slices.csv). Intervals: 95%, bootstrap over volumes (2,000 draws) of the seed-mean slice difference;
they describe the val volumes, not the seeds, and do not enter the criteria.

    python reports/sense_mask__support_spacing_joint_r8/analysis/compare.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / 'results'
MANIFEST = Path(__file__).resolve().parents[3] / 'configs/datasets/fastmri_local_v1/manifest.csv'
SEEDS = (42, 43, 44)
ARMS = ('own', 'average', 'other', 'null_region')
SMALL = 0.25
BAR, SMALL_BAR, STOP_BAR, SSIM_BAR, SSIM_DROP = 0.10, 0.15, 0.05, 0.80, 0.01
MIN_STRATUM_SLICES = 30
CONTRASTS = (('own', 'average'), ('own', 'other'), ('own', 'null_region'), ('average', 'null_region'))


def load():
    frames = [pd.read_csv(RESULTS / f'{arm}_s{seed}_scores.csv.gz').assign(arm=arm, seed=seed) for arm in ARMS for seed in SEEDS]
    scores = pd.concat(frames, ignore_index=True)
    slices = pd.read_csv(RESULTS / 'kernel_slices.csv')
    slices = slices[slices.split == 'val'].set_index('key')
    scores = scores.join(slices[['volume', 'support_area']], on='key')
    manifest = pd.read_csv(MANIFEST).drop_duplicates('file').set_index('file')
    scores['scanner'] = scores.volume.map(manifest.model + ' ' + manifest.field)
    assert scores.support_area.notna().all() and scores.scanner.notna().all()
    assert (scores.groupby(['arm', 'seed', 'spacing']).key.nunique() == len(slices)).all()
    return scores


def as_trained(scores, metric='psnr'):
    """[slices x (arm, seed)] of the networks with their own evaluation masks."""
    return scores[scores.spacing == 'trained'].pivot(index='key', columns=['arm', 'seed'], values=metric)


def per_seed(table, first, second, keep=slice(None)):
    return [float((table[first, seed] - table[second, seed])[keep].mean()) for seed in SEEDS]


def swap(scores, arm, spacing, keep=None):
    """Per seed: `arm`'s networks with their own masks minus the same networks with `spacing`'s masks."""
    part = scores[scores.arm == arm].pivot(index='key', columns=['spacing', 'seed'], values='psnr')
    part = part if keep is None else part[keep.reindex(part.index)]
    return [float((part['trained', seed] - part[spacing, seed]).mean()) for seed in SEEDS]


def interval(difference, volume):
    groups = [difference[volume == name].to_numpy() for name in volume.unique()]
    rng = np.random.default_rng(0)
    means = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(2000)]
    return [float(value) for value in np.percentile(means, [2.5, 97.5])]


def rule(gain, bar, swap_gain=None):
    met = np.mean(gain) >= bar and min(gain) > 0 and (swap_gain is None or min(swap_gain) > 0)
    return {'per_seed_db': gain, 'mean_db': float(np.mean(gain)), 'bar_db': bar, 'own_minus_average_mask_db': swap_gain, 'met': bool(met)}


def criteria(scores, table, small):
    result = {
        'adapting_helps': rule(per_seed(table, 'own', 'average'), BAR, swap(scores, 'own', 'average')),
        'helps_small_objects': rule(per_seed(table, 'own', 'average', small), SMALL_BAR, swap(scores, 'own', 'average', small)),
        'really_this_patient': rule(per_seed(table, 'own', 'other'), BAR),
        'beats_the_baseline': rule(per_seed(table, 'own', 'null_region'), BAR),
    }
    stop = result['adapting_helps']['mean_db'] < STOP_BAR and not result['helps_small_objects']['met']
    result['stop_at_r8'] = {'mean_db': result['adapting_helps']['mean_db'], 'bar_db': STOP_BAR, 'met': bool(stop)}
    result['inconclusive'] = {'met': not any(entry['met'] for entry in result.values())}
    ssim = as_trained(scores, 'ssim').mean()
    result['invalid_runs'] = [f'{arm}_s{seed}' for arm in ARMS[:3] for seed in SEEDS
                              if ssim[arm, seed] < SSIM_BAR or ssim[arm, seed] < ssim['null_region', seed] - SSIM_DROP]
    return result


def grouped(table, groups, volume):
    rows = []
    for name, keep in groups.items():
        for first, second in CONTRASTS:
            seeds = per_seed(table, first, second, keep)
            difference = sum(table[first, seed] - table[second, seed] for seed in SEEDS)[keep] / len(SEEDS)
            low, high = interval(difference, volume[keep])
            rows.append({'group': name, 'slices': int(keep.sum()), 'volumes': volume[keep].nunique(), 'contrast': f'{first} - {second}',
                         **{f's{seed}': value for seed, value in zip(SEEDS, seeds)}, 'mean': float(np.mean(seeds)), 'low': low, 'high': high})
    return pd.DataFrame(rows)


def main():
    scores = load()
    table = as_trained(scores)
    info = scores.drop_duplicates('key').set_index('key').loc[table.index]
    small = info.support_area < SMALL
    result = criteria(scores, table, small)
    (RESULTS / 'criteria.json').write_text(json.dumps(result, indent=1) + '\n')

    groups = {'all': info.protocol.notna(), **{name: info.protocol == name for name in sorted(info.protocol.unique())},
              'object < 25% of FOV': small, 'object 25-40%': (info.support_area >= SMALL) & (info.support_area < 0.4),
              'object >= 40%': info.support_area >= 0.4}
    for (protocol, scanner), keys in info.groupby(['protocol', 'scanner']).groups.items():
        if len(keys) >= MIN_STRATUM_SLICES:
            groups[f'{protocol}, {scanner}'] = info.index.isin(keys) & info.protocol.notna()
    contrasts = grouped(table, groups, info.volume)
    contrasts.to_csv(RESULTS / 'contrasts.csv', index=False, float_format='%.4f')

    pooled = scores.groupby(['arm', 'seed', 'spacing'])[['psnr', 'ssim', 'nmse']].mean().reset_index()
    pooled.to_csv(RESULTS / 'pooled.csv', index=False, float_format='%.5f')
    protocol = scores[scores.spacing == 'trained'].groupby(['protocol', 'arm', 'seed'])[['psnr', 'ssim', 'nmse']].mean().reset_index()
    protocol.to_csv(RESULTS / 'protocol_table.csv', index=False, float_format='%.5f')

    print(json.dumps(result, indent=1))
    print(pooled.pivot_table(index=['arm', 'seed'], columns='spacing', values='psnr').round(3))
    print(pooled[pooled.spacing == 'trained'].pivot(index='arm', columns='seed', values='ssim').round(4))
    print(contrasts.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
