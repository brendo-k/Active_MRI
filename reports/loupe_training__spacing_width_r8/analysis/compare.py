"""The frozen criteria and the tables of this report, from per-slice scores (written before any score of the new runs was read).

A network's score is its mean over the 1,938 val slices of the per-slice PSNR (dB) in the trainer's metric mask, each network with
the kernel it was trained with; contrasts are paired by seed. Two kinds of interval, neither of which enters the criteria:
  low, high             95% bootstrap over val volumes (2,000 draws) of the seed-mean slice difference: describes the volumes
  seed_low, seed_high   95% Student-t over the three seeds: describes the seeds

New runs (CoreHPC): results/width_<w>_s<seed>_scores.csv.gz. Reused runs (Yippee): null_region and average from
sense_mask__support_spacing_joint_r8, greedy_blue from sense_mask__greedy_blue_noise_joint_r8.

    python reports/loupe_training__spacing_width_r8/analysis/compare.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPORT = Path(__file__).resolve().parents[1]
RESULTS = REPORT / 'results'
SPACING = REPORT.parent / 'sense_mask__support_spacing_joint_r8' / 'results'
GREEDY = REPORT.parent / 'sense_mask__greedy_blue_noise_joint_r8' / 'results'
MANIFEST = REPORT.parents[1] / 'configs/datasets/fastmri_local_v1/manifest.csv'
SEEDS = (42, 43, 44)
NEW, REUSED = ('width_1.0px', 'width_1.5px'), {'null_region': SPACING, 'average': SPACING, 'greedy_blue': GREEDY}
GAIN, WIDTH, MACHINE = ('width_1.0px', 'null_region'), ('width_1.0px', 'width_1.5px'), ('width_1.5px', 'greedy_blue')
CONTRASTS = (GAIN, WIDTH, MACHINE, ('width_1.0px', 'average'), ('width_1.5px', 'null_region'), ('greedy_blue', 'null_region'),
             ('average', 'null_region'))
SUCCESS_BAR, FAILURE_BAR, WIDTH_BAR, MACHINE_BAR, BELOW_AVERAGE = 0.10, 0.05, 0.05, 0.05, 0.05
SSIM_BAR, SSIM_DROP, NEAR, SCORER_BAR = 0.80, 0.01, 0.03, 0.005
SMALL, MIN_STRATUM_SLICES = 0.25, 30


def load():
    frames = []
    for seed in SEEDS:
        for arm in NEW:
            frame = pd.read_csv(RESULTS / f'{arm}_s{seed}_scores.csv.gz')
            frames.append(frame[frame.width == arm.removeprefix('width_')].assign(arm=arm, seed=seed))
        for arm, folder in REUSED.items():
            frame = pd.read_csv(folder / f'{arm}_s{seed}_scores.csv.gz')
            frames.append(frame[frame.spacing == 'trained'].assign(arm=arm, seed=seed))
    scores = pd.concat(frames, ignore_index=True)
    slices = pd.read_csv(SPACING / 'kernel_slices.csv')
    slices = slices[slices.split == 'val'].set_index('key')
    scores = scores.join(slices[['volume', 'support_area']], on='key')
    manifest = pd.read_csv(MANIFEST).drop_duplicates('file').set_index('file')
    scores['scanner'] = scores.volume.map(manifest.model + ' ' + manifest.field)
    assert scores.support_area.notna().all() and scores.scanner.notna().all()
    assert (scores.groupby(['arm', 'seed']).key.nunique() == len(slices)).all() and len(scores) == len(slices) * 15
    assert (scores.groupby('key').samples.nunique() == 1).all(), 'arms differ in their sample counts'
    return scores


def by_network(scores, metric):
    return scores.pivot(index='key', columns=['arm', 'seed'], values=metric)


def per_seed(table, pair, keep=slice(None)):
    return [float((table[pair[0], seed] - table[pair[1], seed])[keep].mean()) for seed in SEEDS]


def seed_interval(values):
    half = stats.t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values))
    return float(np.mean(values) - half), float(np.mean(values) + half)


def volume_interval(difference, volume):
    groups = [difference[volume == name].to_numpy() for name in volume.unique()]
    rng = np.random.default_rng(0)
    means = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(2000)]
    return tuple(float(value) for value in np.percentile(means, [2.5, 97.5]))


def scorer_check():
    """greedy_blue_s42 scored on CoreHPC against its stored Yippee scores: mean and largest difference per slice, dB."""
    new = pd.read_csv(RESULTS / 'greedy_blue_s42_scores_corehpc.csv.gz')
    new = new[new.width == '1.5px'].set_index('key').psnr
    stored = pd.read_csv(GREEDY / 'greedy_blue_s42_scores.csv.gz')
    difference = new - stored[stored.spacing == 'trained'].set_index('key').psnr
    assert difference.notna().all()
    return {'mean_db': float(difference.mean()), 'largest_db': float(difference.abs().max()),
            'passed': bool(abs(difference.mean()) <= SCORER_BAR)}


def criteria(scores, table):
    gain, width, machine = (per_seed(table, pair) for pair in (GAIN, WIDTH, MACHINE))
    against_average = float(np.mean(per_seed(table, ('width_1.0px', 'average'))))
    g, w, m = (float(np.mean(values)) for values in (gain, width, machine))
    ssim = by_network(scores, 'ssim').mean()
    invalid = [f'{arm}_s{seed}' for arm in NEW for seed in SEEDS
               if ssim[arm, seed] < SSIM_BAR or ssim[arm, seed] < ssim['null_region', seed] - SSIM_DROP]
    machines_agree = abs(m) <= MACHINE_BAR
    success = machines_agree and not invalid and g >= SUCCESS_BAR and min(gain) > 0 and against_average >= -BELOW_AVERAGE
    failure = machines_agree and not invalid and g < FAILURE_BAR
    return {'gain_db': {'per_seed': gain, 'mean': g, 'seed_interval': seed_interval(gain)},
            'width_db': {'per_seed': width, 'mean': w, 'seed_interval': seed_interval(width)},
            'machine_db': {'per_seed': machine, 'mean': m, 'seed_interval': seed_interval(machine)},
            'against_average_db': against_average, 'machines_agree': machines_agree,
            'success': success, 'failure': failure, 'inconclusive': not (success or failure),
            'width_gets_the_credit': w >= WIDTH_BAR and min(width) > 0,
            'close_to': [name for name, value, bars in (('gain', g, (FAILURE_BAR, SUCCESS_BAR)), ('width', w, (WIDTH_BAR,)),
                                                        ('machine', abs(m), (MACHINE_BAR,)))
                         if any(abs(value - bar) <= NEAR for bar in bars)],
            'ssim': {f'{arm}_s{seed}': float(ssim[arm, seed]) for arm in (*NEW, *REUSED) for seed in SEEDS},
            'invalid_runs': invalid, 'scorer_check': scorer_check()}


def grouped(table, groups, volume):
    rows = []
    for name, keep in groups.items():
        for pair in CONTRASTS:
            seeds = per_seed(table, pair, keep)
            difference = sum(table[pair[0], seed] - table[pair[1], seed] for seed in SEEDS)[keep] / len(SEEDS)
            low, high = volume_interval(difference, volume[keep])
            seed_low, seed_high = seed_interval(seeds)
            rows.append({'group': name, 'slices': int(keep.sum()), 'volumes': volume[keep].nunique(), 'contrast': f'{pair[0]} - {pair[1]}',
                         **{f's{seed}': value for seed, value in zip(SEEDS, seeds)}, 'mean': float(np.mean(seeds)),
                         'low': low, 'high': high, 'seed_low': seed_low, 'seed_high': seed_high})
    return pd.DataFrame(rows)


def swapped_widths():
    """Pooled PSNR (dB) and mask statistics of every new network with both kernel widths; its own width is what it trained with."""
    frames = [pd.read_csv(RESULTS / f'{arm}_s{seed}_scores.csv.gz').assign(trained_with=arm.removeprefix('width_'), seed=seed)
              for arm in NEW for seed in SEEDS]
    columns = ['psnr', 'ssim', 'nmse', 'touching', 'low_density', 'follow']
    return pd.concat(frames).groupby(['trained_with', 'seed', 'width'])[columns].mean().reset_index()


def main():
    scores = load()
    table = by_network(scores, 'psnr')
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
    pooled = scores.groupby(['arm', 'seed'])[['psnr', 'ssim', 'nmse']].mean().reset_index()
    pooled.to_csv(RESULTS / 'pooled.csv', index=False, float_format='%.5f')
    protocol = scores.groupby(['protocol', 'arm', 'seed'])[['psnr', 'ssim', 'nmse']].mean().reset_index()
    protocol.to_csv(RESULTS / 'protocol_table.csv', index=False, float_format='%.5f')
    widths = swapped_widths()
    widths.to_csv(RESULTS / 'widths.csv', index=False, float_format='%.5f')
    print(json.dumps(result, indent=1))
    print(pooled.pivot(index='arm', columns='seed', values='psnr').round(3).to_string())
    print(widths.groupby(['trained_with', 'width']).mean(numeric_only=True).drop(columns='seed').round(4).to_string())
    print(contrasts.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
