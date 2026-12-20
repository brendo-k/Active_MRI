"""E2 contrasts and frozen criteria 1, 2 and 4: L_route - L_shared by route stratum, per seed and as the seed mean, on the
val and test splits, beside the references (F_white_s42, L_white_s42..44 of Stage 1, rescored by the same scorer).

Every readout is PSNR in dB inside the trainer's apodized metric mask, per slice, averaged over the 8 coin-flip draw seeds,
paired across runs on the same slices and draws. A stratum's number is the slice-weighted mean with a 95% CI from
resampling whole volumes (10,000 draws, `cluster_bootstrap`). The route stratum is each volume's extent route from the
route census (`route1` = 198 acquired columns x 320 rows, the Aera 198-line 640-readout protocol; `other` = the rest);
scanner, field, coils and readout come from the manifest, and grid fill (the fraction of the 320 x 320 grid with acquired
k-space, configs/datasets/fastmri_local_v1/flair_strata.csv) in three bins chosen after seeing the data: < 0.55,
0.55-0.65 (holds route 1 at 0.62) and >= 0.65 (224-256 lines with a 640 readout).

    python reports/multistep_adaptivity__extent_routed_loupe/analysis/contrasts.py \
        --scores reports/multistep_adaptivity__extent_routed_loupe/scores \
        --census reports/multistep_adaptivity__extent_routed_loupe/results/route_census_local.csv \
        --out reports/multistep_adaptivity__extent_routed_loupe/results/contrasts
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

SEEDS = (42, 43, 44)
SPLITS = ('val', 'test')
BOOTSTRAP_DRAWS = 10_000
METRICS = ('psnr', 'ssim', 'nmse')
FACTORS = ('route', 'scanner', 'field', 'coils', 'readout', 'grid_fill')
GRID_FILL_BINS = ((0.55, '<0.55'), (0.65, '0.55-0.65'), (float('inf'), '>=0.65'))
CRITERIA = {
    1: {'split': 'val', 'stratum': 'route1', 'pass': 0.40, 'fail': 0.15},
    2: {'split': 'val', 'stratum': 'other', 'pass': -0.05, 'fail': -0.10},
    4: {'split': 'test', 'stratum': 'route1', 'pass': 0.25, 'fail': 0.10},
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--census', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='output stem: <out>.json and <out>.md')
    return parser.parse_args()


def grid_fill_bin(value):
    return next(label for edge, label in GRID_FILL_BINS if value < edge)


def volume_strata(census_path):
    with open(REPO / 'configs' / 'datasets' / 'fastmri_local_v1' / 'manifest.csv') as f:
        manifest = {row['file']: row for row in csv.DictReader(f)}
    with open(census_path) as f:
        census = {row['file']: row for row in csv.DictReader(f)}
    with open(REPO / 'configs' / 'datasets' / 'fastmri_local_v1' / 'flair_strata.csv') as f:
        grid_fill = {row['file']: float(row['grid_fill']) for row in csv.DictReader(f)}
    strata = {}
    for name, row in census.items():
        header = manifest[name]
        strata[name] = {'route': f"route{row['route']}" if row['route'] == '1' else 'other',
                        'scanner': header['model'], 'field': header['field'],
                        'coils': header['coils'], 'readout': header['readout'],
                        'grid_fill': grid_fill_bin(grid_fill[name])}
    return strata


def load(scores, name):
    data = np.load(scores / f'{name}.npz', allow_pickle=True)
    summary = json.loads((scores / f'{name}.json').read_text())
    return {'index': data['dataset_index'], 'volume': data['volume'], 'condition': data['condition'],
            **{metric: data[metric].mean(axis=1) for metric in METRICS},
            'guards': summary.get('guards', {}), 'slices': summary['slices']}


def summarise(values, volume, condition, select):
    stats = cluster_bootstrap(values[select], volume[select], condition[select], draws=BOOTSTRAP_DRAWS)
    return {'mean': stats['mean'], 'ci95': stats['ci95'], 'n_volumes': stats['n_volumes'], 'n_slices': stats['n_slices']}


def stratified(values, volume, condition, strata):
    entry = {'pooled': summarise(values, volume, condition, np.ones(len(values), bool))}
    for factor in FACTORS:
        labels = np.array([strata[v][factor] for v in volume])
        entry[factor] = {level: summarise(values, volume, condition, labels == level) for level in sorted(set(labels))}
    return entry


def verdict(number, rule, seed_means, ci_low):
    if number < rule['fail']:
        return 'FAIL'
    if number >= rule['pass'] and all(m > 0 for m in seed_means) and (ci_low is None or ci_low > 0):
        return 'PASS'
    return 'INCONCLUSIVE'


def split_result(scores, split, strata):
    runs = {f'{arm}_s{seed}': f'{arm}_s{seed}__{split}' for arm in ('L_shared', 'L_route', 'L_white') for seed in SEEDS}
    runs['F_white_s42'] = f'F_white_s42__{split}'
    data = {label: load(scores, name) for label, name in runs.items() if (scores / f'{name}.npz').exists()}
    reference = data['L_shared_s42']
    for label, d in data.items():
        if not np.array_equal(d['index'], reference['index']):
            raise SystemExit(f'{label} ({split}) was scored on different slices')
    volume, condition = reference['volume'], reference['condition']

    readouts = {label: {metric: stratified(d[metric], volume, condition, strata) for metric in METRICS}
                for label, d in data.items()}
    psnr = {label: d['psnr'] for label, d in data.items()}
    diffs = {}
    for seed in SEEDS:
        diffs[f'L_route_s{seed} - L_shared_s{seed}'] = psnr[f'L_route_s{seed}'] - psnr[f'L_shared_s{seed}']
    diffs['L_route - L_shared, seed mean'] = np.mean([diffs[f'L_route_s{s} - L_shared_s{s}'] for s in SEEDS], axis=0)
    for seed in SEEDS:
        if f'L_white_s{seed}' in psnr:
            diffs[f'L_shared_s{seed} - L_white_s{seed} (Stage 1)'] = psnr[f'L_shared_s{seed}'] - psnr[f'L_white_s{seed}']
    if 'F_white_s42' in psnr:
        diffs['F_white_s42 - L_white_s42 (Stage 1)'] = psnr['F_white_s42'] - psnr['L_white_s42']
        diffs['F_white_s42 - L_shared, seed mean'] = np.mean([psnr['F_white_s42'] - psnr[f'L_shared_s{s}']
                                                             for s in SEEDS], axis=0)
        diffs['L_route - F_white_s42, seed mean'] = np.mean([psnr[f'L_route_s{s}'] - psnr['F_white_s42']
                                                            for s in SEEDS], axis=0)
    contrasts = {name: stratified(diff, volume, condition, strata) for name, diff in diffs.items()}
    route1 = np.array([strata[v]['route'] == 'route1' for v in volume])
    per_volume = {name: {v: float(diff[volume == v].mean()) for v in np.unique(volume[route1])}
                  for name, diff in diffs.items()}
    guards = {label: d['guards'] for label, d in data.items()}
    return {'runs': sorted(data), 'slices': reference['slices'], 'readouts': readouts, 'contrasts': contrasts,
            'route1_per_volume': per_volume, 'guards': guards}


def criteria(result):
    verdicts = {}
    for number, rule in CRITERIA.items():
        entry = result[rule['split']]['contrasts']
        stratum = entry['L_route - L_shared, seed mean']['route'][rule['stratum']]
        seed_means = [entry[f'L_route_s{s} - L_shared_s{s}']['route'][rule['stratum']]['mean'] for s in SEEDS]
        ci_low = stratum['ci95'][0] if number == 1 else None
        if number == 2:
            seed_means = [1.0]
        verdicts[number] = {'split': rule['split'], 'stratum': rule['stratum'], 'seed_mean': stratum['mean'],
                            'ci95': stratum['ci95'],
                            'per_seed': [entry[f'L_route_s{s} - L_shared_s{s}']['route'][rule['stratum']]['mean']
                                         for s in SEEDS],
                            'verdict': verdict(stratum['mean'], rule, seed_means, ci_low)}
    contrasts = result['val']['contrasts']
    if 'F_white_s42 - L_white_s42 (Stage 1)' in contrasts:
        gain = contrasts['L_route - L_shared, seed mean']['route']['route1']['mean']
        gap = contrasts['F_white_s42 - L_white_s42 (Stage 1)']['route']['route1']['mean']
        verdicts['recovered_fraction_val_route1'] = gain / gap
    return verdicts


def cell(stats):
    return f"{stats['mean']:+.3f} [{stats['ci95'][0]:+.3f}, {stats['ci95'][1]:+.3f}] ({stats['n_volumes']})"


def markdown(result):
    lines = ['PSNR differences in dB: slice-weighted mean over each stratum, 8 draws per slice, [95% volume bootstrap CI] '
             '(volumes). `route1` = 198 acquired columns x 320 rows (Aera 198-line, 640-readout FLAIR).', '']
    lines += ['**Frozen criteria 1, 2, 4** (criterion 3, the right share, is `side_share.py`\'s)', '',
              '| # | Split, stratum | seed mean [95% CI] | per seed (42, 43, 44) | verdict |', '|---|---|---|---|---|']
    for number in (1, 2, 4):
        c = result['criteria'][number]
        lines.append(f"| {number} | {c['split']} {c['stratum']} | {c['seed_mean']:+.3f} [{c['ci95'][0]:+.3f}, "
                     f"{c['ci95'][1]:+.3f}] | {', '.join(f'{m:+.3f}' for m in c['per_seed'])} | {c['verdict']} |")
    if 'recovered_fraction_val_route1' in result['criteria']:
        lines += ['', f"Share of F's lead recovered on val route1: (L_route - L_shared, seed mean) / (F_white_s42 - "
                      f"L_white_s42) = {result['criteria']['recovered_fraction_val_route1']:.2f}"]
    for split in SPLITS:
        r = result[split]
        lines += ['', f"## {split} ({r['slices']['count']} slices)", '']
        for factor in FACTORS:
            levels = sorted(next(iter(r['contrasts'].values()))[factor])
            lines += [f'**By {factor}**', '', '| Contrast | pooled | ' + ' | '.join(levels) + ' |',
                      '|---|---|' + '---|' * len(levels)]
            for name, entry in r['contrasts'].items():
                lines.append(f'| {name} | {cell(entry["pooled"])} | ' +
                             ' | '.join(cell(entry[factor][level]) for level in levels) + ' |')
            lines.append('')
        volumes = sorted(next(iter(r['route1_per_volume'].values())))
        lines += ['**route1 volumes, one by one** (dB, mean over the volume\'s slices)', '',
                  '| Contrast | ' + ' | '.join(v.removeprefix('file_brain_AXFLAIR_').removesuffix('.h5') for v in volumes)
                  + ' |', '|---|' + '---|' * len(volumes)]
        for name, values in r['route1_per_volume'].items():
            lines.append(f'| {name} | ' + ' | '.join(f'{values[v]:+.2f}' for v in volumes) + ' |')
        lines += ['', '**Readouts** (mean [95% CI] (volumes); PSNR dB, SSIM)', '',
                  '| Run | PSNR pooled | PSNR route1 | PSNR other | SSIM pooled | realised fraction OK |',
                  '|---|---|---|---|---|---|']
        for label, readout in r['readouts'].items():
            guard = r['guards'][label].get('realised_fraction_within_0.002')
            lines.append(f"| {label} | {cell(readout['psnr']['pooled'])} | {cell(readout['psnr']['route']['route1'])} | "
                         f"{cell(readout['psnr']['route']['other'])} | {readout['ssim']['pooled']['mean']:.4f} | {guard} |")
    return '\n'.join(lines) + '\n'


def main():
    args = parse_args()
    strata = volume_strata(args.census)
    result = {split: split_result(args.scores, split, strata) for split in SPLITS}
    result['criteria'] = criteria(result)
    result['strata'] = strata
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
    text = markdown(result)
    args.out.with_suffix('.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
