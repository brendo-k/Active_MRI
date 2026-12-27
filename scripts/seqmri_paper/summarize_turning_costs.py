"""Exploratory companion to summarize_turning.py: splits the cost of turning a map into centre hole, blur and direction,
from turning_costs.py (centre filled before the turn) and turning.py (centre emptied before the turn, "holed"). Also
repeats the part B contrasts without the slices any arm fails on (NMSE > 0.2 in any run).

    python scripts/seqmri_paper/summarize_turning_costs.py --results <report>/results \
        --strata <report>/results/strata_test.csv --out <report>/summary

Paired per-slice differences on the tilted test split; 95% volume-cluster bootstrap. PSNR in dB, SSIM x100.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from summarize import SEEDS, cluster_bootstrap, fmt, strata_labels
from summarize_turning import contrast

CONTRASTS = {
    'direction, holed bilinear (frozen part A)': ('holed_aligned', 'holed_anti'),
    'direction, filled bilinear': ('aligned_bilinear', 'anti_bilinear'),
    'direction, filled nearest': ('aligned_nearest', 'anti_nearest'),
    'hole cost (holed - filled, aligned bilinear)': ('holed_aligned', 'aligned_bilinear'),
    'hole cost (holed - filled, anti bilinear)': ('holed_anti', 'anti_bilinear'),
    'blur cost (bilinear - nearest, aligned)': ('aligned_bilinear', 'aligned_nearest'),
    'turned without blur or hole - unturned': ('aligned_nearest', 'fixed'),
    'there and back - unturned': ('there_and_back', 'fixed'),
}


def conditions(results, arm, seed):
    costs = np.load(results / f'{arm}_s{seed}_rot__turning_costs.npz', allow_pickle=True)
    holed = np.load(results / f'{arm}_s{seed}_rot__turning.npz', allow_pickle=True)
    for key in ('files', 'slices', 'angles'):
        assert np.array_equal(costs[key], holed[key]), (arm, seed, key)
    names = ('fixed', 'aligned_bilinear', 'anti_bilinear', 'aligned_nearest', 'anti_nearest', 'there_and_back')
    out = {(m, c): costs[f'{m}_{c}'] for m in ('ssim', 'psnr') for c in names}
    out.update({(m, f'holed_{c}'): holed[f'{m}_{c}'] for m in ('ssim', 'psnr') for c in ('aligned', 'anti')})
    out['unturned_mismatch_db'] = float(np.abs(costs['psnr_fixed'] - holed['psnr_fixed']).max())
    return out, costs['files'], costs['angles']


def difference(a, b, first, second):
    return {'ssim': 100 * (a['ssim', first] - b['ssim', second]), 'psnr': a['psnr', first] - b['psnr', second]}


def without_failed_slices(results):
    runs = {(arm, s): np.load(results / f'{arm}_s{s}_rot__test_tilted.npz', allow_pickle=True) for arm in ('L', 'T', 'An')
            for s in SEEDS}
    failed = np.any([r['nmse'] > 0.2 for r in runs.values()], axis=0)
    files = runs['L', 42]['files'][~failed]
    out = {'failed_slices': int(failed.sum())}
    for a, b in (('T', 'L'), ('T', 'An'), ('An', 'L')):
        mean = np.mean([runs[a, s]['psnr'] - runs[b, s]['psnr'] for s in SEEDS], axis=0)
        out[f'{a}-{b}'] = cluster_bootstrap(mean[~failed], files)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--strata', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    data = {}
    for arm in ('Fb', 'F', 'L', 'T'):
        for s in SEEDS:
            data[arm, s], files, angles = conditions(args.results, arm, s)
    labels = strata_labels(args.strata, files, angles)
    out = {'max_unturned_mismatch_db': max(d['unturned_mismatch_db'] for d in data.values())}
    for arm in ('Fb', 'F', 'L', 'T'):
        for name, (a, b) in CONTRASTS.items():
            out[f'{arm}: {name}'] = contrast({s: difference(data[arm, s], data[arm, s], a, b) for s in SEEDS}, files, labels)
    out['T turned nearest - L unturned'] = contrast(
        {s: difference(data['T', s], data['L', s], 'aligned_nearest', 'fixed') for s in SEEDS}, files, labels)
    out['T unturned - L unturned'] = contrast(
        {s: difference(data['T', s], data['L', s], 'fixed', 'fixed') for s in SEEDS}, files, labels)
    lines = ['# Turning costs, exploratory (scripts/seqmri_paper/summarize_turning_costs.py)', '',
             f"Largest per-slice unturned PSNR mismatch between the two scorers: {out['max_unturned_mismatch_db']:.4f} dB", '',
             '| Contrast | PSNR (dB), mean of seeds | Seeds 42 / 43 / 44 | SSIM x100 |', '|---|---|---|---|']
    strata = ['', '| Contrast | Group | PSNR (dB) | SSIM x100 |', '|---|---|---|---|']
    for name, block in out.items():
        if name.startswith('max_'):
            continue
        pooled = block['seed_mean']['pooled']
        seeds = ' / '.join(fmt(block[f's{s}']['psnr']) for s in SEEDS)
        lines.append(f"| {name} | {fmt(pooled['psnr'])} | {seeds} | {fmt(pooled['ssim'])} |")
        strata += [f"| {name} | {key} {value} | {fmt(g['psnr'])} | {fmt(g['ssim'])} |"
                   for key, vals in block['seed_mean'].items() if key != 'pooled' for value, g in vals.items()]
    kept = without_failed_slices(args.results)
    lines += ['', f"Part B without the {kept['failed_slices']} slices with NMSE > 0.2 in any run, PSNR (dB): "
              + '; '.join(f'{k} {fmt(v)}' for k, v in kept.items() if k != 'failed_slices')]
    out['without_failed_slices'] = kept
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'turning_costs.json').write_text(json.dumps(out, indent=1))
    (args.out / 'turning_costs.md').write_text('\n'.join(lines + strata) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
