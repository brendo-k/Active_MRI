"""Summary of reports/multistep_adaptivity__mask_turning_value: part A (existing masks turned by +θ / -θ) and part B
(LOUPE trained with its map turned by the known tilt) against the frozen criteria.

    python scripts/seqmri_paper/summarize_turning.py --results <report>/results --strata <report>/results/strata_test.csv \
        --out <report>/summary

Paired per-slice differences on the tilted test split; 95% volume-cluster bootstrap (summarize.py). PSNR in dB, SSIM x100.
Part B contrasts appear once every seed of both their arms is scored.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from summarize import SEEDS, cluster_bootstrap, contrast_block, fmt, load_score, paired, strata_labels

BAR_DB = 0.10
PARKED_L_SSIM = {42: 94.78, 43: 94.77, 44: 94.79}


def verdict(per_seed, mean):
    clears = mean >= BAR_DB
    if clears and all(c['lo'] > 0 for c in per_seed):
        return 'met'
    return 'inconclusive' if clears else 'not met'


def contrast(per_seed, files, labels):
    mean = {m: np.mean([per_seed[s][m] for s in SEEDS], 0) for m in ('ssim', 'psnr')}
    return {**{f's{s}': {m: cluster_bootstrap(per_seed[s][m], files) for m in mean} for s in SEEDS},
            'seed_mean': contrast_block(mean, files, labels)}


def turning(results, arm, seed, a, b):
    d = np.load(results / f'{arm}_s{seed}_rot__turning.npz', allow_pickle=True)
    return {'ssim': 100 * (d[f'ssim_{a}'] - d[f'ssim_{b}']), 'psnr': d[f'psnr_{a}'] - d[f'psnr_{b}']}


def criterion(block):
    per_seed = [block[f's{s}']['psnr'] for s in SEEDS]
    mean = block['seed_mean']['pooled']['psnr']
    return {'mean': mean, 'per_seed': per_seed, 'verdict': verdict(per_seed, mean['mean'])}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--strata', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    r = args.results
    control = {s: load_score(r, f'L_s{s}_rot__test_tilted') for s in SEEDS}
    files, angles = control[42]['files'], control[42]['angles']
    labels = strata_labels(args.strata, files, angles)
    out = {'health_L_ssim': {s: float(control[s]['ssim'].mean()) for s in SEEDS}, 'A': {}, 'B': {}, 'criteria': {}}
    out['health_ok'] = all(abs(out['health_L_ssim'][s] - PARKED_L_SSIM[s]) <= 0.05 for s in SEEDS)
    for arm in ('Fb', 'F', 'L'):
        for a, b in (('aligned', 'anti'), ('aligned', 'fixed')):
            out['A'][f'{arm}: {a}-{b}'] = contrast({s: turning(r, arm, s, a, b) for s in SEEDS}, files, labels)
    out['criteria']['A: Fb aligned-anti PSNR'] = criterion(out['A']['Fb: aligned-anti'])
    arms = [arm for arm in ('T', 'An') if all((r / f'{arm}_s{s}_rot__test_tilted.npz').exists() for s in SEEDS)]
    if 'T' in arms:
        trained = {(arm, s): load_score(r, f'{arm}_s{s}_rot__test_tilted') for arm in arms for s in SEEDS}
        trained.update({('L', s): control[s] for s in SEEDS})
        for a, b in (('T', 'L'), ('T', 'An'), ('An', 'L')) if 'An' in arms else (('T', 'L'),):
            out['B'][f'{a}-{b}'] = contrast({s: paired(trained[(a, s)], trained[(b, s)]) for s in SEEDS}, files, labels)
        out['B_means'] = {f'{arm}_s{s}': {m: float(v[m].mean()) for m in ('ssim', 'psnr')}
                          for (arm, s), v in trained.items()}
        out['criteria']['B: T-L PSNR'] = criterion(out['B']['T-L'])
    lines = ['# Summary (scripts/seqmri_paper/summarize_turning.py)', '',
             'Tilted test split; PSNR in dB, SSIM x100; [95% volume-cluster bootstrap].', '',
             f"L rescored SSIM x100: {out['health_L_ssim']}; within 0.05 of the parked report: {out['health_ok']}", '',
             '| Criterion (mean >= +0.10 dB and every seed interval above 0) | Mean of seeds | Seeds 42 / 43 / 44 | Verdict |',
             '|---|---|---|---|']
    lines += [f"| {k} | {fmt(c['mean'])} | {' / '.join(fmt(x) for x in c['per_seed'])} | {c['verdict']} |"
              for k, c in out['criteria'].items()]
    if 'B_means' in out:
        lines += ['', '| Run | SSIM x100 | PSNR (dB) |', '|---|---|---|']
        lines += [f"| {k} | {v['ssim']:.2f} | {v['psnr']:.2f} |" for k, v in out['B_means'].items()]
    lines += ['', '| Part | Contrast | Group | SSIM x100 | PSNR (dB) |', '|---|---|---|---|---|']
    for part in ('A', 'B'):
        for name, block in out[part].items():
            groups = {f's{s}': block[f's{s}'] for s in SEEDS}
            groups['mean of seeds'] = block['seed_mean']['pooled']
            groups.update({f'{key} {value}': g for key, vals in block['seed_mean'].items() if key != 'pooled'
                           for value, g in vals.items()})
            lines += [f"| {part} | {name} | {k} | {fmt(g['ssim'])} | {fmt(g['psnr'])} |" for k, g in groups.items()]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'summary.json').write_text(json.dumps(out, indent=1))
    (args.out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
