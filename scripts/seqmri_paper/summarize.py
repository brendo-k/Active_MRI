"""Summary of the SeqMRI paper replication (reports/multistep_adaptivity__seqmri_paper_replication/).

    python scripts/seqmri_paper/summarize.py --results <report>/results --strata <report>/results/strata_test.csv \
        --out <report>/summary

Reads the score / ceiling / probe outputs of scripts/seqmri_paper/evaluate.py and writes summary.json and summary.md:
per-run means, paired contrasts with a volume-cluster bootstrap (resample the 49 test volumes with replacement, 10,000
draws, 95% percentile interval, a slice-weighted mean per draw), the same contrasts per acquisition stratum
(PD / PDFS, scanner, |angle| bin; field strength only if the split holds more than one; the test split is all 3T), the turning ceiling, both rotation probes, and the frozen criteria.
SSIM is x100 (the paper's units), PSNR in dB.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

SEEDS = (42, 43, 44)
DRAWS = 10_000
ANGLE_BINS = ((0, 5), (5, 10), (10, 15.01))
PAPER = {'L': 90.60, 'F': 91.07}


def load_score(results, name):
    d = np.load(results / f'{name}.npz', allow_pickle=True)
    return {'files': d['files'], 'slices': d['slices'], 'angles': d['angles'], 'ssim': 100 * d['ssim'],
            'psnr': d['psnr']}


def cluster_bootstrap(values, files, weights=None, draws=DRAWS, seed=0):
    """Mean of `values` (slice-weighted), with a 95% interval from resampling volumes."""
    names, inverse = np.unique(files, return_inverse=True)
    w = np.ones_like(values, dtype=float) if weights is None else weights
    sums = np.bincount(inverse, values * w, len(names))
    counts = np.bincount(inverse, w, len(names))
    picks = np.random.default_rng(seed).integers(0, len(names), (draws, len(names)))
    boot = sums[picks].sum(1) / counts[picks].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {'mean': float(sums.sum() / counts.sum()), 'lo': float(lo), 'hi': float(hi), 'volumes': len(names),
            'slices': int(len(values))}


def ratio_bootstrap(num, den, files, draws=DRAWS, seed=0):
    """sum(num) / sum(den) with a volume-cluster interval; num, den are per slice."""
    names, inverse = np.unique(files, return_inverse=True)
    n = np.bincount(inverse, num, len(names))
    d = np.bincount(inverse, den, len(names))
    picks = np.random.default_rng(seed).integers(0, len(names), (draws, len(names)))
    boot = n[picks].sum(1) / d[picks].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {'mean': float(n.sum() / d.sum()), 'lo': float(lo), 'hi': float(hi)}


def paired(a, b):
    assert (a['files'] == b['files']).all() and (a['slices'] == b['slices']).all(), 'slices must line up'
    return {m: a[m] - b[m] for m in ('ssim', 'psnr')}


def strata_labels(strata_csv, files, angles):
    meta = {}
    if strata_csv is not None and Path(strata_csv).exists():
        with open(strata_csv) as f:
            meta = {Path(r['file']).stem: r for r in csv.DictReader(f)}
    files = np.array([Path(str(f)).stem for f in files])
    labels = {}
    if meta:
        labels['acquisition'] = np.array([{'CORPD_FBK': 'PD', 'CORPDFS_FBK': 'PDFS'}.get(meta[f]['acquisition'],
                                                                                       meta[f]['acquisition'])
                                          for f in files])
        fields = {round(float(meta[f]['field_t']), 1) for f in files}
        if len(fields) > 1:
            labels['field'] = np.array([f"{round(float(meta[f]['field_t']), 1)}T" for f in files])
        labels['scanner'] = np.array([meta[f]['model'] for f in files])
    a = np.abs(angles)
    labels['abs_angle'] = np.array([next(f'{lo}-{min(hi, 15):.0f} deg' for lo, hi in ANGLE_BINS if lo <= x < hi)
                                    for x in a])
    return labels


def contrast_block(diff, files, labels):
    out = {'pooled': {m: cluster_bootstrap(diff[m], files) for m in diff}}
    for key, lab in labels.items():
        out[key] = {}
        for value in sorted(set(lab), key=lambda v: (0, float(v.split('-')[0])) if v[0].isdigit() else (1, v)):
            sel = lab == value
            out[key][value] = {m: cluster_bootstrap(diff[m][sel], files[sel]) for m in diff}
    return out


def probe_block(results, name):
    path = results / f'{name}.npz'
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True)
    files = d['files']
    steps = d['numerator'].shape[-1]
    out = {'aligned': [], 'anti': [], 'aligned_minus_anti': []}
    for t in range(steps):
        num, den = d['numerator'][:, :, t].sum(1), d['denominator'][:, :, t].sum(1)
        out['aligned'].append(ratio_bootstrap(num, den, files))
        if 'numerator_anti' in d:
            num_a, den_a = d['numerator_anti'][:, :, t].sum(1), d['denominator_anti'][:, :, t].sum(1)
            out['anti'].append(ratio_bootstrap(num_a, den_a, files))
            out['aligned_minus_anti'].append(_ratio_diff(num, den, num_a, den_a, files))
    return out


def _ratio_diff(num, den, num_a, den_a, files, draws=DRAWS, seed=0):
    names, inverse = np.unique(files, return_inverse=True)
    sums = [np.bincount(inverse, x, len(names)) for x in (num, den, num_a, den_a)]
    picks = np.random.default_rng(seed).integers(0, len(names), (draws, len(names)))
    boot = sums[0][picks].sum(1) / sums[1][picks].sum(1) - sums[2][picks].sum(1) / sums[3][picks].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {'mean': float(sums[0].sum() / sums[1].sum() - sums[2].sum() / sums[3].sum()), 'lo': float(lo),
            'hi': float(hi)}


def mask_sidedness(results, name):
    """Share of a final mask's samples (outside the preselected 16 x 16 centre) in the top half of centred k-space,
    over the three example slices of a score run; 0.5 = balanced, near 1 or 0 = one-sided (partial Fourier)."""
    masks = np.load(results / f'{name}.npz', allow_pickle=True)['example_masks'][:, -1].astype(float)
    masks[:, 56:72, 56:72] = 0
    top = masks[:, :64].sum((1, 2)) / masks.sum((1, 2))
    return {'top_half_share': [float(x) for x in top]}


def fmt(c, digits=2):
    return f"{c['mean']:+.{digits}f} [{c['lo']:+.{digits}f}, {c['hi']:+.{digits}f}]"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--strata', type=Path, default=None)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    r = args.results
    tilted = {(arm, s): load_score(r, f'{arm}_s{s}_rot__test_tilted') for arm in ('F', 'Fb', 'L') for s in SEEDS}
    up = {arm: load_score(r, f'{arm}_s42_up__test_upright') for arm in ('F', 'L')}
    up_tilted = {arm: load_score(r, f'{arm}_s42_up__test_tilted') for arm in ('F', 'L')}
    ref = tilted[('F', 42)]
    files = ref['files']
    labels = strata_labels(args.strata, files, ref['angles'])

    summary = {'runs': {}, 'contrasts': {}, 'upright': {}, 'ceiling': {}, 'probe': {}}
    for (arm, s), v in tilted.items():
        summary['runs'][f'{arm}_s{s}_rot'] = {m: float(v[m].mean()) for m in ('ssim', 'psnr')}
    for arm in ('F', 'L'):
        summary['runs'][f'{arm}_s42_up (upright test)'] = {m: float(up[arm][m].mean()) for m in ('ssim', 'psnr')}
        summary['runs'][f'{arm}_s42_up (tilted test)'] = {m: float(up_tilted[arm][m].mean()) for m in ('ssim', 'psnr')}

    for a, b in (('F', 'Fb'), ('F', 'L'), ('Fb', 'L')):
        per_seed = {s: paired(tilted[(a, s)], tilted[(b, s)]) for s in SEEDS}
        block = {f's{s}': {m: cluster_bootstrap(d[m], files) for m in d} for s, d in per_seed.items()}
        seed_mean = {m: np.mean([per_seed[s][m] for s in SEEDS], 0) for m in ('ssim', 'psnr')}
        block['seed_mean'] = contrast_block(seed_mean, files, labels)
        summary['contrasts'][f'{a}-{b}'] = block
    for name, (a, b) in {'F_up-L_up (upright test)': (up['F'], up['L']),
                         'F_up-L_up (tilted test)': (up_tilted['F'], up_tilted['L'])}.items():
        d = paired(a, b)
        summary['upright'][name] = {m: cluster_bootstrap(d[m], files) for m in d}

    c = np.load(r / 'L_s42_up__ceiling.npz', allow_pickle=True)
    c_labels = strata_labels(args.strata, c['files'], c['angles'])
    for x, y in (('aligned', 'fixed'), ('aligned', 'anti'), ('anti', 'fixed')):
        diff = {'ssim': 100 * (c[f'ssim_{x}'] - c[f'ssim_{y}']), 'psnr': c[f'psnr_{x}'] - c[f'psnr_{y}']}
        summary['ceiling'][f'{x}-{y}'] = contrast_block(diff, c['files'], c_labels)
    summary['ceiling']['means'] = {f'{m}_{cond}': float((100 if m == 'ssim' else 1) * c[f'{m}_{cond}'].mean())
                                   for m in ('ssim', 'psnr') for cond in ('fixed', 'aligned', 'anti')}

    for mode, suffix in (('turned', 'probe'), ('fixed', 'probe_fixedu')):
        summary['probe'][mode] = {f'{arm}_s{s}': probe_block(r, f'{arm}_s{s}_rot__{suffix}')
                                  for arm in ('F', 'Fb', 'L') for s in SEEDS}

    summary['mask_sidedness'] = {n: mask_sidedness(r, n) for n in
                                 [f'{arm}_s{s}_rot__test_tilted' for arm in ('F', 'Fb', 'L') for s in SEEDS]
                                 + ['F_s42_up__test_upright', 'L_s42_up__test_upright']}
    w_final = {arm: [summary['probe']['turned'][f'{arm}_s{s}']['aligned'][-1]['mean'] for s in SEEDS]
               for arm in ('F', 'Fb')}
    gaps = [f - b for f, b in zip(w_final['F'], w_final['Fb'])]
    fb = summary['contrasts']['F-Fb']
    fl = summary['contrasts']['F-L']['seed_mean']['pooled']['ssim']
    up_ssim = summary['runs']['L_s42_up (upright test)']['ssim']
    up_gap = summary['upright']['F_up-L_up (upright test)']['ssim']['mean']
    summary['criteria'] = {
        'C1 w gap F-Fb >= 0.3 mean and >= 0.2 every seed (frozen, turned thresholds)': {
            'per_seed': gaps, 'mean': float(np.mean(gaps)), 'met': bool(np.mean(gaps) >= 0.3 and min(gaps) >= 0.2)},
        'C2a F-Fb SSIM > 0 with interval above 0 in all 3 seeds': {
            'per_seed': {s: fb[f's{s}']['ssim'] for s in SEEDS},
            'met': all(fb[f's{s}']['ssim']['lo'] > 0 for s in SEEDS)},
        'C2b pooled F-L SSIM > 0 with interval above 0': {'value': fl, 'met': fl['lo'] > 0},
        'validity: L_up within 2 SSIM points of the paper 90.60': {
            'value': up_ssim, 'met': abs(up_ssim - PAPER['L']) <= 2},
        'validity: F_up-L_up same sign as the paper +0.47': {'value': up_gap, 'met': up_gap > 0},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1))
    (args.out / 'summary.md').write_text(markdown(summary))
    print((args.out / 'summary.md').read_text())


def markdown(s):
    lines = ['# Summary tables (generated by scripts/seqmri_paper/summarize.py)', '',
             'SSIM x100 and PSNR (dB): per-slice paper metrics on the 49-volume test split (1,851 slices); '
             'intervals: 95% volume-cluster bootstrap.', '', '## Per run', '', '| Run | SSIM x100 | PSNR (dB) |',
             '|---|---|---|']
    lines += [f"| {k} | {v['ssim']:.2f} | {v['psnr']:.2f} |" for k, v in s['runs'].items()]
    lines += ['', '## Paired contrasts on tilted test slices', '', '| Contrast | Seed | SSIM x100 | PSNR (dB) |',
              '|---|---|---|---|']
    for name, block in s['contrasts'].items():
        for seed in [f's{x}' for x in SEEDS]:
            lines.append(f"| {name} | {seed} | {fmt(block[seed]['ssim'])} | {fmt(block[seed]['psnr'])} |")
        pooled = block['seed_mean']['pooled']
        lines.append(f"| {name} | mean of seeds | {fmt(pooled['ssim'])} | {fmt(pooled['psnr'])} |")
    lines += ['', '## Contrasts by stratum (mean of the 3 seeds)', '',
              '| Contrast | Stratum | Value | Volumes / slices | SSIM x100 | PSNR (dB) |', '|---|---|---|---|---|---|']
    for name, block in s['contrasts'].items():
        for key, groups in block['seed_mean'].items():
            if key == 'pooled':
                continue
            for value, g in groups.items():
                lines.append(f"| {name} | {key} | {value} | {g['ssim']['volumes']} / {g['ssim']['slices']} | "
                             f"{fmt(g['ssim'])} | {fmt(g['psnr'])} |")
    lines += ['', '## Upright anchors (seed 42)', '', '| Contrast | SSIM x100 | PSNR (dB) |', '|---|---|---|']
    lines += [f"| {k} | {fmt(v['ssim'])} | {fmt(v['psnr'])} |" for k, v in s['upright'].items()]
    lines += ['', '## Turning ceiling (L_s42_up on tilted test slices)', '',
              '| Contrast | Stratum | Value | SSIM x100 | PSNR (dB) |', '|---|---|---|---|---|']
    for name, block in s['ceiling'].items():
        if name == 'means':
            continue
        lines.append(f"| {name} | pooled | | {fmt(block['pooled']['ssim'])} | {fmt(block['pooled']['psnr'])} |")
        for key, groups in block.items():
            if key == 'pooled':
                continue
            for value, g in groups.items():
                lines.append(f"| {name} | {key} | {value} | {fmt(g['ssim'])} | {fmt(g['psnr'])} |")
    lines += ['', '## Rotation probe w per step (0 = stays put, 1 = turns fully with the slice)', '',
              '| Thresholds | Run | Step | w (aligned) | w_anti | aligned - anti |', '|---|---|---|---|---|---|']
    for mode, runs in s['probe'].items():
        for run, block in runs.items():
            if block is None:
                continue
            for t, w in enumerate(block['aligned']):
                anti = fmt(block['anti'][t]) if block['anti'] else 'n/a'
                diff = fmt(block['aligned_minus_anti'][t]) if block['aligned_minus_anti'] else 'n/a'
                lines.append(f"| {mode} | {run} | {t + 1} | {fmt(w)} | {anti} | {diff} |")
    lines += ['', '## Mask sidedness (final mask, 3 example slices, centre square excluded)', '',
              '| Run | Share of samples in the top half of k-space |', '|---|---|']
    lines += [f"| {k} | {', '.join(f'{x:.2f}' for x in v['top_half_share'])} |" for k, v in s['mask_sidedness'].items()]
    lines += ['', '## Frozen criteria', '', '| Criterion | Value | Met |', '|---|---|---|']
    for name, c in s['criteria'].items():
        value = c.get('value', c.get('mean', c.get('per_seed')))
        if isinstance(value, dict) and 'mean' in value:
            value = fmt(value)
        elif isinstance(value, dict):
            value = '; '.join(f's{k}: {fmt(v)}' for k, v in value.items())
        elif isinstance(value, float):
            value = f'{value:.3f}'
        lines.append(f"| {name} | {value} | {'met' if c['met'] else 'not met'} |")
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()
