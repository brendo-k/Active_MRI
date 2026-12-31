"""Paired PSNR / SSIM differences of each arm against a control, from the multistep scorer's per-slice files.

usage: python paired.py <out_stem> <control_npz> <arm_npz> [<arm_npz> ...]

Each per-slice value is the mean over the scorer's two mask draws. A difference is arm minus control on the same slice,
pooled over slices; its 95% interval comes from 10,000 bootstrap resamples of volumes (seed 0). Writes <out_stem>.json
and <out_stem>.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPS = 10_000


def load(path):
    z = np.load(path, allow_pickle=False)
    key = [f'{v}#{s}' for v, s in zip(z['volume'], z['slice_id'])]
    return {
        'name': Path(path).stem,
        'key': key,
        'volume': z['volume'],
        'psnr': z['psnr'].mean(axis=1),
        'ssim': z['ssim'].mean(axis=1),
    }


def volume_bootstrap(diff, volume, rng):
    volumes = np.unique(volume)
    sums = np.array([diff[volume == v].sum() for v in volumes])
    counts = np.array([(volume == v).sum() for v in volumes])
    picks = rng.integers(0, len(volumes), size=(REPS, len(volumes)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    out_stem, control_path, *arm_paths = sys.argv[1:]
    control = load(control_path)
    rows = []
    for path in arm_paths:
        arm = load(path)
        assert arm['key'] == control['key'], f'{arm["name"]} scores different slices from {control["name"]}'
        rng = np.random.default_rng(0)
        row = {'arm': arm['name'], 'control': control['name'], 'n_slices': len(arm['key']),
               'n_volumes': int(len(np.unique(arm['volume'])))}
        for metric in ('psnr', 'ssim'):
            diff = arm[metric] - control[metric]
            row[metric] = {'arm': float(arm[metric].mean()), 'control': float(control[metric].mean()),
                           'diff': float(diff.mean()), 'ci95': volume_bootstrap(diff, arm['volume'], rng),
                           'volumes_positive': int(sum(diff[arm['volume'] == v].mean() > 0 for v in np.unique(arm['volume'])))}
        rows.append(row)
    Path(f'{out_stem}.json').write_text(json.dumps(rows, indent=1) + '\n')
    lines = ['| Arm | PSNR (dB) | − control (dB) [95% CI] | volumes > 0 | SSIM | − control [95% CI] |', '|---|---|---|---|---|---|']
    for r in rows:
        p, s = r['psnr'], r['ssim']
        lines.append(f"| `{r['arm']}` | {p['arm']:.3f} | {p['diff']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] | "
                     f"{p['volumes_positive']}/{r['n_volumes']} | {s['arm']:.4f} | {s['diff']:+.4f} [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}] |")
    Path(f'{out_stem}.md').write_text(f"Control `{rows[0]['control']}`, {rows[0]['n_slices']} slices, {rows[0]['n_volumes']} volumes.\n\n" + '\n'.join(lines) + '\n')
    print(Path(f'{out_stem}.md').read_text())


if __name__ == '__main__':
    main()
