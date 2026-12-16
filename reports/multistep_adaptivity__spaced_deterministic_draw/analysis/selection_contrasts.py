"""Readouts and paired contrasts of selection-rule scores (eval_multistep_adaptivity.py `score` outputs).

A readout is NAME[:fixed|:random] of a score file <scores>/<NAME>.npz: `fixed` takes draw seed 0 (the deterministic
mask of a blue_noise / capped sampler), `random` the mean over the other draw seeds (default). Per readout: PSNR /
SSIM / NMSE means with a 95% volume-cluster bootstrap CI, the spread of PSNR over draws (SD of the per-draw means), and
the realised sampled fraction of acquired k-space. Per contrast A-B: the paired per-slice difference, same CI.

    python reports/multistep_adaptivity__spaced_deterministic_draw/analysis/selection_contrasts.py \
        --scores <dir> --readout L=L_fscr1__bernoulli --readout Lb=L_fscr1__blue_noise:fixed --contrast Lb-L --out x.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from activemri.utils.multistep import FIXED_DRAW, cluster_bootstrap  # noqa: E402

METRICS = ('psnr', 'ssim', 'nmse')
BOOTSTRAP_DRAWS = 10_000


def load(scores, spec):
    name, _, mode = spec.partition(':')
    mode = mode or 'random'
    z = np.load(scores / f'{name}.npz', allow_pickle=True)
    seeds = z['draw_seeds']
    columns = seeds == FIXED_DRAW if mode == 'fixed' else seeds != FIXED_DRAW
    if mode not in ('fixed', 'random') or not columns.any():
        raise SystemExit(f'{spec}: draw seeds {seeds.tolist()} hold no {mode} draw')
    return {'index': z['dataset_index'], 'volume': z['volume'], 'condition': z['condition'],
            'draws': int(columns.sum()),
            **{m: z[m][:, columns] for m in (*METRICS, 'realised_fraction')}}


def readout(data):
    summary = {m: cluster_bootstrap(data[m].mean(1), data['volume'], data['condition'], draws=BOOTSTRAP_DRAWS)
               for m in METRICS}
    per_draw = np.nanmean(data['psnr'], axis=0)
    summary['psnr_sd_over_draws'] = float(per_draw.std(ddof=1)) if len(per_draw) > 1 else 0.0
    summary['draws'] = data['draws']
    summary['realised_fraction'] = float(np.nanmean(data['realised_fraction']))
    return summary


def contrast(a, b):
    if not np.array_equal(a['index'], b['index']):
        raise SystemExit('the two readouts were scored on different slices')
    return {m: cluster_bootstrap(a[m].mean(1) - b[m].mean(1), a['volume'], a['condition'], draws=BOOTSTRAP_DRAWS)
            for m in METRICS}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--readout', action='append', required=True, metavar='LABEL=NAME[:fixed|:random]')
    parser.add_argument('--contrast', action='append', default=[], metavar='A-B')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    specs = dict(item.split('=', 1) for item in args.readout)
    data = {label: load(args.scores, spec) for label, spec in specs.items()}
    result = {'readouts': {label: {'score': specs[label], **readout(d)} for label, d in data.items()},
              'contrasts': {}}
    for item in args.contrast:
        a, b = item.split('-')
        result['contrasts'][item] = contrast(data[a], data[b])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    lines = ['| Readout | Score (draws) | PSNR, dB [95% CI] | SSIM | PSNR SD over draws, dB | Sampled fraction |',
             '|---|---|---|---|---|---|']
    for label, r in result['readouts'].items():
        p = r['psnr']
        lines.append(f"| {label} | {r['score']} ({r['draws']}) | {p['mean']:.3f} [{p['ci95'][0]:.3f}, {p['ci95'][1]:.3f}]"
                     f" | {r['ssim']['mean']:.4f} | {r['psnr_sd_over_draws']:.3f} | {r['realised_fraction']:.4f} |")
    lines += ['', '| Contrast | PSNR, dB [95% CI] | SSIM [95% CI] |', '|---|---|---|']
    for item, c in result['contrasts'].items():
        p, s = c['psnr'], c['ssim']
        lines.append(f"| {item} | {p['mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] "
                     f"| {s['mean']:+.4f} [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}] |")
    table = '\n'.join(lines)
    args.out.with_suffix('.md').write_text(table + '\n')
    print(table)


if __name__ == '__main__':
    main()
