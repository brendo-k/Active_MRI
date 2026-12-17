"""Readouts, paired contrasts, swap costs and acquisition strata for the rotation15 runs and their upright controls.

Inputs are `eval_multistep_adaptivity.py score` outputs (<name>.npz / <name>.json) on the tilted dev half of FLAIR val
(307 slices, 20 volumes, each slice turned by its own fixed angle in ±15°). PSNR / SSIM are means over the score's draws
per slice; CIs are 95% volume-cluster bootstraps (`activemri.utils.multistep.cluster_bootstrap`, 10,000 draws). Strata
come from the local manifest: scanner model, field, coil count, and grid fill (phase-encode width of the k-space array:
narrow < 320 columns, full = 320) and protocol (the 1.5 T Aera 198-line, 640-readout FLAIR protocol, whose
k-space energy sits right of centre: reports/multistep_adaptivity__phase_fov_geometry/report.md, against the rest).

    python reports/multistep_adaptivity__seqmri_rotation15/analysis/rot15_summary.py \\
        --scores reports/multistep_adaptivity__seqmri_rotation15/scores \\
        --scores reports/multistep_adaptivity__seqmri_rotation15/controls_rot15 \\
        --out reports/multistep_adaptivity__seqmri_rotation15/results
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from activemri.utils.multistep import cluster_bootstrap  # noqa: E402

DRAWS = 10_000
MANIFEST = Path(__file__).resolve().parents[3] / 'configs/datasets/fastmri_local_v1/manifest.csv'

READOUTS = {
    'F': ('F_4_s42_rot15_tF', '4-step SeqMRI sampler, tilt-trained, sampler lr 1e-4 (frozen arm)'),
    'Fb': ('Fb_4_s42_rot15_tF', "F's data-blind twin, tilt-trained (frozen arm)"),
    'L': ('L_1_s42_rot15_tF', 'one-step LOUPE, tilt-trained, logits lr 1e-3 (frozen arm)'),
    'F_up': ('F_4_s42_lrs_tF', 'F trained upright (lr_bias F_lrs), scored tilted'),
    'Fb_up': ('Fb_4_s42_lrs_tF', 'Fb trained upright (lr_bias Fb_lrs), scored tilted'),
    'L_up': ('L_1_s42_fscr1_tF', 'LOUPE trained upright (fscr1), scored tilted'),
    'F_1e5': ('F_4_s42_rot15_lrs1e5', 'F, tilt-trained, sampler lr 1e-5 (exploratory)'),
    'F_1e6': ('F_4_s42_rot15_lrs1e6', 'F, tilt-trained, sampler lr 1e-6 (exploratory)'),
    'L_1e4': ('L_1_s42_rot15_lrs1e4', 'LOUPE, tilt-trained, logits lr 1e-4 (exploratory)'),
    'L_1e5': ('L_1_s42_rot15_lrs1e5', 'LOUPE, tilt-trained, logits lr 1e-5 (exploratory)'),
    'F_1e5_warm': ('F_4_s42_rot15_lrs1e5_mixdecay', 'F_1e5 with random-mask warm-up (exploratory)'),
    'L_warm': ('L_1_s42_rot15_mixdecay', 'LOUPE with random-mask warm-up (exploratory)'),
}
CONTRASTS = [
    ('F', 'Fb', 'criterion 2 (frozen)'), ('Fb', 'L', 'twin vs LOUPE'), ('F', 'L', 'adaptive vs LOUPE'),
    ('F_up', 'Fb_up', 'upright-trained, scored tilted'), ('F_up', 'L_up', 'upright-trained, scored tilted'),
    ('F', 'F_up', 'tilt training'), ('Fb', 'Fb_up', 'tilt training'), ('L', 'L_up', 'tilt training'),
    ('F_1e5', 'F', 'sampler lr'), ('F_1e6', 'F_1e5', 'sampler lr'), ('F_1e5', 'L', 'sampler lr'),
    ('L_1e4', 'L', 'LOUPE logits lr'), ('L_1e5', 'L', 'LOUPE logits lr'), ('F_1e5', 'L_1e4', 'sampler lr'),
    ('L_warm', 'L', 'warm-up'), ('F_1e5_warm', 'F_1e5', 'warm-up'), ('F_1e5_warm', 'L_warm', 'warm-up'),
]
STRATUM_CONTRASTS = [('F', 'L'), ('F_1e5', 'L'), ('F', 'Fb'), ('F_up', 'L_up'), ('L_1e5', 'L')]


def find(dirs, name):
    for directory in dirs:
        if (directory / f'{name}.npz').exists():
            return directory / name
    raise SystemExit(f'{name}: no score file in {dirs}')


def strata_of(volumes):
    rows = {row['file'].removesuffix('.h5'): row for row in csv.DictReader(MANIFEST.open())}
    out = {}
    for volume in np.unique(volumes):
        row = rows[str(volume).removesuffix('.h5')]
        width = int(row['kspace_shape'].strip('[]()').split(',')[-1])
        out[volume] = {'scanner': row['model'], 'field': row['field'], 'coils': f"{row['coils']} coils",
                       'grid': 'narrow grid' if width < 320 else 'full grid',
                       'protocol': ('Aera, 198 lines, 640 readout' if row['model'] == 'Aera' and row['acq_lines'] == '198'
                                    and row['readout'] == '640' else 'other protocols')}
    return out


def ci(values, volumes, conditions):
    result = cluster_bootstrap(values, volumes, conditions, draws=DRAWS)
    return {'mean': result['mean'], 'ci95': result['ci95'], 'n_volumes': result['n_volumes']}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scores', type=Path, action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    data, meta = {}, {}
    for label, (name, description) in READOUTS.items():
        path = find(args.scores, name)
        data[label] = np.load(f'{path}.npz', allow_pickle=True)
        meta[label] = json.loads(Path(f'{path}.json').read_text())
        if not np.array_equal(data[label]['dataset_index'], data['F']['dataset_index']):
            raise SystemExit(f'{label}: scored on different slices')
    volumes, conditions = data['F']['volume'], data['F']['condition']
    strata = strata_of(volumes)

    readouts = {}
    for label, (name, description) in READOUTS.items():
        z, info = data[label], meta[label]
        swap = info.get('swap_cost', {}).get('psnr', {}).get('all')
        readouts[label] = {
            'run': name, 'description': description,
            'psnr': ci(z['psnr'].mean(1), volumes, conditions), 'ssim': ci(z['ssim'].mean(1), volumes, conditions),
            'realised_fraction': float(np.nanmean(z['realised_fraction'])), 'draws': int(z['psnr'].shape[1]),
            'swap_cost_psnr': swap and {'mean': swap['mean'], 'ci95': swap['ci95'], 'n_volumes': swap['n_volumes']},
            'guards_pass': all(v for k, v in info['guards'].items() if isinstance(v, bool)),
            'rotation': info['rotation'],
        }
    contrasts = {}
    for a, b, family in CONTRASTS:
        contrasts[f'{a} - {b}'] = {'family': family, **{
            metric: ci(data[a][metric].mean(1) - data[b][metric].mean(1), volumes, conditions)
            for metric in ('psnr', 'ssim')}}
    by_stratum = {}
    for a, b in STRATUM_CONTRASTS:
        difference = data[a]['psnr'].mean(1) - data[b]['psnr'].mean(1)
        rows = {}
        for key in ('scanner', 'field', 'coils', 'grid', 'protocol'):
            for value in sorted({s[key] for s in strata.values()}):
                inside = np.array([strata[v][key] == value for v in volumes])
                rows[f'{key}: {value}'] = ci(difference[inside], volumes[inside], conditions[inside])
        by_stratum[f'{a} - {b}'] = rows

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'summary.json').write_text(json.dumps(
        {'readouts': readouts, 'contrasts': contrasts, 'by_stratum': by_stratum,
         'strata': {str(k): v for k, v in strata.items()}}, indent=1))
    lines = ['# rotation15 summary (generated by rot15_summary.py)', '',
             'Tilted dev half of FLAIR val: 307 slices, 20 volumes; PSNR dB / SSIM, mean [95% volume-cluster CI].', '',
             '| Label | Run | What | PSNR, dB | SSIM | Swap cost, dB | Sampled fraction | Guards |', '|---|---|---|---|---|---|---|---|']
    fmt = lambda r, d=3: f"{r['mean']:.{d}f} [{r['ci95'][0]:.{d}f}, {r['ci95'][1]:.{d}f}]"
    sfmt = lambda r, d=3: f"{r['mean']:+.{d}f} [{r['ci95'][0]:+.{d}f}, {r['ci95'][1]:+.{d}f}]"
    for label, r in readouts.items():
        swap = sfmt(r['swap_cost_psnr']) if r['swap_cost_psnr'] else '–'
        lines.append(f"| {label} | `{r['run']}` | {r['description']} | {fmt(r['psnr'])} | {fmt(r['ssim'], 4)} | "
                     f"{swap} | {r['realised_fraction']:.4f} | {'pass' if r['guards_pass'] else 'FAIL'} |")
    lines += ['', '| Contrast | Family | PSNR, dB | SSIM |', '|---|---|---|---|']
    for name, c in contrasts.items():
        lines.append(f"| {name} | {c['family']} | {sfmt(c['psnr'])} | {sfmt(c['ssim'], 4)} |")
    for name, rows in by_stratum.items():
        lines += ['', f'## {name} by acquisition stratum (PSNR dB, volumes)', '', '| Stratum | PSNR, dB | Volumes |',
                  '|---|---|---|']
        lines += [f"| {k} | {sfmt(v, 2)} | {v['n_volumes']} |" for k, v in rows.items()]
    (args.out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
