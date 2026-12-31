"""Readout b of reports/multistep_adaptivity__d4_augmentation/proposal.md: every upright dev-half slice under each of the
8 D4 elements, from the score files in ../scores_d4/ (`eval_d4.sbatch`). No GPU.

Writes ../transformed.{json,txt} and ../figures/per_element.png:
- each run's pooled PSNR and SSIM per element and over all 8 elements;
- paired differences over all 8 x 307 slices, with a 95% CI from 2,000 resamples of whole volumes (a volume's 8 x n
  slices move together), and the same differences per element;
- each element's g0 score checked against the upright score in ../scores/.

Run from the repository root: `python reports/multistep_adaptivity__d4_augmentation/analysis/transformed.py`.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from activemri.utils.multistep import cluster_bootstrap  # noqa: E402

REPORT = Path(__file__).resolve().parents[1]
SCORES = REPORT / 'scores_d4'
UPRIGHT_SCORES = REPORT / 'scores'
FIGURES = REPORT / 'figures'

RUNS = {
    'F_aug': 'F_4_s42_d4_tF', 'Fb_aug': 'Fb_4_s42_d4_tF', 'L_aug': 'L_1_s42_d4_tF',
    'F': 'F_4_s42_lrs_tF', 'Fb': 'Fb_4_s42_lrs_tF', 'L': 'L_1_s42_fscr1_tF',
}
ELEMENTS = {
    0: 'upright', 1: 'rot 90', 2: 'rot 180', 3: 'rot 270',
    4: 'row flip', 5: 'rot 90 + row flip', 6: 'rot 180 + row flip', 7: 'rot 270 + row flip',
}
CONTRASTS = {
    'F_aug - Fb_aug': [(1, 'F_aug'), (-1, 'Fb_aug')],
    'F_aug - L_aug': [(1, 'F_aug'), (-1, 'L_aug')],
    'F_aug - F': [(1, 'F_aug'), (-1, 'F')],
    'Fb_aug - Fb': [(1, 'Fb_aug'), (-1, 'Fb')],
    'L_aug - L': [(1, 'L_aug'), (-1, 'L')],
    'F - Fb': [(1, 'F'), (-1, 'Fb')],
    'F_aug - F upright (header-aware F)': [(1, 'F_aug'), (-1, 'F@g0')],
    'Fb_aug - Fb upright (header-aware Fb)': [(1, 'Fb_aug'), (-1, 'Fb@g0')],
    'L_aug - L upright (header-aware L)': [(1, 'L_aug'), (-1, 'L@g0')],
}
METRICS = ('psnr', 'ssim')
COLOURS = {'F': '#2a78d6', 'Fb': '#eb6834', 'L': '#1baf7a'}


def load():
    per_slice, guards, slices = {}, {}, None
    for arm, run in RUNS.items():
        per_slice[arm] = {metric: [] for metric in METRICS}
        for element in ELEMENTS:
            npz = np.load(SCORES / f'{run}__g{element}.npz')
            scored = json.loads((SCORES / f'{run}__g{element}.json').read_text())
            if scored['d4_element'] != element:
                raise SystemExit(f'{run}__g{element}: scored element {scored["d4_element"]}')
            if slices is None:
                slices = (npz['volume'], npz['slice_id'])
            elif (npz['volume'] != slices[0]).any() or (npz['slice_id'] != slices[1]).any():
                raise SystemExit(f'{run}__g{element} was scored on different slices')
            for metric in METRICS:
                per_slice[arm][metric].append(np.nanmean(npz[metric], axis=-1))
            guards[f'{run}__g{element}'] = {
                'ssim_pooled': scored['guards']['ssim_pooled'],
                'realised_fraction': scored['means']['realised_fraction']['all'],
                'most_draws_outside_the_acquired_region': scored['guards']['most_draws_outside_the_acquired_region'],
                'failed_reconstructions_below_20dB': len(scored['guards']['failed_reconstructions_below_20dB']),
                'eval_commit': scored['eval_code']['commit'],
            }
        per_slice[arm] = {metric: np.stack(values) for metric, values in per_slice[arm].items()}  # [8, N]
    for arm in ('F', 'Fb', 'L'):
        per_slice[f'{arm}@g0'] = {metric: np.repeat(per_slice[arm][metric][:1], len(ELEMENTS), axis=0)
                                  for metric in METRICS}
    return per_slice, guards, slices[0]


def upright_agreement(per_slice):
    agreement = {}
    for arm, run in RUNS.items():
        upright = np.nanmean(np.load(UPRIGHT_SCORES / f'{run}.npz')['psnr'], axis=-1)
        agreement[arm] = float(np.max(np.abs(per_slice[arm]['psnr'][0] - upright)))
    return agreement


def main():
    per_slice, guards, volumes = load()
    n = len(volumes)
    stacked_volumes = np.tile(volumes, len(ELEMENTS))
    strata = np.zeros(len(stacked_volumes), dtype=int)
    per_volume_strata = np.zeros(n, dtype=int)

    runs = {arm: {metric: {'per_element': per_slice[arm][metric].mean(axis=1).tolist(),
                           'pooled': float(per_slice[arm][metric].mean())} for metric in METRICS}
            for arm in RUNS}
    contrasts, per_element = {}, {}
    for label, terms in CONTRASTS.items():
        difference = {metric: sum(sign * per_slice[arm][metric] for sign, arm in terms) for metric in METRICS}
        contrasts[label] = {metric: cluster_bootstrap(difference[metric].ravel(), stacked_volumes, strata)
                            for metric in METRICS}
        per_element[label] = [cluster_bootstrap(difference['psnr'][element], volumes, per_volume_strata)
                              for element in ELEMENTS]
    result = {'n_slices_per_element': int(n), 'n_volumes': int(len(np.unique(volumes))), 'elements': ELEMENTS,
              'runs': {arm: {'run': RUNS[arm], **row} for arm, row in runs.items()}, 'contrasts': contrasts,
              'per_element_psnr_contrasts': per_element,
              'g0_vs_upright_scores_max_abs_psnr_dB': upright_agreement(per_slice), 'guards': guards}
    (REPORT / 'transformed.json').write_text(json.dumps(result, indent=2) + '\n')

    lines = [f"D4-transformed dev half: {result['n_volumes']} volumes, {n} slices x 8 elements",
             'pooled PSNR (dB) per element: ' + ', '.join(f'g{e} {name}' for e, name in ELEMENTS.items()),
             f"{'arm':8s} {'run':18s} " + ' '.join(f'{f"g{e}":>6s}' for e in ELEMENTS) + f" {'all 8':>7s} {'SSIM':>7s}"]
    lines += [f"{arm:8s} {RUNS[arm]:18s} " + ' '.join(f'{v:6.2f}' for v in row['psnr']['per_element'])
              + f" {row['psnr']['pooled']:7.3f} {row['ssim']['pooled']:7.4f}" for arm, row in runs.items()]
    lines.append(f"{'paired difference, all 8 elements':40s} {'PSNR dB [95% CI]':>26s} {'SSIM [95% CI]':>28s}")
    for label, row in contrasts.items():
        psnr, ssim = row['psnr'], row['ssim']
        lines.append(f"{label:40s} {psnr['mean']:+8.3f} [{psnr['ci95'][0]:+.3f}, {psnr['ci95'][1]:+.3f}] "
                     f"{ssim['mean']:+9.4f} [{ssim['ci95'][0]:+.4f}, {ssim['ci95'][1]:+.4f}]")
    lines.append('paired PSNR difference per element, dB [95% CI]')
    for label in ('F_aug - Fb_aug', 'F_aug - L_aug', 'F - Fb'):
        lines.append(f'{label:16s} ' + '  '.join(f"g{e} {row['mean']:+.2f} [{row['ci95'][0]:+.2f},{row['ci95'][1]:+.2f}]"
                                                for e, row in enumerate(per_element[label])))
    lines.append('g0 against the upright score files, max |per-slice PSNR difference| dB: '
                 + ', '.join(f'{arm} {value:.4f}' for arm, value in result['g0_vs_upright_scores_max_abs_psnr_dB'].items()))
    (REPORT / 'transformed.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    plot(runs, per_element)


def plot(runs, per_element):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={'width_ratios': [1.25, 1]})
    x = np.arange(len(ELEMENTS))
    for kind in ('F', 'Fb', 'L'):
        left.plot(x, runs[kind]['psnr']['per_element'], ':o', color=COLOURS[kind], ms=5, label=f'{RUNS[kind]} (control)')
        left.plot(x, runs[f'{kind}_aug']['psnr']['per_element'], '-s', color=COLOURS[kind], ms=5,
                  label=f'{RUNS[kind + "_aug"]} (D4)')
    left.set_xticks(x, [f'g{e}\n' + name.replace(' + ', '\n+ ') for e, name in ELEMENTS.items()], fontsize=8)
    left.set_ylim(24, 34.2)
    left.set_ylabel('pooled PSNR, dB (307 dev slices, scorer)')
    left.set_title('PSNR per D4 element')
    left.legend(fontsize=8, loc='lower center', ncol=2, framealpha=0.95)
    left.grid(alpha=0.25)

    for label, colour in (('F_aug - Fb_aug', COLOURS['F']), ('F - Fb', '#888888'), ('F_aug - L_aug', COLOURS['L'])):
        rows = per_element[label]
        means = [row['mean'] for row in rows]
        errors = np.array([[row['mean'] - row['ci95'][0], row['ci95'][1] - row['mean']] for row in rows]).T
        offset = {'F_aug - Fb_aug': -0.2, 'F - Fb': 0, 'F_aug - L_aug': 0.2}[label]
        right.errorbar(x + offset, means, yerr=errors, fmt='o', color=colour, ms=4, capsize=2, label=label)
    right.axhline(0, color='#444444', lw=0.8)
    right.axhline(0.10, color='#444444', lw=0.8, ls='--')
    right.set_xticks(x, [f'g{e}' for e in ELEMENTS])
    right.set_ylabel('paired PSNR difference, dB [95% CI]')
    right.set_title('Paired differences per element (dashed: +0.10 dB bar)')
    right.legend(fontsize=8)
    right.grid(alpha=0.25)
    figure.suptitle('Readout b, seed 42: the dev half under each of the 8 D4 elements')
    figure.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / 'per_element.png', dpi=100)


if __name__ == '__main__':
    main()
