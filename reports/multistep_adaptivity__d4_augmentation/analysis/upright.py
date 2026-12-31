"""Readout a of reports/multistep_adaptivity__d4_augmentation/proposal.md (the upright dev half) and the training curves,
from the score files and training logs in this folder. No GPU.

    tables   ../upright.{json,txt}: each run's pooled PSNR, SSIM and NMSE; paired differences (augmented minus its
             control, and F minus its twin with and without augmentation) with the scorer's 95% volume bootstrap.
    curves   ../curves.json, ../convergence.{json,txt} and ../figures/curves.png: the trainer's per-epoch validation PSNR,
             validation loss and training loss of every run, and how much each was still moving before and after the
             learning-rate step at epoch 90.
    figures  ../figures/scorer/*.png: the scorer's median-PSNR slice figure of each run, shrunk to fit a web page.

Run from the repository root: `python reports/multistep_adaptivity__d4_augmentation/analysis/upright.py all`.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from activemri.utils.multistep import cluster_bootstrap  # noqa: E402

REPORT = Path(__file__).resolve().parents[1]
SCORES = REPORT / 'scores'
LOGS = REPORT / 'logs'
FIGURES = REPORT / 'figures'

RUNS = {
    'F_aug': 'F_4_s42_d4_tF', 'Fb_aug': 'Fb_4_s42_d4_tF', 'L_aug': 'L_1_s42_d4_tF',
    'F': 'F_4_s42_lrs_tF', 'Fb': 'Fb_4_s42_lrs_tF', 'L': 'L_1_s42_fscr1_tF',
}
CONTRASTS = {
    'F_aug - F': [(1, 'F_aug'), (-1, 'F')],
    'Fb_aug - Fb': [(1, 'Fb_aug'), (-1, 'Fb')],
    'L_aug - L': [(1, 'L_aug'), (-1, 'L')],
    'F_aug - Fb_aug': [(1, 'F_aug'), (-1, 'Fb_aug')],
    'F - Fb': [(1, 'F'), (-1, 'Fb')],
    '(F_aug - Fb_aug) - (F - Fb)': [(1, 'F_aug'), (-1, 'Fb_aug'), (-1, 'F'), (1, 'Fb')],
    'F_aug - L_aug': [(1, 'F_aug'), (-1, 'L_aug')],
}
METRICS = ('psnr', 'ssim', 'nmse')
COLOURS = {'F': '#2a78d6', 'Fb': '#eb6834', 'L': '#1baf7a'}
LR_STEP_EPOCH = 90


def per_slice_mean(values):
    """Mean over draw seeds, as the scorer pools them."""
    return np.nanmean(values, axis=-1)


def tables():
    loaded = {arm: (np.load(SCORES / f'{run}.npz'), json.loads((SCORES / f'{run}.json').read_text()))
              for arm, run in RUNS.items()}
    volumes = loaded['F'][0]['volume']
    if any((npz['volume'] != volumes).any() or (npz['slice_id'] != loaded['F'][0]['slice_id']).any()
           for npz, _ in loaded.values()):
        raise SystemExit('the runs were scored on different slices')
    strata = np.zeros(len(volumes), dtype=int)
    per_slice = {arm: {metric: per_slice_mean(npz[metric]) for metric in METRICS} for arm, (npz, _) in loaded.items()}
    runs = {}
    for arm, (npz, scored) in loaded.items():
        pooled = {metric: float(np.mean(per_slice[arm][metric])) for metric in METRICS}
        if abs(pooled['psnr'] - scored['means']['psnr']['all']) > 1e-6:
            raise SystemExit(f'{arm}: pooled PSNR from the npz differs from the score json')
        runs[arm] = {'run': RUNS[arm], 'epoch': scored['epoch'] + 1, 'eval_commit': scored['eval_code']['commit'],
                     'training_commit': scored['training_code'].get('commit') if scored['training_code'] else None,
                     'realised_fraction': scored['means']['realised_fraction']['all'],
                     'most_draws_outside_the_acquired_region': scored['guards']['most_draws_outside_the_acquired_region'],
                     'failed_reconstructions_below_20dB': scored['guards']['failed_reconstructions_below_20dB'],
                     **pooled}
    contrasts = {}
    for label, terms in CONTRASTS.items():
        contrasts[label] = {metric: cluster_bootstrap(sum(sign * per_slice[arm][metric] for sign, arm in terms),
                                                      volumes, strata) for metric in METRICS}
    result = {'n_slices': int(len(volumes)), 'n_volumes': int(len(np.unique(volumes))), 'runs': runs,
              'contrasts': contrasts}
    (REPORT / 'upright.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = [f"upright dev half: {result['n_volumes']} volumes, {result['n_slices']} slices",
             f"{'arm':8s} {'run':20s} {'PSNR dB':>8s} {'SSIM':>7s} {'NMSE':>7s} {'realised':>8s}"]
    lines += [f"{arm:8s} {row['run']:20s} {row['psnr']:8.3f} {row['ssim']:7.4f} {row['nmse']:7.4f} "
              f"{row['realised_fraction']:8.4f}" for arm, row in runs.items()]
    lines.append(f"{'paired difference':30s} {'PSNR dB [95% CI]':>26s} {'SSIM [95% CI]':>28s}")
    for label, row in contrasts.items():
        psnr, ssim = row['psnr'], row['ssim']
        lines.append(f"{label:30s} {psnr['mean']:+8.3f} [{psnr['ci95'][0]:+.3f}, {psnr['ci95'][1]:+.3f}] "
                     f"{ssim['mean']:+9.4f} [{ssim['ci95'][0]:+.4f}, {ssim['ci95'][1]:+.4f}]")
    (REPORT / 'upright.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def parse_log(path):
    """Per epoch: the trainer's validation PSNR and SSIM (the [brain] line before each epoch line) and both losses."""
    epochs, metrics = [], None
    for line in path.read_text().splitlines():
        found = re.search(r'\[brain\] .*PSNR=([\d.]+) SSIM=([\d.]+)', line)
        if found:
            metrics = (float(found.group(1)), float(found.group(2)))
        found = re.search(r'Epoch = \[\s*(\d+)/\s*\d+\] TrainLoss = ([\d.eE+-]+) ValLoss = ([\d.eE+-]+)', line)
        if found and metrics:
            epochs.append({'epoch': int(found.group(1)), 'val_psnr': metrics[0], 'val_ssim': metrics[1],
                           'train_loss': float(found.group(2)), 'val_loss': float(found.group(3))})
            metrics = None
    return epochs


def window_mean(rows, key, first, last):
    return float(np.mean([row[key] for row in rows if first <= row['epoch'] <= last]))


def slope_per_10_epochs(rows, key, first, last):
    inside = [row for row in rows if first <= row['epoch'] <= last]
    return float(np.polyfit([row['epoch'] for row in inside], [row[key] for row in inside], 1)[0] * 10)


def curves():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    data = {arm: parse_log(LOGS / f'{run}.train.log') for arm, run in RUNS.items()}
    if any(len(rows) != 100 for rows in data.values()):
        raise SystemExit({arm: len(rows) for arm, rows in data.items()})
    (REPORT / 'curves.json').write_text(json.dumps(data) + '\n')

    convergence = {}
    for arm, rows in data.items():
        convergence[arm] = {
            'val_psnr_slope_epochs_61_90_dB_per_10': slope_per_10_epochs(rows, 'val_psnr', 61, 90),
            'val_psnr_slope_epochs_81_90_dB_per_10': slope_per_10_epochs(rows, 'val_psnr', 81, 90),
            'val_psnr_lr_step_gain_dB': window_mean(rows, 'val_psnr', 96, 100) - window_mean(rows, 'val_psnr', 86, 90),
            'val_psnr_slope_epochs_91_100_dB_per_10': slope_per_10_epochs(rows, 'val_psnr', 91, 100),
            'train_loss_slope_epochs_61_90_per_10': slope_per_10_epochs(rows, 'train_loss', 61, 90),
            'val_psnr_mean_epochs_96_100_dB': window_mean(rows, 'val_psnr', 96, 100),
            'train_loss_mean_epochs_96_100': window_mean(rows, 'train_loss', 96, 100),
            'val_loss_mean_epochs_96_100': window_mean(rows, 'val_loss', 96, 100),
        }
    (REPORT / 'convergence.json').write_text(json.dumps(convergence, indent=2) + '\n')
    lines = [f"{'arm':8s} {'slope 61-90':>12s} {'slope 81-90':>12s} {'lr-step gain':>13s} {'slope 91-100':>13s} "
             f"{'val PSNR 96-100':>16s} {'train L1 96-100':>16s} {'val L1 96-100':>14s}",
             '(slopes in dB per 10 epochs of the trainer validation PSNR; gain = mean 96-100 minus mean 86-90, dB)']
    lines += [f"{arm:8s} {row['val_psnr_slope_epochs_61_90_dB_per_10']:+12.3f} "
              f"{row['val_psnr_slope_epochs_81_90_dB_per_10']:+12.3f} {row['val_psnr_lr_step_gain_dB']:+13.3f} "
              f"{row['val_psnr_slope_epochs_91_100_dB_per_10']:+13.3f} {row['val_psnr_mean_epochs_96_100_dB']:16.3f} "
              f"{row['train_loss_mean_epochs_96_100']:16.5f} {row['val_loss_mean_epochs_96_100']:14.5f}"
              for arm, row in convergence.items()]
    (REPORT / 'convergence.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    figure, axes = plt.subplots(3, 3, figsize=(15, 11), sharex=True)
    for column, kind in enumerate(('F', 'Fb', 'L')):
        for arm, dash, label in ((kind, ':', f'{RUNS[kind]} (control)'), (f'{kind}_aug', '-', f'{RUNS[kind + "_aug"]} (D4)')):
            epochs = [row['epoch'] for row in data[arm]]
            for row_index, key in enumerate(('val_psnr', 'val_loss', 'train_loss')):
                axes[row_index, column].plot(epochs, [row[key] for row in data[arm]], dash, color=COLOURS[kind],
                                             lw=1.6, label=label)
        axes[0, column].set_title({'F': 'F: 4-step SeqMRI sampler', 'Fb': 'Fb: data-blind twin',
                                   'L': 'L: one-step LOUPE'}[kind])
        axes[0, column].set_ylim(32.5, 35.0)
        axes[1, column].set_ylim(0.024, 0.030)
        axes[2, column].set_ylim(0.022, 0.030)
        axes[2, column].set_xlabel('epoch')
        axes[0, column].legend(fontsize=8, loc='lower right')
        for axis in axes[:, column]:
            axis.axvline(LR_STEP_EPOCH, color='#999999', lw=0.8)
            axis.grid(alpha=0.25)
    axes[0, 0].set_ylabel('trainer val PSNR, dB (307 upright dev slices)')
    axes[1, 0].set_ylabel('validation loss (L1, upright)')
    axes[2, 0].set_ylabel('training loss (L1; D4 runs: rotated/flipped data)')
    figure.suptitle('Training curves, seed 42 (dotted: control; solid: D4 augmentation; grey line: lr x0.1 at epoch 90)')
    figure.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / 'curves.png', dpi=100)


def figures(source):
    """Shrink the scorer's median-PSNR slice figure of each run (`source/<run>/brain_q50.png`) to 1600 px wide."""
    from PIL import Image

    out = FIGURES / 'scorer'
    out.mkdir(parents=True, exist_ok=True)
    for run in RUNS.values():
        image = Image.open(Path(source) / run / 'brain_q50.png').convert('RGB')
        image.thumbnail((1600, 1600))
        image.save(out / f'{run}_q50.png', optimize=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('tables', 'curves', 'figures', 'all'))
    parser.add_argument('--scorer-figures', help="folder holding the scorer's figures/<run>/ of all six runs")
    args = parser.parse_args()
    if args.stage in ('tables', 'all'):
        tables()
    if args.stage in ('curves', 'all'):
        curves()
    if args.stage == 'figures' or (args.stage == 'all' and args.scorer_figures):
        figures(args.scorer_figures)
