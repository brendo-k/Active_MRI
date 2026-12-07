"""Training curves of echo_train_sim__loupe_echo_aware_r8 from each run's train_sequential.log: train loss, and the
trainer's validation PSNR / SSIM (dev half, every epoch). Each arm validates in its own training world: E_s<seed> with
the echo train, U_s<seed> without it.

    python scripts/plots/echo_train_sim__loupe_echo_aware_r8_curves.py \
        --runs /export/scratch/bkadota/echo_train_sim__loupe_echo_aware_r8/runs \
        --report reports/echo_train_sim__loupe_echo_aware_r8
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ARMS = ('U_s42', 'U_s43', 'U_s44', 'E_s42', 'E_s43', 'E_s44')
COLOURS = {'U': '#2a78d6', 'E': '#eb6834'}
LABELS = {'U': 'U: unaware (val echo off)', 'E': 'E: aware (val echo on)'}
VALIDATION = re.compile(r'\[brain\] MSE=\S+ NMSE=(\S+) PSNR=(\S+) SSIM=(\S+)')
EPOCH = re.compile(r'Epoch = \[\s*(\d+)/\s*\d+\] TrainLoss = (\S+) ValLoss = (\S+)')


def curve(log):
    """[{epoch, train_loss, val_loss, psnr, ssim, nmse}] from one trainer log; the [brain] line precedes its epoch line."""
    rows, validation = [], None
    for line in log.read_text().splitlines():
        if found := VALIDATION.search(line):
            validation = {'nmse': float(found[1]), 'psnr': float(found[2]), 'ssim': float(found[3])}
        elif found := EPOCH.search(line):
            rows.append({'epoch': int(found[1]), 'train_loss': float(found[2]), 'val_loss': float(found[3]),
                         **(validation or {})})
            validation = None
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()

    curves = {arm: curve(args.runs / arm / 'train_sequential.log') for arm in ARMS}
    (args.report / 'curves.json').write_text(json.dumps(curves, indent=1) + '\n')

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.6), layout='constrained')
    for arm, rows in curves.items():
        colour = COLOURS[arm[0]]
        epochs = [row['epoch'] for row in rows]
        axes[0].plot(epochs, [row['train_loss'] for row in rows], color=colour, lw=1.2, alpha=0.8)
        axes[1].plot(epochs, [row['psnr'] for row in rows], color=colour, lw=1.2, alpha=0.8)
        axes[2].plot(epochs, [row['ssim'] for row in rows], color=colour, lw=1.2, alpha=0.8)
    for arm in ('U', 'E'):
        axes[1].plot([], [], color=COLOURS[arm], label=LABELS[arm])
    axes[0].set(xlabel='epoch', ylabel='train loss (L1 on RSS)', yscale='log', title='Train loss (3 seeds per arm)')
    axes[1].set(xlabel='epoch', ylabel='val PSNR (dB, trainer metric mask)', ylim=(29, 35),
                title='Trainer val PSNR, dev half, each arm in its own world')
    axes[2].set(xlabel='epoch', ylabel='val SSIM (trainer metric mask)', ylim=(0.92, 0.97), title='Trainer val SSIM')
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.3)
    figures = args.report / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures / 'curves.png', dpi=110)
    for arm, rows in curves.items():
        print(arm, rows[-1])


if __name__ == '__main__':
    main()
