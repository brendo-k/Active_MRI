"""Training curves of the rotation15 runs (from their slurm logs) and a copy of each run's scorer panel.

The scorer panel (`eval_multistep_adaptivity.py score --figures`, median-PSNR tilted dev slice `brain_q50.png`) shows
per step the sampling map, the new samples and the mask so far, then the zero-filled image, the reconstruction and
the |error| map. It is copied to figures/recon_<run>.png.

Also the proposal's convergence check, per run, from the trainer's validation PSNR (dB): the least-squares slope over
epochs 60-90 (dB per 10 epochs), the gain at the lr step (mean of epochs 91-93 minus mean of 88-90), and the slope over
epochs 91-100. Written to results/convergence.json.

    python reports/multistep_adaptivity__seqmri_rotation15/analysis/rot15_figures.py \\
        --sync /export/scratch/bkadota/seqmri_rotation15_sync --out reports/multistep_adaptivity__seqmri_rotation15
"""
import argparse
import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LOGS = {
    'F_4_s42_rot15_tF': ('seqmri_rot15-3403920', 'F, sampler lr 1e-4'),
    'Fb_4_s42_rot15_tF': ('seqmri_rot15-3403921', 'Fb (data-blind twin)'),
    'L_1_s42_rot15_tF': ('seqmri_rot15-3403922', 'LOUPE, logits lr 1e-3'),
    'F_4_s42_rot15_lrs1e5': ('seqmri_rot15_lr1e5-3461956', 'F, sampler lr 1e-5'),
    'F_4_s42_rot15_lrs1e6': ('rot15_F_4_s42_rot15_lrs1e6-3550689', 'F, sampler lr 1e-6'),
    'L_1_s42_rot15_lrs1e4': ('rot15_L_1_s42_rot15_lrs1e4-3550690', 'LOUPE, logits lr 1e-4'),
    'L_1_s42_rot15_lrs1e5': ('rot15_L_1_s42_rot15_lrs1e5-3550691', 'LOUPE, logits lr 1e-5'),
    'F_4_s42_rot15_lrs1e5_mixdecay': ('rot15_F_4_s42_rot15_lrs1e5_mixdecay-3556842', 'F lr 1e-5 + warm-up'),
    'L_1_s42_rot15_mixdecay': ('rot15_L_1_s42_rot15_mixdecay-3556843', 'LOUPE + warm-up'),
}
VAL = re.compile(r'\[brain\] .*PSNR=([0-9.]+)')
EPOCH = re.compile(r'Epoch = \[\s*(\d+)/.*TrainLoss = ([0-9.]+) ValLoss = ([0-9.]+)')


def curves(log):
    rows, psnr = [], None
    for line in log.read_text().splitlines():
        if (match := VAL.search(line)):
            psnr = float(match.group(1))
        elif (match := EPOCH.search(line)):
            rows.append((int(match.group(1)), float(match.group(2)), float(match.group(3)), psnr))
    return np.array(rows, dtype=float)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sync', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    figures = args.out / 'figures'
    figures.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    convergence = {}
    for run, (log, label) in LOGS.items():
        data = curves(args.sync / 'slurm_log' / f'{log}.log')
        epoch, psnr = data[:, 0], data[:, 3]
        before, after = (epoch >= 60) & (epoch <= 90), epoch >= 91
        convergence[run] = {
            'label': label, 'final_val_psnr_db': float(psnr[-1]),
            'slope_60_90_db_per_10_epochs': float(np.polyfit(epoch[before], psnr[before], 1)[0] * 10),
            'gain_at_lr_step_db': float(psnr[(epoch >= 91) & (epoch <= 93)].mean() - psnr[(epoch >= 88) & (epoch <= 90)].mean()),
            'slope_91_100_db_per_10_epochs': float(np.polyfit(epoch[after], psnr[after], 1)[0] * 10)}
        style = '-' if run.startswith('F_') else ('--' if run.startswith('L_') else ':')
        axes[0].plot(data[:, 0], data[:, 3], style, label=f'{run} ({label})')
        axes[1].plot(data[:, 0], data[:, 1], style)
        axes[2].plot(data[:, 0], data[:, 2], style)
    titles = ('trainer validation PSNR, dB (tilted, own draw)', 'train L1 loss', 'validation L1 loss')
    for axis, title in zip(axes, titles):
        axis.set_xlabel('epoch')
        axis.set_title(title, fontsize=10)
    axes[0].set_ylim(33.0, 35.4)
    axes[1].set_ylim(0.0205, 0.026)
    axes[2].set_ylim(0.0225, 0.028)
    axes[0].legend(fontsize=6.5, loc='lower right')
    figure.tight_layout()
    figure.savefig(figures / 'training_curves.png', dpi=110)
    (args.out / 'results').mkdir(exist_ok=True)
    (args.out / 'results' / 'convergence.json').write_text(json.dumps(convergence, indent=1))
    for run, row in convergence.items():
        print(f"{run:32s} val {row['final_val_psnr_db']:.3f}  slope 60-90 {row['slope_60_90_db_per_10_epochs']:+.3f}"
              f"  step {row['gain_at_lr_step_db']:+.3f}  slope 91-100 {row['slope_91_100_db_per_10_epochs']:+.3f}")

    for run in LOGS:
        shutil.copyfile(args.sync / 'scores' / 'figures' / run / 'brain_q50.png', figures / f'recon_{run}.png')
    for run in ('F_4_s42_lrs_tF', 'Fb_4_s42_lrs_tF', 'L_1_s42_fscr1_tF'):
        shutil.copyfile(args.out / 'controls_rot15' / 'figures' / run / 'brain_q50.png', figures / f'recon_{run}.png')


if __name__ == '__main__':
    main()
