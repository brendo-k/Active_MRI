"""Stage 1 figures: training curves of the six seed-42 arms and one dev slice's masks per arm and draw.

1. stage1/figures/training_curves.png: per epoch, trainer validation PSNR (dB, 307 dev-half slices, the trainer's own
   evaluation draw: coin flips for white, the fixed map for blue, the top-k for capped / pair) and train / val L1 loss,
   parsed from the CoreHPC slurm logs. The dashed line is the learning-rate drop (x 0.1 at epoch 90).
2. stage1/figures/stage1_masks.png: for each arm, the full mask and a 64 x 64 crop of its deterministic evaluation mask
   (draw seed 0; white has none, so its seed-1 coin flip) and of a random draw (seed 1), with g1 over the sparse part
   (see stage0_masks_figure.py). Writes stage1/mask_spacing.json.
3. Copies the scorer's median-PSNR slice panel of each arm (recon, error map, mask per step) to
   stage1/figures/recon_<arm>.png.

    CUDA_VISIBLE_DEVICES=1 python reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage1_figures.py
"""
import argparse
import json
import re
import shutil
import sys
import types
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts' / 'eval'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_multistep_adaptivity as scorer  # noqa: E402
from activemri.utils.multistep import FIXED_DRAW, selection_thresholds  # noqa: E402
from stage0_masks_figure import CROP, STEP_COLOURS, pair_statistic  # noqa: E402

ARMS = {'L_white_s42': 'LOUPE, coin flip', 'L_blue_s42': 'LOUPE, blue noise', 'L_capped_s42': 'LOUPE, capped',
        'L_pair_s42': 'LOUPE, capped + pair kernel', 'F_white_s42': 'F (4-step), coin flip',
        'F_blue_s42': 'F (4-step), blue noise'}
VAL = re.compile(r'\[brain\] .*PSNR=([0-9.]+)')
EPOCH = re.compile(r'Epoch = \[\s*(\d+)/.*TrainLoss = ([0-9.]+) ValLoss = ([0-9.]+)')


def curves(log):
    rows, psnr = [], None
    for line in log.read_text().splitlines():
        if (match := VAL.search(line)):
            psnr = float(match.group(1))
        elif (match := EPOCH.search(line)):
            rows.append((int(match.group(1)), float(match.group(2)), float(match.group(3)), psnr))
    return np.array(rows)


def plot_curves(sync, out):
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for arm, label in ARMS.items():
        data = curves(next((sync / 'slurm_log').glob(f'sdd_{arm}-*.log')))
        style = '-' if arm.startswith('L_') else '--'
        axes[0].plot(data[:, 0], data[:, 3], style, label=f'{arm} ({label})')
        axes[1].plot(data[:, 0], data[:, 1], style)
        axes[2].plot(data[:, 0], data[:, 2], style)
    for axis, title in zip(axes, ('trainer validation PSNR, dB (its own eval draw)', 'train L1 loss', 'validation L1 loss')):
        axis.axvline(90, color='grey', linestyle=':', linewidth=1)
        axis.set_xlabel('epoch')
        axis.set_title(title, fontsize=10)
    axes[0].set_ylim(32.5, 35.2)
    axes[1].set_ylim(0.0225, 0.026)
    axes[2].set_ylim(0.0235, 0.032)
    axes[0].legend(fontsize=7, loc='lower right')
    figure.tight_layout()
    figure.savefig(out / 'figures' / 'training_curves.png', dpi=110)


def plot_masks(sync, out, slice_index):
    loader_args = types.SimpleNamespace(workers=2, val_half='dev', data_root=[], chunk=1, device='cuda')
    panels, stats = [], {}
    for arm, label in ARMS.items():
        run = sync / 'runs' / arm
        dataset, collate = scorer.val_data(run, loader_args)
        draws = [('coin flip, seed 1', 1)] if 'white' in arm else [('fixed (seed 0)', FIXED_DRAW), ('random, seed 1', 1)]
        for draw_label, seed in draws:
            model, checkpoint = scorer.load_run(run, 'last_model.pt', 'cuda')
            part = scorer.labelled(collate([dataset[slice_index]]), checkpoint['options'], 'cuda')
            thresholds = selection_thresholds(model.sampler, seed, [slice_index], model.num_step, model.shape, 'cuda')
            with torch.no_grad():
                masks, _ = model.sample_trajectory(part['kspace'], part['labels'], thresholds)
                calibration, valid = model._initial_masks(part['kspace'])
            masks = [m[0, 0].float().cpu() for m in masks]
            calibration = calibration[0, 0].float().cpu()
            outside = valid[0, 0].float().cpu() * (1 - calibration)
            key = f'{arm} | {draw_label}'
            stats[key] = {'g1': pair_statistic(masks[-1] * outside, outside),
                          'g1_sparse': pair_statistic(masks[-1] * outside, outside, sparse_only=True),
                          'sampled_fraction_of_acquired': float((masks[-1] * outside).sum() / outside.sum())}
            panels.append((key, label, calibration, masks))
            del model

    figure, axes = plt.subplots(len(panels), 3, figsize=(10.5, 3.3 * len(panels)))
    for row, (key, label, calibration, masks) in enumerate(panels):
        final = masks[-1].numpy()
        colour = np.ones((*final.shape, 3))
        previous = calibration.numpy()
        for step, mask in enumerate(masks):
            colour[(mask.numpy() - previous) > 0] = STEP_COLOURS[step % len(STEP_COLOURS)]
            previous = mask.numpy()
        colour[calibration.numpy() > 0] = 0
        axes[row, 0].imshow(final, cmap='gray_r', interpolation='nearest')
        axes[row, 0].add_patch(plt.Rectangle((CROP[1].start, CROP[0].start), 64, 64, fill=False, edgecolor='red'))
        axes[row, 0].set_title(f'{key}\n{label}; sparse-part g1 = {stats[key]["g1_sparse"]:.2f} (1 = independent)',
                               fontsize=8)
        axes[row, 1].imshow(final[CROP], cmap='gray_r', interpolation='nearest')
        axes[row, 1].set_title('64 x 64 crop', fontsize=9)
        axes[row, 2].imshow(colour[CROP], interpolation='nearest')
        axes[row, 2].set_title('crop, new samples by step\n(blue 1, orange 2, green 3, red 4)' if len(masks) > 1
                               else 'crop', fontsize=9)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.tight_layout()
    figure.savefig(out / 'figures' / 'stage1_masks.png', dpi=100)
    (out / 'mask_spacing.json').write_text(json.dumps({'slice': slice_index, **stats}, indent=1))
    print(json.dumps(stats, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sync', type=Path, default=Path('/export/scratch/bkadota/sdd_sync'))
    parser.add_argument('--slice', type=int, default=150, help='position in the dev half')
    parser.add_argument('--out', type=Path,
                        default=REPO / 'reports/multistep_adaptivity__spaced_deterministic_draw/stage1')
    args = parser.parse_args()
    (args.out / 'figures').mkdir(parents=True, exist_ok=True)
    plot_curves(args.sync, args.out)
    for arm in ARMS:
        shutil.copyfile(args.sync / 'scores' / 'figures' / arm / 'brain_q50.png', args.out / 'figures' / f'recon_{arm}.png')
    plot_masks(args.sync, args.out, args.slice)


if __name__ == '__main__':
    main()
