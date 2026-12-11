"""Stage 0 figure: one dev slice's masks under each selection rule, for LOUPE and F (per step), plus the blue-noise map.

Rows: L_fscr1 (LOUPE, fscr1) and F_lrs (4-step SeqMRI, sampler lr 1e-4), each drawn with a coin flip (draw seed 1), blue
noise (fixed, draw seed 0) and top-k on the raw scores (capped, fixed). Columns: the full mask, a 64 x 64 crop beside the
centre, and for F each step's new samples in colour. Also prints the 1-px pair statistic g1 of every mask outside the
10 x 10 centre: the adjacent sampled pairs over those expected from independent draws of the mask's own local density
(Gaussian sigma 3 px), over all of it and over its sparse part (local density below 1/4, where samples can be kept apart).

    CUDA_VISIBLE_DEVICES=0 python reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage0_masks_figure.py
"""
import argparse
import json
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
import eval_multistep_adaptivity as scorer  # noqa: E402
from activemri.utils.multistep import FIXED_DRAW, selection_thresholds  # noqa: E402

RUNS = {'L_fscr1': 'L_1_s42_fscr1_tF_r150', 'F_lrs': 'F_4_s42_lrs_tF'}
RULES = {'coin flip (bernoulli)': ('bernoulli', 1), 'blue noise, fixed': ('blue_noise', FIXED_DRAW),
         'top-k of raw scores': ('capped', FIXED_DRAW)}
STEP_COLOURS = np.array([[0.12, 0.47, 0.71], [1.0, 0.5, 0.05], [0.17, 0.63, 0.17], [0.84, 0.15, 0.16]])
CROP = (slice(176, 240), slice(64, 128))
DENSITY_SIGMA = 3.0


def blur(image, sigma=DENSITY_SIGMA):
    radius = int(3 * sigma)
    kernel = torch.exp(-torch.arange(-radius, radius + 1).float() ** 2 / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    padded = torch.nn.functional.pad(image[None, None], (radius,) * 4, mode='reflect')
    smooth = torch.nn.functional.conv2d(padded, kernel.view(1, 1, 1, -1))
    return torch.nn.functional.conv2d(smooth, kernel.view(1, 1, -1, 1))[0, 0]


SPARSE_DENSITY = 0.25


def pair_statistic(mask, outside, sparse_only=False):
    density = blur(mask)
    if sparse_only:
        outside = outside * (density < SPARSE_DENSITY)
    pairs = expected = 0.0
    for dy, dx in ((0, 1), (1, 0)):
        shifted, density_shifted, keep = (torch.roll(x, (dy, dx), (0, 1)) for x in (mask, density, outside))
        both = outside * keep
        pairs += float((mask * shifted * both).sum())
        expected += float((density * density_shifted * both).sum())
    return pairs / expected


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs-dir', type=Path, default=Path('/export/scratch/bkadota/lrb_r8_sync/runs'))
    parser.add_argument('--slice', type=int, default=150, help='position in the dev half')
    parser.add_argument('--out', type=Path,
                        default=REPO / 'reports/multistep_adaptivity__spaced_deterministic_draw/stage0')
    args = parser.parse_args()
    loader_args = types.SimpleNamespace(workers=2, val_half='dev', data_root=[], chunk=1, device='cuda')

    panels, stats = {}, {}
    for short, run_name in RUNS.items():
        run = args.runs_dir / run_name
        dataset, collate = scorer.val_data(run, loader_args)
        for label, (selection, seed) in RULES.items():
            model, checkpoint = scorer.load_run(run, 'last_model.pt', 'cuda', selection=selection)
            part = scorer.labelled(collate([dataset[args.slice]]), checkpoint['options'], 'cuda')
            thresholds = selection_thresholds(model.sampler, seed, [args.slice], model.num_step, model.shape, 'cuda')
            with torch.no_grad():
                masks, _ = model.sample_trajectory(part['kspace'], part['labels'], thresholds)
                calibration, valid = model._initial_masks(part['kspace'])
            masks = [m[0, 0].float().cpu() for m in masks]
            outside = (valid[0, 0].float().cpu() * (1 - calibration[0, 0].float().cpu()))
            panels[short, label] = (calibration[0, 0].cpu(), masks)
            stats[f'{short} | {label}'] = {'g1': pair_statistic(masks[-1] * outside, outside),
                                          'g1_sparse': pair_statistic(masks[-1] * outside, outside, sparse_only=True),
                                          'sampled': int(masks[-1].sum())}
            del model
    blue = scorer.load_run(args.runs_dir / RUNS['L_fscr1'], 'last_model.pt', 'cpu', selection='blue_noise')[0]
    blue_map = blue.sampler.blue_noise

    figure, axes = plt.subplots(len(RUNS) * len(RULES), 3, figsize=(10.5, 3.3 * len(RUNS) * len(RULES)))
    for row, ((short, label), (calibration, masks)) in enumerate(panels.items()):
        final = masks[-1].numpy()
        colour = np.ones((*final.shape, 3))
        previous = calibration.numpy()
        for step, mask in enumerate(masks):
            new = (mask.numpy() - previous) > 0
            colour[new] = STEP_COLOURS[step % len(STEP_COLOURS)]
            previous = mask.numpy()
        colour[calibration.numpy() > 0] = 0
        g1, sparse = stats[f'{short} | {label}']['g1'], stats[f'{short} | {label}']['g1_sparse']
        axes[row, 0].imshow(final, cmap='gray_r', interpolation='nearest')
        axes[row, 0].add_patch(plt.Rectangle((CROP[1].start, CROP[0].start), 64, 64, fill=False, edgecolor='red'))
        axes[row, 0].set_title(f'{short}: {label}\ng1 = {g1:.2f}, sparse part {sparse:.2f} (1 = independent)', fontsize=9)
        axes[row, 1].imshow(final[CROP], cmap='gray_r', interpolation='nearest')
        axes[row, 1].set_title('64 x 64 crop', fontsize=9)
        axes[row, 2].imshow(colour[CROP], interpolation='nearest')
        axes[row, 2].set_title('crop, new samples by step\n(blue 1, orange 2, green 3, red 4)' if len(masks) > 1
                               else 'crop', fontsize=9)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'figures').mkdir(exist_ok=True)
    figure.tight_layout()
    figure.savefig(args.out / 'figures' / 'stage0_masks.png', dpi=110)

    figure, axis = plt.subplots(1, 2, figsize=(8, 4))
    axis[0].imshow(blue_map.numpy(), cmap='gray', interpolation='nearest')
    axis[0].set_title('blue-noise threshold map (320 x 320)', fontsize=9)
    axis[1].imshow((blue_map.numpy() < 0.125)[:64, :64], cmap='gray_r', interpolation='nearest')
    axis[1].set_title('map < 0.125 (flat density 1/8), 64 x 64 crop', fontsize=9)
    for a in axis:
        a.set_xticks([])
        a.set_yticks([])
    figure.tight_layout()
    figure.savefig(args.out / 'figures' / 'blue_noise_map.png', dpi=110)
    (args.out / 'mask_spacing.json').write_text(json.dumps({'slice': args.slice, **stats}, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
