"""Sampling mask and echo ordering of echo_train_sim__loupe_echo_aware_r8 on one val slice.

The mask is the run's own LOUPE draw (the scorer's first draw seed). The echo each sample is read at is not learned:
the simulator's `linear_ky` rule ranks the new samples by column (then row) and splits them into equal echo bins, first
echo leftmost; the 10x10 calibration centre stays at the centre echo. Both arms get the same rule when scored on
echo-train data, so U's mask is shown in E's echo world. Bottom row: the FLAIR echo signals each tissue is read with
(option B), relative to the centre echo; the reconstructor divides by the representative (WM) curve.

    python scripts/plots/echo_train_sim__loupe_echo_aware_r8_ordering.py \
        --runs /export/scratch/bkadota/echo_train_sim__loupe_echo_aware_r8/runs \
        --scores reports/echo_train_sim__loupe_echo_aware_r8/scores --out figures/ordering_s42.png --seed 42 --index 23
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm

import _path  # noqa: F401
import eval_multistep_adaptivity as scorer
from activemri.physics.brain_tissue_maps import TISSUES as BRAIN_MAP_TISSUES
from activemri.utils.multistep import step_thresholds

FLAIR = 'FLAIR'


@torch.no_grad()
def acquisition_of(model, part, index, draw_seed, device):
    """(mask [H, W], echo index [H, W], representative weight W_A [H, W]) of `model`'s draw on one slice."""
    calibration, _ = model._initial_masks(part['kspace'])
    thresholds = step_thresholds(draw_seed, [index], model.num_step, model.shape, device)
    masks, _ = model.sample_trajectory(part['kspace'], part['labels'], thresholds, **scorer.echo_inputs(model, part))
    acquisition = model.echo_acquisition_for(part['kspace'], masks, calibration, part['contrasts'], part['slices'])
    mask = masks[-1][0, 0].cpu().numpy() > 0
    return (mask, acquisition.echoes[0, 0].cpu().numpy(), model.echo_train.weights(acquisition)[0, 0].cpu().numpy(),
            calibration[0, 0].cpu().numpy() > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--index', type=int, default=23, help='val dataset index (23: the median-PSNR slice of E_s42)')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    aware_run, unaware_run = args.runs / f'E_s{args.seed}', args.runs / f'U_s{args.seed}'
    aware, checkpoint = scorer.load_run(aware_run, 'last_model.pt', args.device)
    unaware, _ = scorer.load_run(unaware_run, 'last_model.pt', args.device, echo_world=aware_run)
    draw_seed = json.loads((args.scores / f'E_s{args.seed}.json').read_text())['draw_seeds'][0]
    dataset, collate = scorer.val_data(aware_run, SimpleNamespace(workers=0, val_half='all', data_root=[]))
    part = scorer.labelled(collate([dataset[args.index]]), checkpoint['options'], args.device)
    simulator = aware.echo_train
    relative, centre = simulator.relative_signals[FLAIR]
    train_length = relative.numel()

    figure = plt.figure(figsize=(19, 10.5), layout='constrained')
    grid = figure.add_gridspec(3, 4, height_ratios=[1, 1, 0.8])
    for row, (label, model) in enumerate((('E (trained with echo trains)', aware),
                                          ('U (trained without), scored on echo-train data', unaware))):
        mask, echoes, weights, calibration = acquisition_of(model, part, args.index, draw_seed, args.device)
        new = mask & ~calibration
        axis = figure.add_subplot(grid[row, 0])
        axis.imshow(mask, cmap='gray', interpolation='nearest')
        axis.set_title(f'{label}\nsampling mask: {mask.sum()} samples ({new.sum()} new + {calibration.sum()} centre)',
                       fontsize=10)
        axis = figure.add_subplot(grid[row, 1])
        shown = axis.imshow(np.where(mask, echoes, np.nan), cmap='turbo', vmin=0, vmax=train_length - 1,
                            interpolation='nearest')
        axis.set_title(f'echo index per sample (linear_ky rule, {train_length}-echo train)\n'
                       f'centre echo {centre}: calibration block', fontsize=10)
        figure.colorbar(shown, ax=axis, shrink=0.8, label='echo (0 = first)')
        axis = figure.add_subplot(grid[row, 2])
        shown = axis.imshow(np.where(mask, weights, np.nan), cmap='magma',
                            norm=LogNorm(vmin=weights[mask].min(), vmax=weights[mask].max()), interpolation='nearest')
        axis.set_title(f'representative weight W_A per sample\n{(weights[new] < 1).mean():.0%} of new samples below 1 '
                       '(dimmer than the centre echo)', fontsize=10)
        figure.colorbar(shown, ax=axis, shrink=0.8, label='W_A (centre echo = 1)')
        axis = figure.add_subplot(grid[row, 3])
        columns = np.arange(mask.shape[1]) - mask.shape[1] // 2
        counts = new.sum(axis=0)
        mean_echo = np.where(counts > 0, (echoes * new).sum(axis=0) / np.maximum(counts, 1), np.nan)
        axis.bar(columns, counts, width=1.0, color='#9aa7b8', label='new samples per column')
        axis.set_ylabel('new samples per ky column', fontsize=9)
        axis.set_xlabel('ky column from centre (px)', fontsize=9)
        twin = axis.twinx()
        twin.plot(columns, mean_echo, color='#eb6834', lw=1.5, label='mean echo of the column')
        twin.axhline(centre, color='#eb6834', ls=':', lw=1)
        twin.set_ylim(0, train_length)
        twin.set_ylabel('echo index', fontsize=9, color='#eb6834')
        centre_column_echo = mean_echo[mask.shape[1] // 2 - 6] if counts[mask.shape[1] // 2 - 6] else np.nan
        axis.set_title(f'samples and echo by column\n(just left of DC: echo ~{centre_column_echo:.0f})', fontsize=10)
    axis = figure.add_subplot(grid[2, :2])
    echoes_axis = np.arange(train_length)
    tissue_signals = simulator.tissue_signals[FLAIR].cpu().numpy() if simulator.tissue_signals is not None else None
    if tissue_signals is not None:
        for name, curve in zip(BRAIN_MAP_TISSUES, tissue_signals):
            axis.plot(echoes_axis, curve, lw=1.5, label=f'{name} (option B)')
    axis.plot(echoes_axis, relative.cpu().numpy(), color='k', lw=2, ls='--', label='representative W_A (WM; what DC divides by)')
    axis.axvline(centre, color='grey', ls=':', lw=1)
    axis.set(xlabel='echo index (ESP 5 ms)', ylabel='signal / signal at centre echo', yscale='log',
             title='FLAIR echo signals each tissue is read with')
    axis.legend(fontsize=9, frameon=False)
    axis = figure.add_subplot(grid[2, 2:])
    axis.axis('off')
    axis.text(0, 0.95, 'How the ordering is made', fontsize=11, weight='bold', va='top')
    axis.text(0, 0.8, '1. The model (LOUPE) draws the mask: this is the only learned part.\n'
                      '2. The simulator orders the new samples by a fixed rule (linear_ky): rank by ky column,\n'
                      '    then kz row, split into equal echo bins, first echo leftmost. The 10x10 centre is read at\n'
                      f'    the centre echo ({centre}). No learned or echo-aware reordering, in either arm.\n'
                      '3. Each sample is weighted by its echo (per tissue in option B), noise added, then divided\n'
                      '    by W_A before the VarNet sees it.\n'
                      'E differs from U only in having trained on step 3, so its mask was shaped by the rule\n'
                      'through the reconstruction loss (the echo assignment itself passes no gradient).',
              fontsize=10, va='top', family='monospace')
    fname, slice_id = part['slices'][0]
    figure.suptitle(f'Seed {args.seed}, {Path(fname).stem} slice {slice_id} (val index {args.index}), draw seed {draw_seed}',
                    fontsize=12)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=100)
    print(args.out)


if __name__ == '__main__':
    main()
