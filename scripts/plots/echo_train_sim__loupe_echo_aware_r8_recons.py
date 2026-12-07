"""Reconstructions of echo_train_sim__loupe_echo_aware_r8 on the same val slices: E_s<seed> in its echo world, U_s<seed>
in that same echo world, and U_s<seed> echo off, with error maps on one scale per slice and each run's drawn mask.

Slices: the 25th, 50th and 75th percentile of E_s<seed>'s per-slice PSNR in its score (scripts/launch/local/
echo_train_sim__loupe_echo_aware_r8.sh score), drawn with the scorer's first draw seed, so the PSNRs in the titles are
the score's own.

    python scripts/plots/echo_train_sim__loupe_echo_aware_r8_recons.py \
        --runs /export/scratch/bkadota/echo_train_sim__loupe_echo_aware_r8/runs \
        --scores /export/scratch/bkadota/echo_train_sim__loupe_echo_aware_r8/scores \
        --report reports/echo_train_sim__loupe_echo_aware_r8 --seed 42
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

import _path  # noqa: F401
import eval_multistep_adaptivity as scorer  # scripts/eval, on the path through _path
from activemri.utils.multistep import masked_slice_metrics, step_thresholds

PERCENTILES = (25, 50, 75)
ERROR_PERCENTILE = 99.5  # of the E and U-echo errors inside the metric mask: the shared error-map ceiling per slice


def chosen_slices(scores, name):
    """{percentile: dataset index} by the score's per-slice PSNR (mean over draw seeds)."""
    arrays = np.load(scores / f'{name}.npz')
    psnr = arrays['psnr'].mean(axis=1)
    order = np.argsort(psnr)
    return {q: int(arrays['dataset_index'][order[int(round(q / 100 * (len(order) - 1)))]]) for q in PERCENTILES}


@torch.no_grad()
def reconstruct(model, part, dataset_index, draw_seed, device):
    """(image [H, W], mask [H, W], psnr) of `model` on one slice, as the scorer reconstructs it."""
    sense_maps, _ = model.sense_maps_for(part['kspace'], model.start_echo_acquisition(part['kspace'], part['contrasts'],
                                                                                      part['slices']))
    calibration, _ = model._initial_masks(part['kspace'])
    thresholds = step_thresholds(draw_seed, [dataset_index], model.num_step, model.shape, device)
    masks, _ = model.sample_trajectory(part['kspace'], part['labels'], thresholds, **scorer.echo_inputs(model, part))
    image = model.reconstruct_from_mask(part['kspace'], masks[-1], sense_maps, part['labels'],
                                        **scorer.echo_acquisition(model, part, masks, calibration))
    psnr = masked_slice_metrics(image, part['target'], part['metric_mask'])['psnr'].item()
    return image[0, 0].float().cpu().numpy(), masks[-1][0, 0].cpu().numpy(), psnr


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    aware_run, unaware_run = args.runs / f'E_s{args.seed}', args.runs / f'U_s{args.seed}'
    aware, aware_checkpoint = scorer.load_run(aware_run, 'last_model.pt', args.device)
    unaware_echo, _ = scorer.load_run(unaware_run, 'last_model.pt', args.device, echo_world=aware_run)
    unaware_off, _ = scorer.load_run(unaware_run, 'last_model.pt', args.device)
    options = aware_checkpoint['options']
    draw_seed = json.loads((args.scores / f'E_s{args.seed}.json').read_text())['draw_seeds'][0]
    dataset, collate = scorer.val_data(aware_run, SimpleNamespace(workers=0, val_half='all', data_root=[]))
    slices = chosen_slices(args.scores, f'E_s{args.seed}')

    columns = ['target', 'E (aware), echo on', 'U (unaware), echo on', 'U (unaware), echo off',
               '|E - target|', '|U echo on - target|', '|U echo off - target|', 'E mask', 'U mask']
    figure, axes = plt.subplots(len(slices), len(columns), figsize=(2.6 * len(columns), 2.9 * len(slices)),
                                layout='constrained')
    rows = {}
    for row, (percentile, index) in enumerate(slices.items()):
        part = scorer.labelled(collate([dataset[index]]), options, args.device)
        target = part['target'][0, 0].float().cpu().numpy()
        metric_mask = part['metric_mask'][0, 0].cpu().numpy() > 0
        results = {name: reconstruct(model, part, index, draw_seed, args.device)
                   for name, model in (('E', aware), ('U_echo', unaware_echo), ('U_off', unaware_off))}
        errors = {name: np.abs(image - target) * metric_mask for name, (image, _, _) in results.items()}
        ceiling = np.percentile(np.concatenate([errors['E'][metric_mask], errors['U_echo'][metric_mask]]),
                                ERROR_PERCENTILE)
        peak = target[metric_mask].max()
        panels = [(target, 'gray', 0, peak)] + [(results[n][0], 'gray', 0, peak) for n in ('E', 'U_echo', 'U_off')] + \
                 [(errors[n], 'magma', 0, ceiling) for n in ('E', 'U_echo', 'U_off')] + \
                 [(results['E'][1], 'gray', 0, 1), (results['U_echo'][1], 'gray', 0, 1)]
        psnrs = {n: results[n][2] for n in results}
        fname, slice_id = part['slices'][0] if part['slices'] else ('', -1)
        rows[percentile] = {'dataset_index': index, 'file': fname, 'slice': slice_id, 'psnr_db': psnrs}
        for column, (image, cmap, low, high) in enumerate(panels):
            axis = axes[row, column]
            axis.imshow(image, cmap=cmap, vmin=low, vmax=high)
            axis.set_xticks([])
            axis.set_yticks([])
            title = columns[column]
            if column in (1, 2, 3):
                title += f'\n{psnrs[("E", "U_echo", "U_off")[column - 1]]:.2f} dB'
            elif column == 4:
                title += f'\nscale 0-{ceiling / peak:.3f} of target max'
            if row == 0 or column in (1, 2, 3, 4):
                axis.set_title(title, fontsize=9)
        axes[row, 0].set_ylabel(f'E PSNR p{percentile}\n{Path(fname).stem[-12:]} slice {slice_id}', fontsize=9)
    figure.suptitle(f'Seed {args.seed}: E and U decode the same echo-train data (option B, noise 1); U echo off is '
                    "U's own world. Masks: one draw (scorer seed); columns are ky, echoes run left (first) to right (last)",
                    fontsize=10)
    figures = args.report / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures / f'recons_s{args.seed}.png', dpi=100)
    (args.report / f'recons_s{args.seed}.json').write_text(json.dumps(rows, indent=1) + '\n')
    print(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
