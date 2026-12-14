"""E1 figures, through the same snapshot scorer and hooks as `score_geometry.py`.

1. figures/training_curves.png: the four runs' trainer validation PSNR (dB, dev half, the trainer's own draw) and
   train / val L1 loss per epoch, from their train_sequential.log. Dotted line: learning-rate drop (x 0.1, epoch 90).
2. figures/maps.png: LOUPE's sampling probability on one reduced-FOV holdout slice as trained (`none`) and under the
   `phys`, `extent` and `mirror` maps, white and blue runs; the box is the slice's acquired k-space region.
3. figures/masks.png: every arm's final mask on that slice (white: draw seed 1; blue: the fixed mask), F's samples
   coloured by step; the share of non-centre samples right of the centre column in each title.
4. figures/recons.png: target and, per arm, reconstruction and |error| (x 5) on that slice with its PSNR (dB).
5. figures/per_volume.png: per non-standard-FOV volume, F_white - L_white and each warp - none (dB), and the side share
   of each arm by stratum.
6. figures/kspace_side.png (post hoc, from realness_probe.py): per val volume, the coil-summed k-space energy right minus
   left of the centre column against F_white - L_white, F_white's side share and L_white's mirror cost.

The slice is the median-PSNR slice of `L_white_s42__none` among the holdout `reduced_fov` slices, leaving out the
volumes given with --skip-volume (202_6000521: its target has a horizontal zipper line that dominates every error map).

    CUDA_VISIBLE_DEVICES=0 python reports/multistep_adaptivity__phase_fov_geometry/analysis/geometry_figures.py \
        --snapshot <phase_fov_geometry__run-3ed462c> --runs <runs> --scores <scores> --out <report>/figures
"""
import argparse
import csv
import json
import re
import sys
import types
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_geometry  # noqa: E402

RUN_LABELS = {'L_white_s42': 'LOUPE, coin flip', 'L_blue_s42': 'LOUPE, blue noise',
              'F_white_s42': 'F (4-step SeqMRI), coin flip', 'F_blue_s42': 'F (4-step SeqMRI), blue noise'}
MAP_LABELS = {'none': 'as trained', 'phys': 'physical-frequency warp', 'extent': 'acquired-extent warp',
              'mirror': 'point-mirrored'}
ARMS = [('L_white_s42', 'none'), ('L_white_s42', 'phys'), ('L_white_s42', 'extent'), ('L_white_s42', 'mirror'),
        ('L_blue_s42', 'none'), ('L_blue_s42', 'phys'), ('L_blue_s42', 'extent'), ('L_blue_s42', 'mirror'),
        ('F_white_s42', 'none'), ('F_blue_s42', 'none')]
STEP_COLOURS = [(0.12, 0.47, 0.71), (1.0, 0.5, 0.05), (0.17, 0.63, 0.17), (0.84, 0.15, 0.16)]
VAL = re.compile(r'\[brain\] .*PSNR=([0-9.]+)')
EPOCH = re.compile(r'Epoch = \[\s*(\d+)/.*TrainLoss = ([0-9.]+) ValLoss = ([0-9.]+)')
STRATA = ('reduced_fov', 'reduced_fov_4ch', 'mid_fov', 'standard_fov')


def curves(log):
    rows, psnr = [], None
    for line in log.read_text().splitlines():
        if (match := VAL.search(line)):
            psnr = float(match.group(1))
        elif (match := EPOCH.search(line)):
            rows.append((int(match.group(1)), float(match.group(2)), float(match.group(3)), psnr))
    return np.array(rows, dtype=float)


def plot_curves(runs, out):
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for run, label in RUN_LABELS.items():
        data = curves(runs / run / 'train_sequential.log')
        style = '-' if run.startswith('L_') else '--'
        axes[0].plot(data[:, 0], data[:, 3], style, label=f'{run} ({label})')
        axes[1].plot(data[:, 0], data[:, 1], style)
        axes[2].plot(data[:, 0], data[:, 2], style)
    for axis, title in zip(axes, ('trainer validation PSNR, dB (dev half, its own draw)', 'train L1 loss',
                                  'validation L1 loss')):
        axis.axvline(90, color='grey', linestyle=':', linewidth=1)
        axis.set_xlabel('epoch')
        axis.set_title(title, fontsize=10)
    axes[0].set_ylim(32.5, 35.2)
    axes[1].set_ylim(0.0225, 0.026)
    axes[2].set_ylim(0.0235, 0.032)
    axes[0].legend(fontsize=8, loc='lower right')
    figure.tight_layout()
    figure.savefig(out / 'training_curves.png', dpi=110)
    plt.close(figure)


def pick_slice(scores, geometry, skip_volumes):
    z = np.load(scores / 'L_white_s42__none.npz', allow_pickle=True)
    candidates = [i for i, v in enumerate(z['volume'])
                  if geometry[v]['stratum'] == 'reduced_fov' and geometry[v]['val_half'] == 'holdout'
                  and v not in skip_volumes]
    psnr = z['psnr'][candidates].mean(1)
    chosen = candidates[np.argsort(psnr)[len(psnr) // 2]]
    return int(z['dataset_index'][chosen]), str(z['volume'][chosen]), int(z['slice_id'][chosen])


def arm_outputs(snapshot, geometry_path, runs, run, map_kind, index, device):
    scorer = score_geometry.load_scorer(snapshot)
    hooks = score_geometry.Hooks(map_kind, score_geometry.read_geometry(geometry_path))
    datasets_config = scorer.datasets_config

    def local_datasets_config(run_dir, score_args):
        cfg = datasets_config(run_dir, score_args)
        cfg.datasets.roots.hpc = score_geometry.LOCAL_DATA_ROOT
        cfg.datasets.train_tier = 'S'
        return cfg

    scorer.datasets_config = local_datasets_config
    loader_args = types.SimpleNamespace(workers=2, val_half='all', data_root=[], chunk=1, device=device)
    dataset, collate = scorer.val_data(runs / run, loader_args)
    model, checkpoint = scorer.load_run(runs / run, 'last_model.pt', device)
    model = hooks.wrap_model(model)
    batch = collate([dataset[index]])
    part = scorer.labelled(batch, checkpoint['options'], device)
    hooks.batches[id(part['kspace'])] = (list(batch['fname']), batch['slice_id'].tolist())
    seed = 0 if 'blue' in run else 1
    with torch.no_grad():
        thresholds = scorer.selection_thresholds(model.sampler, seed, [index], model.num_step, model.shape, device)
        masks, _ = model.sample_trajectory(part['kspace'], part['labels'], thresholds)
        calibration, valid = model._initial_masks(part['kspace'])
        sense_maps, _ = model.sense_maps_for(part['kspace'], None)
        recon = model.reconstruct_from_mask(part['kspace'], masks[-1], sense_maps, part['labels'])
        scores = scorer.masked_slice_metrics(recon, part['target'], part['metric_mask'])
        probability = None
        if model.sampler.is_loupe:
            hooks.current = list(batch['fname'])
            grid_shape_nhwc = torch.zeros(1, *model.shape, 1, device=device)
            probability = model.sampler.mask_net(grid_shape_nhwc, part['labels'])[0, ..., 0].float().cpu().numpy()
    side = hooks.side
    return {'masks': [m[0, 0].float().cpu().numpy() for m in masks], 'calibration': calibration[0, 0].float().cpu().numpy(),
            'valid': valid[0, 0].float().cpu().numpy(), 'recon': recon[0].abs().squeeze().float().cpu().numpy(),
            'target': part['target'][0].abs().squeeze().float().cpu().numpy(),
            'metric_mask': part['metric_mask'][0].squeeze().float().cpu().numpy(),
            'psnr': float(scores['psnr'][0]), 'probability': probability,
            'side_share': side['right'][-1] / max(side['right'][-1] + side['left'][-1], 1)}


def extent_box(valid):
    rows, cols = np.nonzero(valid)
    return plt.Rectangle((cols.min() - 0.5, rows.min() - 0.5), cols.max() - cols.min() + 1, rows.max() - rows.min() + 1,
                         fill=False, edgecolor='red', linewidth=0.8)


def plot_maps(outputs, title, out):
    figure, axes = plt.subplots(2, 4, figsize=(16, 8.4))
    for row, run in enumerate(('L_white_s42', 'L_blue_s42')):
        for col, map_kind in enumerate(('none', 'phys', 'extent', 'mirror')):
            o = outputs[(run, map_kind)]
            image = axes[row, col].imshow(o['probability'], cmap='magma', vmin=0, vmax=1, interpolation='nearest')
            axes[row, col].add_patch(extent_box(o['valid']))
            axes[row, col].set_title(f'{run} ({RUN_LABELS[run]})\n{map_kind}: {MAP_LABELS[map_kind]}', fontsize=9)
            axes[row, col].set_xlabel('phase-encode column', fontsize=8)
            axes[row, col].set_ylabel('readout row', fontsize=8)
    figure.colorbar(image, ax=axes, shrink=0.6, label='sampling probability before the budget rescale')
    figure.suptitle(f'LOUPE probability maps on {title}; red box: acquired k-space', fontsize=11)
    figure.savefig(out / 'maps.png', dpi=100)
    plt.close(figure)


def plot_masks(outputs, title, out):
    figure, axes = plt.subplots(2, 5, figsize=(20, 8.6))
    for axis, (run, map_kind) in zip(axes.flat, ARMS):
        o = outputs[(run, map_kind)]
        colour = np.ones((*o['calibration'].shape, 3))
        previous = o['calibration']
        for step, mask in enumerate(o['masks']):
            colour[(mask - previous) > 0] = STEP_COLOURS[step % len(STEP_COLOURS)] if len(o['masks']) > 1 else (0, 0, 0)
            previous = mask
        colour[o['calibration'] > 0] = 0
        axis.imshow(colour, interpolation='nearest')
        axis.add_patch(extent_box(o['valid']))
        axis.axvline(score_geometry.GRID_CENTRE, color='grey', linewidth=0.5)
        axis.set_title(f'{run}, {map_kind}\nright-of-centre share {o["side_share"]:.2f}', fontsize=9)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle(f'Final masks on {title} (white: coin-flip draw seed 1; blue: fixed mask). F: new samples by step '
                    '(blue 1, orange 2, green 3, red 4); red box: acquired k-space; grey line: centre column', fontsize=10)
    figure.tight_layout()
    figure.savefig(out / 'masks.png', dpi=90)
    plt.close(figure)


def plot_recons(outputs, title, out):
    shown = [('L_white_s42', 'none'), ('L_white_s42', 'phys'), ('L_white_s42', 'mirror'), ('L_blue_s42', 'none'),
             ('F_white_s42', 'none'), ('F_blue_s42', 'none')]
    reference = outputs[shown[0]]
    target = reference['target']
    scale = np.percentile(target[reference['metric_mask'] > 0], 99.5)
    figure, axes = plt.subplots(2, len(shown) + 1, figsize=(3.2 * (len(shown) + 1), 6.8))
    axes[0, 0].imshow(target, cmap='gray', vmin=0, vmax=scale)
    axes[0, 0].set_title('fully sampled target', fontsize=9)
    axes[1, 0].imshow(reference['metric_mask'], cmap='gray')
    axes[1, 0].set_title('metric mask', fontsize=9)
    for col, key in enumerate(shown, start=1):
        o = outputs[key]
        axes[0, col].imshow(o['recon'], cmap='gray', vmin=0, vmax=scale)
        axes[0, col].set_title(f'{key[0]}, {key[1]}\nPSNR {o["psnr"]:.2f} dB', fontsize=9)
        axes[1, col].imshow(np.abs(o['recon'] - target) * o['metric_mask'], cmap='inferno', vmin=0, vmax=scale / 5)
        axes[1, col].set_title('|error| x 5, inside the metric mask', fontsize=9)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle(f'Reconstructions on {title}', fontsize=11)
    figure.tight_layout()
    figure.savefig(out / 'recons.png', dpi=90)
    plt.close(figure)


def plot_per_volume(results, out):
    contrasts = results['contrasts']
    names = ['F_white_s42__none - L_white_s42__none', 'L_white_s42__phys - L_white_s42__none',
             'L_white_s42__extent - L_white_s42__none', 'L_white_s42__mirror - L_white_s42__none',
             'L_blue_s42__phys - L_blue_s42__none', 'L_blue_s42__mirror - L_blue_s42__none']
    volumes = sorted(v for v in contrasts[names[0]]['all']['per_volume']
                     if v in contrasts[names[0]].get('reduced_fov', {}).get('per_volume', {})
                     or v in contrasts[names[0]].get('reduced_fov_4ch', {}).get('per_volume', {})
                     or v in contrasts[names[0]].get('mid_fov', {}).get('per_volume', {}))
    figure, axes = plt.subplots(1, 2, figsize=(17, 5), gridspec_kw={'width_ratios': [2.2, 1]})
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        values = [contrasts[name]['all']['per_volume'][v] for v in volumes]
        axes[0].bar(np.arange(len(volumes)) + i * width, values, width, label=name)
    axes[0].axhline(0, color='black', linewidth=0.6)
    axes[0].set_xticks(np.arange(len(volumes)) + 0.4 - width / 2)
    axes[0].set_xticklabels([v.removeprefix('file_brain_AXFLAIR_').removesuffix('.h5') for v in volumes], rotation=30,
                            fontsize=8)
    axes[0].set_ylabel('PSNR difference, dB (volume mean)')
    axes[0].set_title('Non-standard phase-FOV volumes', fontsize=10)
    axes[0].legend(fontsize=7)
    readouts = results['readouts']
    arms = ['L_white_s42__none', 'L_blue_s42__none', 'L_white_s42__mirror', 'F_white_s42__none', 'F_blue_s42__none']
    width = 0.8 / len(arms)
    for i, arm in enumerate(arms):
        axes[1].bar(np.arange(len(STRATA)) + i * width,
                    [readouts[arm][s]['side_share']['mean'] for s in STRATA], width, label=arm)
    axes[1].axhline(0.5, color='grey', linestyle=':', linewidth=0.8)
    axes[1].set_xticks(np.arange(len(STRATA)) + 0.4 - width / 2)
    axes[1].set_xticklabels(STRATA, fontsize=8)
    axes[1].set_ylabel('right-of-centre share of non-centre samples')
    axes[1].set_title('Which k-space side the final masks fill (0.5 = both)', fontsize=10)
    axes[1].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(out / 'per_volume.png', dpi=100)
    plt.close(figure)


def plot_kspace_side(realness, results, scores, out):
    rows = realness['rows']
    side = np.load(scores / 'F_white_s42__none__side.npz', allow_pickle=True)
    shares = {}
    for v, right, left in zip(side['volume'], side['right'], side['left']):
        shares.setdefault(v, []).append(right / max(right + left, 1))
    contrasts = results['contrasts']
    panels = [('F_white - L_white, dB', contrasts['F_white_s42__none - L_white_s42__none']['all']['per_volume']),
              ("F_white's right-of-centre share", {v: float(np.mean(s)) for v, s in shares.items()}),
              ('L_white mirror - none, dB', contrasts['L_white_s42__mirror - L_white_s42__none']['all']['per_volume'])]
    cluster = np.array(['_AXFLAIR_202_' in r['volume'] and r['pe_lines'] == '198' for r in rows])
    x = np.array([r['kspace_right_minus_left'] for r in rows])
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for axis, (label, values) in zip(axes, panels):
        y = np.array([values[r['volume']] for r in rows])
        axis.scatter(x[~cluster], y[~cluster], s=22, label='other volumes (34)')
        axis.scatter(x[cluster], y[cluster], s=30, marker='s', label='AXFLAIR_202 Aera, 198 lines (6)')
        axis.axvline(0, color='grey', linewidth=0.6)
        axis.set_xlabel('k-space energy, (right - left) / (right + left) of centre column')
        axis.set_ylabel(label)
    axes[0].legend(fontsize=8)
    figure.suptitle('Post hoc: which side of k-space holds more coil energy, against F\'s lead and side', fontsize=11)
    figure.tight_layout()
    figure.savefig(out / 'kspace_side.png', dpi=100)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True, help='analyze_geometry.py geometry_results.json')
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--realness', type=Path, required=True, help="realness_probe.py's realness.json")
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--skip-volume', action='append', default=[])
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plot_curves(args.runs, args.out)
    geometry = {r['file']: r for r in csv.DictReader(open(args.geometry))}
    index, volume, slice_id = pick_slice(args.scores, geometry, set(args.skip_volume))
    title = (f"{volume.removeprefix('file_brain_AXFLAIR_').removesuffix('.h5')} slice {slice_id} "
             f"({geometry[volume]['model']}, {float(geometry[volume]['enc_fov_y_mm']):.0f} mm phase FOV, holdout)")
    outputs = {(run, map_kind): arm_outputs(args.snapshot.resolve(), args.geometry, args.runs, run, map_kind, index,
                                            args.device)
               for run, map_kind in ARMS}
    plot_maps(outputs, title, args.out)
    plot_masks(outputs, title, args.out)
    plot_recons(outputs, title, args.out)
    plot_per_volume(json.loads(args.results.read_text()), args.out)
    plot_kspace_side(json.loads(args.realness.read_text()), json.loads(args.results.read_text()), args.scores, args.out)
    (args.out / 'figure_slice.json').write_text(json.dumps(
        {'dataset_index': index, 'volume': volume, 'slice_id': slice_id,
         'psnr_db': {f'{r}__{m}': outputs[(r, m)]['psnr'] for r, m in ARMS},
         'side_share': {f'{r}__{m}': outputs[(r, m)]['side_share'] for r, m in ARMS}}, indent=1) + '\n')


if __name__ == '__main__':
    main()
