"""E2 figures: training curves, the learned maps, one route-1 val slice's reconstructions, and the scorer's step panels.

1. figures/training_curves.png: per epoch, the trainer's validation PSNR (dB, 307 dev-half slices, its own coin-flip
   draw) and the train / val L1 loss of every E2 run, parsed from its train_sequential.log. The dotted line is the
   learning-rate drop (x 0.1 at epoch 90).
2. figures/maps.png: each run's learned p(k) = sigmoid(10 * logits), before the sampler rescales it to the budget; one
   row per seed. L_shared has one map; L_route has route 0 (every protocol but one) and route 1 (198 acquired columns x
   320 rows, the Aera 198-line 640-readout FLAIR). The last column is each map's column profile (mean p(k) over rows)
   with the centre column (160) and route 1's acquired columns marked. Columns that no slice of a map's route acquires
   keep their random start (p(k) near 0.5) and are never drawn: the sampler draws only inside the acquired region.
3. figures/recon_route1.png: one route-1 val slice, for L_shared_s42, L_route_s42 and F_white_s42 (Stage 1): the
   reconstruction, its absolute error inside the trainer's metric mask, and the final mask (draw seed 1). The slice is
   the middle slice of the route-1 val volume with the median L_shared PSNR (mean over seeds and draws, scores/*.npz).
   Writes results/recon_route1.json with the slice and each panel's PSNR / SSIM.
4. Copies the scorer's step-grid panel of each run (median val volume of the scorer's choice, one row per step) to
   figures/steps_<run>.png.

    CUDA_VISIBLE_DEVICES=0 python reports/multistep_adaptivity__extent_routed_loupe/analysis/e2_figures.py \
        --runs /export/scratch/bkadota/erl_sync/runs --references /export/scratch/bkadota/sdd_sync/runs \
        --data-root hpc=/export/scratch/bkadota/fastmri_raw/{anatomy}
"""
import argparse
import csv
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.dont_write_bytecode = True
REPORT = Path(__file__).resolve().parents[1]
REPO = REPORT.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts' / 'eval'))

from activemri.training.builders import build_dataloaders  # noqa: E402
from activemri.utils.multistep import step_thresholds  # noqa: E402

SEEDS = (42, 43, 44)
ARMS = {'L_shared': 'one map', 'L_route': 'two maps, chosen by acquired extent'}
RECON_RUNS = ('L_shared_s42', 'L_route_s42', 'F_white_s42')
LABELS = {'L_shared_s42': 'LOUPE, one map', 'L_route_s42': 'LOUPE, routed map', 'F_white_s42': 'F (4-step SeqMRI)'}
FIGURE_DRAW = 1
GRID_CENTRE = 160
VAL = re.compile(r'\[brain\] .*PSNR=([0-9.]+)')
EPOCH = re.compile(r'Epoch = \[\s*(\d+)/.*TrainLoss = ([0-9.]+) ValLoss = ([0-9.]+)')


def scorer():
    spec = importlib.util.spec_from_file_location('eval_multistep_adaptivity',
                                                  REPO / 'scripts' / 'eval' / 'eval_multistep_adaptivity.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def curves(log):
    rows, psnr = [], None
    for line in log.read_text().splitlines():
        if (match := VAL.search(line)):
            psnr = float(match.group(1))
        elif (match := EPOCH.search(line)):
            rows.append((int(match.group(1)), float(match.group(2)), float(match.group(3)), psnr))
    return np.array(rows)


def plot_curves(runs, out):
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    colours = {'L_shared': 'tab:blue', 'L_route': 'tab:red'}
    styles = dict(zip(SEEDS, ('-', '--', ':')))
    for arm, label in ARMS.items():
        for seed in SEEDS:
            log = runs / f'{arm}_s{seed}' / 'train_sequential.log'
            if not log.exists():
                continue
            data = curves(log)
            kwargs = {'color': colours[arm], 'linestyle': styles[seed], 'linewidth': 1.2}
            axes[0].plot(data[:, 0], data[:, 3], label=f'{arm}_s{seed} ({label})', **kwargs)
            axes[1].plot(data[:, 0], data[:, 1], **kwargs)
            axes[2].plot(data[:, 0], data[:, 2], **kwargs)
    for axis, title in zip(axes, ('trainer validation PSNR, dB (307 dev slices, its own coin-flip draw)',
                                  'train L1 loss', 'validation L1 loss')):
        axis.axvline(90, color='grey', linestyle=':', linewidth=1)
        axis.set_xlabel('epoch')
        axis.set_title(title, fontsize=10)
    axes[0].set_ylim(32.5, 35.4)
    axes[1].set_ylim(0.0225, 0.026)
    axes[2].set_ylim(0.0235, 0.032)
    axes[0].legend(fontsize=7, loc='lower right')
    figure.tight_layout()
    figure.savefig(out / 'figures' / 'training_curves.png', dpi=110)
    plt.close(figure)


def probability_maps(run):
    checkpoint = torch.load(run / 'last_model.pt', map_location='cpu', weights_only=False)
    logits = checkpoint['model']['sampler.mask_net.mask'][..., 0]
    return torch.sigmoid(10 * logits).numpy()


def acquired_columns(valid):
    columns = np.flatnonzero(valid.any(axis=0))
    return int(columns[0]), int(columns[-1])


def plot_maps(runs, out, route1_columns):
    seeds = [s for s in SEEDS if (runs / f'L_route_s{s}' / 'last_model.pt').exists()
             and (runs / f'L_shared_s{s}' / 'last_model.pt').exists()]
    figure, axes = plt.subplots(len(seeds), 4, figsize=(17, 4.0 * len(seeds)), squeeze=False)
    for row, seed in enumerate(seeds):
        shared = probability_maps(runs / f'L_shared_s{seed}')[0]
        routed = probability_maps(runs / f'L_route_s{seed}')
        panels = [(f'L_shared_s{seed}: the one map', shared, 'tab:blue'),
                  (f'L_route_s{seed}: route 0 (every other protocol)', routed[0], 'tab:green'),
                  (f'L_route_s{seed}: route 1 (198 columns x 320 rows)', routed[1], 'tab:red')]
        for column, (title, values, colour) in enumerate(panels):
            image = axes[row, column].imshow(values, cmap='magma', vmin=0, vmax=1, interpolation='nearest')
            axes[row, column].axvline(GRID_CENTRE, color='cyan', linewidth=0.6)
            if column == 2:
                for edge in route1_columns:
                    axes[row, column].axvline(edge, color='white', linestyle='--', linewidth=0.8)
            axes[row, column].set_title(title, fontsize=9)
            axes[row, column].set_xlabel('phase-encode column (kx)')
            axes[row, column].set_ylabel('readout row')
            axes[row, 3].plot(values.mean(axis=0), color=colour, linewidth=1, label=title.split(': ')[1])
        figure.colorbar(image, ax=axes[row, 2], fraction=0.046, label='p(k)')
        axes[row, 3].axvline(GRID_CENTRE, color='cyan', linewidth=0.8, label='centre column 160')
        for index, edge in enumerate(route1_columns):
            axes[row, 3].axvline(edge, color='grey', linestyle='--', linewidth=0.8,
                                 label='route 1 acquired columns' if index == 0 else None)
        axes[row, 3].set_xlabel('phase-encode column (kx)')
        axes[row, 3].set_ylabel('mean p(k) over rows')
        axes[row, 3].set_title(f'seed {seed}: column profiles', fontsize=9)
        axes[row, 3].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(out / 'figures' / 'maps.png', dpi=90)
    plt.close(figure)


def figure_slice(scores, census):
    with open(census) as f:
        route1 = {row['file'] for row in csv.DictReader(f) if row['route'] == '1' and row['split'] == 'val'}
    loaded = [np.load(scores / f'L_shared_s{seed}__val.npz', allow_pickle=True) for seed in SEEDS
              if (scores / f'L_shared_s{seed}__val.npz').exists()]
    volume, slice_id, index = loaded[0]['volume'], loaded[0]['slice_id'], loaded[0]['dataset_index']
    psnr = np.mean([d['psnr'].mean(axis=1) for d in loaded], axis=0)
    names = sorted(set(volume) & route1, key=lambda v: psnr[volume == v].mean())
    chosen = names[len(names) // 2]
    rows = np.flatnonzero(volume == chosen)
    rows = rows[np.argsort(slice_id[rows])]
    middle = rows[len(rows) // 2]
    return {'volume': chosen, 'slice_id': int(slice_id[middle]), 'dataset_index': int(index[middle]),
            'volume_psnr_L_shared_seed_mean': {v: float(psnr[volume == v].mean()) for v in names}}


def reconstruct(module, run, dataset, collate, index, device):
    model, checkpoint = module.load_run(run, 'last_model.pt', device)
    part = module.labelled(collate([dataset[index]]), checkpoint['options'], device)
    with torch.no_grad():
        sense_maps, _ = model.sense_maps_for(part['kspace'], model.start_echo_acquisition(
            part['kspace'], part['contrasts'], part['slices']))
        _, valid = model._initial_masks(part['kspace'])
        thresholds = step_thresholds(FIGURE_DRAW, [index], model.num_step, model.shape, device)
        masks, _ = model.sample_trajectory(part['kspace'], part['labels'], thresholds, **module.echo_inputs(model, part))
        recon = model.reconstruct_from_mask(part['kspace'], masks[-1], sense_maps, part['labels'],
                                            **module.echo_acquisition(model, part, masks, None))
        scores = module.masked_slice_metrics(recon, part['target'], part['metric_mask'])
    to_image = lambda tensor: tensor[0, 0].float().cpu().numpy()  # noqa: E731
    return {'recon': to_image(recon), 'target': to_image(part['target']), 'metric_mask': to_image(part['metric_mask']),
            'mask': to_image(masks[-1]), 'valid': to_image(valid),
            'psnr': float(scores['psnr'][0]), 'ssim': float(scores['ssim'][0])}


def plot_recon(module, runs, references, args, out):
    chosen = figure_slice(REPORT / 'scores', REPORT / 'results' / 'route_census_tierF.csv')
    paths = {'L_shared_s42': runs / 'L_shared_s42', 'L_route_s42': runs / 'L_route_s42',
             'F_white_s42': references / 'F_white_s42'}
    cfg = module.datasets_config(paths['L_route_s42'], argparse.Namespace(
        workers=2, val_half='all', val_split='val', data_root=args.data_root))
    cfg.datasets.train_tier = 'S'
    _, val_loader = build_dataloaders(cfg)
    dataset, collate = val_loader.dataset, val_loader.collate_fn
    panels = {name: reconstruct(module, paths[name], dataset, collate, chosen['dataset_index'], args.device)
              for name in RECON_RUNS}
    target = panels['L_shared_s42']['target'] * panels['L_shared_s42']['metric_mask']
    top = float(np.percentile(target, 99.5))
    errors = {name: np.abs(p['recon'] - p['target']) * p['metric_mask'] for name, p in panels.items()}
    error_top = max(float(np.percentile(e, 99.5)) for e in errors.values())

    figure, axes = plt.subplots(3, len(RECON_RUNS) + 1, figsize=(4.2 * (len(RECON_RUNS) + 1), 12.6))
    axes[0, 0].imshow(target, cmap='gray', vmin=0, vmax=top)
    axes[0, 0].set_title(f"reference\n{chosen['volume'].removesuffix('.h5')} slice {chosen['slice_id']}", fontsize=9)
    axes[1, 0].imshow(panels['L_shared_s42']['metric_mask'], cmap='gray')
    axes[1, 0].set_title('trainer metric mask', fontsize=9)
    axes[2, 0].imshow(panels['L_shared_s42']['valid'], cmap='gray_r', interpolation='nearest')
    axes[2, 0].set_title('acquired k-space (valid region)', fontsize=9)
    for column, name in enumerate(RECON_RUNS, start=1):
        p = panels[name]
        axes[0, column].imshow(p['recon'] * p['metric_mask'], cmap='gray', vmin=0, vmax=top)
        axes[0, column].set_title(f"{name} ({LABELS[name]})\nPSNR {p['psnr']:.2f} dB, SSIM {p['ssim']:.4f}", fontsize=9)
        axes[1, column].imshow(errors[name], cmap='inferno', vmin=0, vmax=error_top)
        axes[1, column].set_title('|error| inside the metric mask (shared scale)', fontsize=9)
        right = int((p['mask'] * p['valid'])[:, GRID_CENTRE + 1:].sum())
        left = int((p['mask'] * p['valid'])[:, :GRID_CENTRE].sum())
        axes[2, column].imshow(p['mask'], cmap='gray_r', interpolation='nearest')
        axes[2, column].axvline(GRID_CENTRE, color='tab:red', linewidth=0.6)
        axes[2, column].set_title(f'final mask, draw seed {FIGURE_DRAW}\n{right} right / {left} left of column 160',
                                  fontsize=9)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.tight_layout()
    figure.savefig(out / 'figures' / 'recon_route1.png', dpi=90)
    plt.close(figure)
    columns = acquired_columns(panels['L_shared_s42']['valid'] > 0)
    record = {**chosen, 'draw_seed': FIGURE_DRAW, 'acquired_columns': list(columns),
              'panels': {name: {'psnr': p['psnr'], 'ssim': p['ssim']} for name, p in panels.items()}}
    (out / 'results' / 'recon_route1.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))
    return columns


def copy_step_panels(runs, references, out):
    sources = {f'{arm}_s{seed}': REPORT / 'scores' / 'figures' / f'{arm}_s{seed}__val' / 'brain_q50.png'
               for arm in ARMS for seed in SEEDS}
    sources['F_white_s42'] = references.parent / 'scores' / 'figures' / 'F_white_s42' / 'brain_q50.png'
    for name, source in sources.items():
        if source.exists():
            shutil.copyfile(source, out / 'figures' / f'steps_{name}.png')
        else:
            print(f'no step panel for {name} at {source}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, required=True, help='folder of the E2 run directories')
    parser.add_argument('--references', type=Path, required=True, help='folder of the Stage 1 run directories')
    parser.add_argument('--data-root', action='append', default=[], metavar='SOURCE=DIR')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path, default=REPORT)
    args = parser.parse_args()
    (args.out / 'figures').mkdir(parents=True, exist_ok=True)
    (args.out / 'results').mkdir(parents=True, exist_ok=True)
    plot_curves(args.runs, args.out)
    route1_columns = plot_recon(scorer(), args.runs, args.references, args, args.out)
    plot_maps(args.runs, args.out, route1_columns)
    copy_step_panels(args.runs, args.references, args.out)


if __name__ == '__main__':
    main()
