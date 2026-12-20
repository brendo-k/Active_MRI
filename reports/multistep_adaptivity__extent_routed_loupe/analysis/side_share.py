"""Criterion 3: the right share of each run's final masks, by extent route.

A final mask's right share is the fraction of its samples outside the 10 x 10 centre and inside the acquired region that
lie right of the centre phase-encode column (column > 160; column 160 counts on neither side), exactly as E1 measured it
(reports/multistep_adaptivity__phase_fov_geometry/analysis/score_geometry.py, `record_side`). Masks are the scorer's own
trajectories (`sample_trajectory`) with its coin-flip draws (`step_thresholds`) for the given draw seeds; a slice's
share is the mean over draws, and a stratum's is the slice-weighted mean with a 95% volume bootstrap CI.

    python reports/multistep_adaptivity__extent_routed_loupe/analysis/side_share.py --split val \
        --run L_route_s42=checkpoints/L_route_s42 --data-root hpc=/export/scratch/bkadota/fastmri_raw/{anatomy} \
        --out reports/multistep_adaptivity__extent_routed_loupe/results/side_share_val
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts' / 'eval'))

from activemri.samplers.loupe import extent_route  # noqa: E402
from activemri.training.builders import build_dataloaders  # noqa: E402
from activemri.utils.multistep import cluster_bootstrap, step_thresholds  # noqa: E402

GRID_CENTRE = 160
CALIBRATION_HALF = 5
ROUTES = [(198, 320)]
BOOTSTRAP_DRAWS = 10_000


def scorer():
    spec = importlib.util.spec_from_file_location('eval_multistep_adaptivity',
                                                  REPO / 'scripts' / 'eval' / 'eval_multistep_adaptivity.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--run', action='append', required=True, metavar='NAME=RUN_DIR')
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--draw-seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6, 7, 8])
    parser.add_argument('--data-root', action='append', default=[], metavar='SOURCE=DIR',
                        help="a manifest source's root for this machine, e.g. hpc=/export/scratch/bkadota/fastmri_raw/{anatomy}")
    parser.add_argument('--train-tier', default='S',
                        help="train tier the loader builds (unused here; S needs only the local files)")
    parser.add_argument('--limit', type=int, default=None, help='N evenly spaced slices only (smoke tests)')
    parser.add_argument('--chunk', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path, required=True, help='output stem: <out>.json, <out>__<name>.npz')
    return parser.parse_args()


def right_left(final_mask, valid):
    mask = (final_mask * valid)[:, 0].clone()
    mask[:, GRID_CENTRE - CALIBRATION_HALF:GRID_CENTRE + CALIBRATION_HALF,
         GRID_CENTRE - CALIBRATION_HALF:GRID_CENTRE + CALIBRATION_HALF] = 0
    return mask[:, :, GRID_CENTRE + 1:].flatten(1).sum(1), mask[:, :, :GRID_CENTRE].flatten(1).sum(1)


def run_shares(module, run, args):
    model, checkpoint = module.load_run(run, 'last_model.pt', args.device)
    options = checkpoint['options']
    loader_args = argparse.Namespace(workers=args.workers, val_half='all', val_split=args.split,
                                     data_root=args.data_root)
    cfg = module.datasets_config(run, loader_args)
    cfg.datasets.train_tier = args.train_tier
    _, val_loader = build_dataloaders(cfg)
    dataset, collate = val_loader.dataset, val_loader.collate_fn
    indices = module.scored_indices(dataset, argparse.Namespace(limit=args.limit))
    steps = model.num_step
    out = {'volume': [], 'slice_id': [], 'route': [], 'share': []}
    start = 0
    with torch.no_grad():
        for batch in module.loader(dataset, indices, collate, args):
            part = module.labelled(batch, options, args.device)
            rows = np.arange(start, start + len(part['kspace']))
            start += len(rows)
            _, valid = model._initial_masks(part['kspace'])
            shares = []
            for seed in args.draw_seeds:
                thresholds = step_thresholds(seed, indices[rows], steps, model.shape, args.device)
                masks, _ = model.sample_trajectory(part['kspace'], part['labels'], thresholds,
                                                   **module.echo_inputs(model, part))
                right, left = right_left(masks[-1], valid)
                shares.append((right / (right + left).clamp(min=1)).cpu().numpy())
            out['volume'] += list(batch['fname'])
            out['slice_id'] += batch['slice_id'].tolist()
            out['route'] += extent_route(valid, ROUTES).tolist()
            out['share'] += np.mean(shares, axis=0).tolist()
    return {key: np.asarray(value) for key, value in out.items()}


def summary(shares):
    volume, route = shares['volume'], shares['route']
    strata = np.array([f'route{r}' if r else 'other' for r in route])
    result = {}
    for name, select in (('pooled', np.ones(len(route), bool)), ('route1', route == 1), ('other', route == 0)):
        stats = cluster_bootstrap(shares['share'][select], volume[select], strata[select], draws=BOOTSTRAP_DRAWS)
        result[name] = {'mean': stats['mean'], 'ci95': stats['ci95'], 'n_volumes': stats['n_volumes'],
                        'n_slices': stats['n_slices']}
    result['route1_per_volume'] = {v: float(shares['share'][volume == v].mean()) for v in np.unique(volume[route == 1])}
    return result


def main():
    args = parse_args()
    module = scorer()
    result = {'split': args.split, 'draw_seeds': args.draw_seeds, 'routes': [list(r) for r in ROUTES],
              'definition': 'right / (right + left) samples of the final mask, outside the 10 x 10 centre, inside the '
                            'acquired region; right = column > 160', 'runs': {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for spec in args.run:
        name, _, run = spec.partition('=')
        shares = run_shares(module, Path(run), args)
        np.savez(args.out.parent / f'{args.out.name}__{name}.npz', **shares)
        result['runs'][name] = summary(shares)
        r = result['runs'][name]
        print(f"{name}: route1 {r['route1']['mean']:.3f} [{r['route1']['ci95'][0]:.3f}, {r['route1']['ci95'][1]:.3f}] "
              f"({r['route1']['n_volumes']} volumes), other {r['other']['mean']:.3f}", flush=True)
    args.out.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
