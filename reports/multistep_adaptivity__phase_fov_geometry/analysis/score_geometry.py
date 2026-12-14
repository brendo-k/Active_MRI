"""E1 scorer: `eval_multistep_adaptivity.py score` from the spaced_deterministic_draw snapshot, with three hooks.

- `--map phys | extent`: a LOUPE run's probability map is resampled per slice before the sampler normalizes and draws
  it: map coordinate = grid centre + (scan coordinate - grid centre) x the volume's scale on each axis (from
  `geometry.csv`, `geometry_table.py`). `--map mirror`: p'(k) = (p(k) + p(-k)) / 2 about the grid centre. `none`: as
  trained.
- Side readout: for every final mask the samples outside the 10 x 10 centre and inside the acquired region, counted
  right and left of the centre phase-encode column; written to `<name>__side.npz`.
- Data: the run's dataset config with `datasets.roots.hpc` set to the local raw copies and the train tier set to S, so
  the loader builds without CoreHPC-only train files (val is unchanged; the slice hash says so).

Run with the snapshot's `activemri` (it is put first on sys.path), from any directory:

    python score_geometry.py --snapshot SeqMRI-worktrees/phase_fov_geometry__run-3ed462c --geometry geometry.csv \
        --map phys --run RUNS/L_white_s42 --name L_white_s42__phys --out SCORES --draw-seeds 1 2 3 4
"""
import argparse
import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

GRID_CENTRE = 160
CALIBRATION_HALF = 5
MAPS = ('none', 'phys', 'extent', 'mirror')
LOCAL_DATA_ROOT = '/export/scratch/bkadota/fastmri_raw/{anatomy}'
EXTENT_TOLERANCE_LINES = 1.0


def load_scorer(snapshot):
    sys.path.insert(0, str(snapshot))
    sys.path.insert(1, str(snapshot / 'scripts' / 'eval'))
    spec = importlib.util.spec_from_file_location('eval_multistep_adaptivity',
                                                  snapshot / 'scripts' / 'eval' / 'eval_multistep_adaptivity.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_geometry(path):
    with open(path) as f:
        return {row['file']: {key: float(row[key]) for key in ('phys_scale_pe', 'phys_scale_ro', 'extent_scale_pe',
                                                               'extent_scale_ro', 'half_pe', 'half_ro')}
                for row in csv.DictReader(f)}


def warp_grid(scales, height, width, device):
    """[B, H, W, 2] grid_sample coordinates (align_corners=True) of each slice's (readout scale, PE scale) warp."""
    rows = torch.arange(height, device=device, dtype=torch.float32)
    cols = torch.arange(width, device=device, dtype=torch.float32)
    grids = []
    for scale_ro, scale_pe in scales:
        source_rows = GRID_CENTRE + (rows - GRID_CENTRE) * scale_ro
        source_cols = GRID_CENTRE + (cols - GRID_CENTRE) * scale_pe
        y = 2 * source_rows / (height - 1) - 1
        x = 2 * source_cols / (width - 1) - 1
        grids.append(torch.stack(torch.meshgrid(x, y, indexing='xy'), dim=-1))
    return torch.stack(grids)


def point_mirror(prob):
    """(p(k) + p(-k)) / 2 of an NHWC map, -k taken about index GRID_CENTRE on both axes."""
    reflected = torch.roll(prob.flip(1).flip(2), shifts=(2 * GRID_CENTRE - prob.shape[1] + 1,
                                                         2 * GRID_CENTRE - prob.shape[2] + 1), dims=(1, 2))
    return (prob + reflected) / 2


class Hooks:
    """Per-slice state shared by the wrapped `labelled`, `sample_trajectory` and LOUPE `mask_net.forward`."""

    def __init__(self, map_kind, geometry):
        self.map_kind, self.geometry = map_kind, geometry
        self.batches = {}
        self.current = None
        self.side = {'volume': [], 'slice_id': [], 'call': [], 'right': [], 'left': []}
        self.calls = 0
        self.extent_mismatches = 0

    def wrap_labelled(self, labelled):
        def wrapped(batch, options, device):
            part = labelled(batch, options, device)
            self.batches[id(part['kspace'])] = (list(batch['fname']), batch['slice_id'].tolist())
            return part
        return wrapped

    def wrap_model(self, model):
        sample_trajectory = model.sample_trajectory

        def trajectory(kspace, *args, **kwargs):
            fnames, slice_ids = self.batches[id(kspace)]
            self.current = fnames
            self.check_extents(model, kspace, fnames)
            masks, details = sample_trajectory(kspace, *args, **kwargs)
            self.record_side(model, kspace, masks[-1], fnames, slice_ids)
            self.current = None
            return masks, details

        model.sample_trajectory = trajectory
        if self.map_kind != 'none':
            if not model.sampler.is_loupe:
                raise ValueError(f'--map {self.map_kind} warps a LOUPE map; this run is {model.sampler_type}')
            mask_net = model.sampler.mask_net
            forward = mask_net.forward

            def warped(input, anatomy_labels=None):
                prob = forward(input, anatomy_labels)
                if self.map_kind == 'mirror':
                    return point_mirror(prob).expand(input.shape[0], -1, -1, -1)
                rows = [self.geometry[f] for f in self.current]
                key = 'phys' if self.map_kind == 'phys' else 'extent'
                scales = [(g[f'{key}_scale_ro'], g[f'{key}_scale_pe']) for g in rows]
                image = prob.permute(0, 3, 1, 2).expand(len(scales), -1, -1, -1)
                grid = warp_grid(scales, image.shape[2], image.shape[3], image.device).to(image.dtype)
                resampled = torch.nn.functional.grid_sample(image, grid, mode='bilinear', padding_mode='zeros',
                                                            align_corners=True)
                identity = torch.tensor([s == (1.0, 1.0) for s in scales], device=image.device).view(-1, 1, 1, 1)
                return torch.where(identity, image, resampled).permute(0, 2, 3, 1)

            mask_net.forward = warped
        return model

    def check_extents(self, model, kspace, fnames):
        _, valid = model._initial_masks(kspace)
        acquired = valid[:, 0] > 0
        for i, fname in enumerate(fnames):
            columns = torch.nonzero(acquired[i].any(dim=0)).flatten()
            rows = torch.nonzero(acquired[i].any(dim=1)).flatten()
            half_pe = (columns.max() - columns.min() + 1).item() / 2
            half_ro = (rows.max() - rows.min() + 1).item() / 2
            g = self.geometry[fname]
            if abs(half_pe - g['half_pe']) > EXTENT_TOLERANCE_LINES or abs(half_ro - g['half_ro']) > EXTENT_TOLERANCE_LINES:
                self.extent_mismatches += 1
                print(f'  extent mismatch {fname}: grid {half_pe}/{half_ro} vs table {g["half_pe"]}/{g["half_ro"]}',
                      flush=True)

    def record_side(self, model, kspace, final_mask, fnames, slice_ids):
        _, valid = model._initial_masks(kspace)
        mask = (final_mask * valid)[:, 0].clone()
        mask[:, GRID_CENTRE - CALIBRATION_HALF:GRID_CENTRE + CALIBRATION_HALF,
             GRID_CENTRE - CALIBRATION_HALF:GRID_CENTRE + CALIBRATION_HALF] = 0
        right = mask[:, :, GRID_CENTRE + 1:].flatten(1).sum(1).cpu().numpy()
        left = mask[:, :, :GRID_CENTRE].flatten(1).sum(1).cpu().numpy()
        self.side['volume'] += fnames
        self.side['slice_id'] += slice_ids
        self.side['call'] += [self.calls] * len(fnames)
        self.side['right'] += right.tolist()
        self.side['left'] += left.tolist()
        self.calls += 1


def git_head(path):
    return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=path, capture_output=True, text=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--map', choices=MAPS, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--draw-seeds', type=int, nargs='+', required=True)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--chunk', type=int, default=8)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    scorer = load_scorer(args.snapshot.resolve())
    hooks = Hooks(args.map, read_geometry(args.geometry))
    scorer.labelled = hooks.wrap_labelled(scorer.labelled)
    load_run = scorer.load_run
    scorer.load_run = lambda *a, **k: (lambda model_checkpoint: (hooks.wrap_model(model_checkpoint[0]),
                                                                 model_checkpoint[1]))(load_run(*a, **k))
    datasets_config = scorer.datasets_config

    def local_datasets_config(run, score_args):
        cfg = datasets_config(run, score_args)
        cfg.datasets.roots.hpc = LOCAL_DATA_ROOT
        cfg.datasets.train_tier = 'S'
        return cfg

    scorer.datasets_config = local_datasets_config
    argv = ['score', '--run', str(args.run), '--name', args.name, '--out', str(args.out), '--val-half', 'all',
            '--draw-seeds', *map(str, args.draw_seeds), '--no-swap', '--no-sensitivity', '--figures', '0',
            '--no-wandb', '--chunk', str(args.chunk), '--workers', str(args.workers), '--device', args.device]
    if args.limit is not None:
        argv += ['--limit', str(args.limit)]
    sys.argv = [sys.argv[0], *argv]
    scorer.score(scorer.parse_args())

    np.savez_compressed(args.out / f'{args.name}__side.npz', **{k: np.array(v) for k, v in hooks.side.items()})
    (args.out / f'{args.name}__hooks.json').write_text(json.dumps({
        'map': args.map, 'geometry': str(args.geometry), 'snapshot': str(args.snapshot),
        'snapshot_head': git_head(args.snapshot), 'analysis_head': git_head(Path(__file__).resolve().parent),
        'extent_mismatches': hooks.extent_mismatches, 'trajectory_calls': hooks.calls}, indent=2) + '\n')
    if hooks.extent_mismatches:
        raise SystemExit(f'{hooks.extent_mismatches} slice batches disagree with geometry.csv extents')


if __name__ == '__main__':
    main()
