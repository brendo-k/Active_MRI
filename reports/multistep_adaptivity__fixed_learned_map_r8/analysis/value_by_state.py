"""Does the training signal know what a sampled point is worth? Training volumes only, networks frozen.

The straight-through gradient credits a location with -dL/dm, the derivative of the loss by its mask entry. This compares
it with what really happens when points change state, at a starting network's zero-shift masks:
  sampled     remove 3% of the samples of every slice (at random, outside the 10 x 10 centre)
  unsampled   add as many free points, matched to the removed ones by distance from the k-space centre (10 px rings)
For both sets: the loss change per point that the derivative predicts (dL/dm times the change of m) and the measured one, and
the measured change of the whole set in percent of the starting loss, over the slices of 16 training volumes, with 95%
intervals from resampling volumes.

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python reports/multistep_adaptivity__fixed_learned_map_r8/analysis/value_by_state.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
REPORT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPORT.parents[1]), str(REPORT / 'analysis')]

from gradient_check import loader, split_by_volume  # noqa: E402
from start_check import DEVICE, arm_config, started_model  # noqa: E402
from activemri.training.builders import build_dataloaders, build_train_config  # noqa: E402

SHARE, RING, SLICES, DRAWS = 0.03, 10, 160, 4000


def matched_sets(mask, free, rings, generator):
    """(removed, added) bool [B, 1, H, W]: SHARE of each slice's samples, and as many free points from the same rings."""
    removed, added = torch.zeros_like(mask, dtype=torch.bool), torch.zeros_like(mask, dtype=torch.bool)
    for b in range(len(mask)):
        for ring in range(int(rings.max()) + 1):
            taken = torch.nonzero(((mask[b, 0] > 0) & (free[b, 0] > 0) & (rings == ring)).flatten())[:, 0]
            open_ = torch.nonzero(((mask[b, 0] == 0) & (free[b, 0] > 0) & (rings == ring)).flatten())[:, 0]
            wanted = len(taken) * SHARE
            count = min(int(wanted) + int(torch.rand((), generator=generator) < wanted % 1), len(open_))
            removed[b].view(-1)[taken[torch.randperm(len(taken), generator=generator)[:count].to(taken.device)]] = True
            added[b].view(-1)[open_[torch.randperm(len(open_), generator=generator)[:count].to(open_.device)]] = True
    return removed, added


def losses(model, kspace, mask, maps, target):
    return (model.reconstruct_from_mask(kspace, mask, maps) - target).abs().flatten(1).mean(1)


def main():
    result = {}
    for name, arm in (('LOUPE', 'L_fixed_s42'), ('SeqMRI', 'F_fixed_r1')):
        cfg = arm_config(arm)
        cfg.datasets.num_workers = 4
        train_loader, _ = build_dataloaders(cfg)
        dataset, collate = train_loader.dataset, train_loader.collate_fn
        _, held = split_by_volume(dataset, SLICES)
        model = started_model(build_train_config(cfg)).eval()
        rings = (torch.hypot(torch.arange(320.)[:, None] - 160, torch.arange(320.)[None] - 160) / RING).long().to(DEVICE)
        generator = torch.Generator().manual_seed(0)
        rows, volumes = {key: [] for key in ('remove_predicted', 'remove_measured', 'add_predicted', 'add_measured', 'points', 'start')}, []
        for batch in loader(dataset, held, collate, 8, False):
            kspace, target = batch['kspace'].to(DEVICE), batch['target'].to(DEVICE)
            target = target if target.dim() == 4 else target.unsqueeze(1)
            with torch.no_grad():
                maps, _ = model.sense_maps_for(kspace)
                mask = model.sample_trajectory(kspace, sense_maps=maps)[0][-1]
                centre, valid = model._initial_masks(kspace)
            leaf = mask.clone().requires_grad_(True)
            start = losses(model, kspace, leaf, maps, target)
            gradient, = torch.autograd.grad(start.sum(), leaf)
            removed, added = matched_sets(mask, (1 - centre) * valid, rings, generator)
            with torch.no_grad():
                rows['remove_measured'] += (losses(model, kspace, mask * ~removed, maps, target) - start).tolist()
                rows['add_measured'] += (losses(model, kspace, torch.clamp(mask + added, max=1), maps, target) - start).tolist()
            rows['remove_predicted'] += (-(gradient * removed).flatten(1).sum(1)).tolist()
            rows['add_predicted'] += (gradient * added).flatten(1).sum(1).tolist()
            rows['points'] += removed.flatten(1).sum(1).tolist()
            rows['start'] += start.tolist()
            volumes += list(batch['fname'])
        rows = {key: np.array(value) for key, value in rows.items()}
        names, position = np.unique(volumes, return_inverse=True)
        picks = np.random.default_rng(0).integers(len(names), size=(DRAWS, len(names)))
        def ratio(numerator, denominator):
            """[value, low, high]: the ratio of two sums over the slices, its interval from resampling volumes."""
            above, below = (np.bincount(position, rows[key]) for key in (numerator, denominator))
            return [float(above.sum() / below.sum()), *np.percentile(above[picks].sum(1) / below[picks].sum(1), [2.5, 97.5]).tolist()]

        entry = {'slices': len(volumes), 'volumes': len(names), 'points_per_slice': float(rows['points'].mean())}
        for change in ('remove', 'add'):
            entry[change] = {'predicted_per_point_1e-7': [1e7 * v for v in ratio(f'{change}_predicted', 'points')],
                             'measured_per_point_1e-7': [1e7 * v for v in ratio(f'{change}_measured', 'points')],
                             'measured_percent_of_start_loss': [100 * v for v in ratio(f'{change}_measured', 'start')]}
        result[name] = entry
        print(name, json.dumps(entry), flush=True)
        del model
        torch.cuda.empty_cache()
    (REPORT / 'value_by_state.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
