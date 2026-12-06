"""Per-slice scores of the loupe_training__seed_spread_r8 runs, on their own masks and on swapped masks
(reports/loupe_training__seed_spread_r8/proposal.md).

Every finished run of one operating point (--scale full or p20) under --runs-dir is scored from its last_model.pt on full
local v1 val (limit_volumes=1). Per slice: PSNR, SSIM and NMSE inside the trainer's apodized metric mask, data range =
the slice max, averaged over the 2 seeded draws (1234, 4321); the draws are seeded as in varnet_train_speed_eval.score.
Each J and F network is also scored on the other J masks of its operating point (the swap): the J run's logits are copied
into every slot of the network's sampler, so one mask gets the same draws whichever network is scored on it.

    python scripts/eval/seed_spread_r8_score.py --runs-dir ~/scratch/loupe_training__seed_spread_r8/runs --scale full \
        --out ~/scratch/loupe_training__seed_spread_r8/scores/full.json

Writes <out> (pooled and per-condition means per network@mask) and <out>.per_slice.npz ('<network>@<mask>/<metric>',
plus 'condition' and 'volume'). Scores already in the cache are reused.
"""
import os
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

import _path  # noqa: F401
from activemri.training.builders import build_dataloaders
from activemri.training.trainer import build_model
from activemri.utils.metric_mask import metric_mask_from_real_kspace
from activemri.utils.metrics import masked_ssim

ARM = re.compile(r'^(?P<kind>J|C|F)_(?:s(?P<seed>\d+)(?P<rep>_rep)?|m(?P<mask>\d+)_v(?P<varnet>\d+))(?P<scale>_p20)?$')
MASK_KEY = 'sampler.mask_net.mask'
METRICS = ('psnr', 'ssim', 'nmse')


def finished(run_dir):
    path = run_dir / 'last_model.pt'
    if not path.exists():
        return False
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    return ckpt['epoch'] + 1 == ckpt['options'].num_epochs


def full_val_loader(run_dir, data_root=None, val_limit_volumes=None):
    cfg = OmegaConf.load(run_dir / '.hydra' / 'config.yaml')
    cfg.datasets.limit_volumes = 1
    cfg.datasets.val_limit_volumes = val_limit_volumes
    if data_root:
        cfg.datasets.roots = {name: data_root for name in cfg.datasets.roots}
    return build_dataloaders(cfg)[1]


def own_mask(name):
    """The J run whose mask a J or F network trained on, or None for a CAIPI run."""
    arm = ARM.match(name)
    scale = arm['scale'] or ''
    if arm['kind'] == 'J':
        return f"J_s{arm['seed']}{scale}"
    if arm['kind'] == 'F':
        return f"J_s{arm['mask']}{scale}"
    return None


def load_network(run_dir, device):
    ckpt = torch.load(run_dir / 'last_model.pt', map_location='cpu', weights_only=False)
    model = build_model(ckpt['options']).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    if hasattr(model, 'store_visuals'):
        model.store_visuals = False
    return model, ckpt['options']


def set_mask(model, options, mask_run):
    source = torch.load(mask_run / 'last_model.pt', map_location='cpu', weights_only=False)
    if source['options'].slope != options.slope:
        raise ValueError(f'{mask_run} has slope {source["options"].slope}, the network {options.slope}')
    weights = {k.removeprefix('module.'): v for k, v in source['model'].items()}[MASK_KEY]
    target = model.sampler.mask_net.mask
    with torch.no_grad():
        target.copy_(weights[0:1].to(target).expand_as(target))


@torch.no_grad()
def score_model(model, options, val_loader, device, seeds):
    classes = list(options.label_classes)
    per_draw = {metric: [] for metric in METRICS}
    conditions, volumes = [], []
    for draw, seed in enumerate(seeds):
        torch.manual_seed(seed)
        rows = {metric: [] for metric in METRICS}
        for batch in val_loader:
            kspace, target = batch['kspace'].to(device), batch['target'].to(device)
            labels = torch.tensor([classes.index(c) for c in batch[options.label_key]], device=device) if classes else None
            output = model(target, kspace, anatomy_labels=labels)['output']
            target4 = target if target.dim() == 4 else target.unsqueeze(1)
            output = output if output.dim() == 4 else output.unsqueeze(1)
            mask = metric_mask_from_real_kspace(kspace, list(batch['anatomy'])).float()
            mask = mask if mask.dim() == 4 else mask.unsqueeze(1)
            squared_error = ((target4 - output) ** 2 * mask).sum(dim=(1, 2, 3))
            mse = squared_error / mask.sum(dim=(1, 2, 3)).clamp(min=1.0)
            rows['psnr'].append((10 * torch.log10(target4.amax(dim=(1, 2, 3)) ** 2 / mse)).double().cpu())
            rows['ssim'].append(masked_ssim(output, target4, mask).double().cpu())
            rows['nmse'].append((squared_error / (target4 ** 2 * mask).sum(dim=(1, 2, 3))).double().cpu())
            if draw == 0:
                conditions += list(batch['condition'])
                volumes += [f"{c}/{f}" for c, f in zip(batch['condition'], batch['fname'])]
        for metric in METRICS:
            per_draw[metric].append(torch.cat(rows[metric]))
    return ({metric: torch.stack(values).mean(0).numpy() for metric, values in per_draw.items()},
            np.array(conditions), np.array(volumes))


def summary(values, conditions):
    rows = {'all': np.ones(len(conditions), bool), **{c: conditions == c for c in sorted(set(conditions))}}
    return {c: {metric: float(values[metric][keep].mean()) for metric in METRICS} | {'n_slices': int(keep.sum())}
            for c, keep in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs-dir', type=Path, required=True)
    parser.add_argument('--scale', choices=['full', 'p20'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1234, 4321])
    parser.add_argument('--no-swap', action='store_true', help='own masks only')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--data-root', help='replace every datasets.roots entry (to score CoreHPC runs elsewhere)')
    parser.add_argument('--val-limit-volumes', type=float, help='score a fraction of each val condition (smoke tests only)')
    args = parser.parse_args()

    runs_dir = args.runs_dir.expanduser()
    names = sorted(p.name for p in runs_dir.iterdir()
                   if p.is_dir() and ARM.match(p.name) and bool(ARM.match(p.name)['scale']) == (args.scale == 'p20')
                   and finished(p))
    if not names:
        raise SystemExit(f'no finished {args.scale} runs under {runs_dir}')
    joint = [name for name in names if name.startswith('J_')]
    pairs = []
    for name in names:
        home = own_mask(name)
        pairs.append((name, home))
        if home is not None and not args.no_swap:
            pairs += [(name, mask) for mask in joint if mask != home]

    cache_path = args.out.with_suffix('.per_slice.npz')
    cache = dict(np.load(cache_path, allow_pickle=True)) if cache_path.exists() else {}
    device = torch.device(args.device)
    val_loader = full_val_loader(runs_dir / names[0], args.data_root, args.val_limit_volumes)
    results = {}
    for network, mask_run in pairs:
        key = f"{network}@{mask_run or 'own'}"
        if f'{key}/psnr' not in cache:
            print(f'scoring {key}', flush=True)
            model, options = load_network(runs_dir / network, device)
            if mask_run is not None and mask_run != own_mask(network):
                set_mask(model, options, runs_dir / mask_run)
            values, conditions, volumes = score_model(model, options, val_loader, device, args.seeds)
            if 'volume' in cache and not np.array_equal(cache['volume'], volumes):
                raise RuntimeError(f'{key} saw the val slices in a different order')
            cache.update({f'{key}/{metric}': values[metric] for metric in METRICS})
            cache.update(condition=conditions, volume=volumes)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, **cache)
        values = {metric: cache[f'{key}/{metric}'] for metric in METRICS}
        results[key] = summary(values, cache['condition'])
        print(f"{key:>34s} PSNR {results[key]['all']['psnr']:.3f} dB, SSIM {results[key]['all']['ssim']:.4f}", flush=True)

    args.out.write_text(json.dumps({'scale': args.scale, 'seeds': args.seeds, 'val': 'full local v1 (limit_volumes=1)',
                                    'checkpoint': 'last_model.pt', 'scores': results}, indent=1))


if __name__ == '__main__':
    main()
