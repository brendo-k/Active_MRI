"""Which gradient improves a mask drawn with one fixed threshold map? Training data only, networks frozen.

From a starting network, only the per-location map is trained (Adam, lr 1e-3, batch 16) on 64 of the 80 training volumes;
every --every steps the L1 loss and PSNR of the zero-shift mask are measured on slices of the other 16, with 95% intervals
from resampling those volumes. The validation volumes are not touched.

LOUPE (L_blue_s42), its own map:
  shifted   random shifts, `average` gradient: the baselines' training
  fixed     one fixed map, `average` gradient
  exact     one fixed map, `exact_count` gradient
  missing10, missing25   a learned map on the fixed one (LOUPE's own frozen), judged only while a location is missing: 10%
            or 25% of the locations are left out of the final mask at random per slice (`MissingPointCredit`)
SeqMRI (F_blue_s42), the learned map subtracted at each step:
  raw       the value of a sample alone, as run state 1 (0f00637) had it; no SeqMRI run used it
  exact     the value minus that of the samples it would displace (`threshold_credit`)
  missing10 judged only while missing, as above
Both: local10   as missing10, but a location competes with its neighbours only (Gaussian, 6 px), not with the whole slice

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python reports/multistep_adaptivity__fixed_learned_map_r8/analysis/gradient_check.py \
        --sampler LOUPE --cases shifted fixed exact
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
REPORT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPORT.parents[1]), str(REPORT / 'analysis')]

from start_check import DEVICE, arm_config, started_model  # noqa: E402
from activemri.models import sequential_sampling  # noqa: E402
from activemri.training.builders import build_dataloaders, build_train_config  # noqa: E402
from activemri.utils.mask_binarization import STE_SLOPE  # noqa: E402
from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402
from activemri.utils.multistep import cluster_bootstrap, masked_slice_metrics  # noqa: E402

HELD_OUT_VOLUMES, SPLIT_SEED, LR = 16, 0, 1e-3
CASES = {'LOUPE': {'shifted': ('shifted', 'average'), 'fixed': ('fixed', 'average'), 'exact': ('fixed', 'exact_count'),
                   'missing10': ('learned', 0.1), 'missing25': ('learned', 0.25), 'local10': ('learned', 0.1)},
         'SeqMRI': {'raw': ('learned', 0.0), 'exact': ('learned', 0.0), 'missing10': ('learned', 0.1), 'local10': ('learned', 0.1)}}
NEIGHBOURHOOD_PX = 6.0
RINGS_PX = ((0, 20), (20, 40), (40, 80), (80, 120), (120, 227))


def raw_credit(probabilities, threshold, available, grad_floor=0.0):  # noqa: ARG001
    surrogate = torch.sigmoid(STE_SLOPE * (probabilities.detach() - threshold)) * available
    return surrogate - surrogate.detach()


def split_by_volume(dataset, evaluated):
    """(indices of the optimised volumes' slices, `evaluated` evenly spaced slices of the held-out volumes)."""
    names = np.array([fname for part in dataset.datasets for fname, _ in part.examples])
    held_out = np.random.default_rng(SPLIT_SEED).permutation(np.unique(names))[:HELD_OUT_VOLUMES]
    inside = np.isin(names, held_out)
    held = np.flatnonzero(inside)
    return np.flatnonzero(~inside), held[np.linspace(0, len(held) - 1, min(evaluated, len(held))).astype(int)]


def loader(dataset, indices, collate, batch_size, shuffle):
    return torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices.tolist()), batch_size=batch_size, shuffle=shuffle,
                                       drop_last=shuffle, num_workers=6, collate_fn=collate,
                                       generator=torch.Generator().manual_seed(1))


def forward(model, batch):
    kspace, target = batch['kspace'].to(DEVICE), batch['target'].to(DEVICE)
    target = target if target.dim() == 4 else target.unsqueeze(1)
    return model(target, kspace), target, kspace


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    losses, psnr, masks, volumes = [], [], [], []
    for batch in batches:
        out, target, kspace = forward(model, batch)
        losses += (out['output'] - target).abs().flatten(1).mean(1).tolist()
        psnr += masked_slice_metrics(out['output'], target, metric_mask_from_real_kspace(kspace, batch['anatomy']).bool().float())['psnr'].tolist()
        masks.append(out['mask'].bool().cpu())
        volumes += list(batch['fname'])
    model.train()
    return np.array(losses), np.array(psnr), torch.cat(masks), np.array(volumes)


def layout(mask, start):
    """How a change of masks [N, 1, H, W] moved the samples: the relative change of each ring's count and of the number of
    pairs of adjacent samples, in percent."""
    radius = torch.hypot(torch.arange(320.)[:, None] - 160, torch.arange(320.)[None] - 160)
    now, then = mask.float().sum((0, 1)), start.float().sum((0, 1))
    pairs = [float((m[:, :, 1:] & m[:, :, :-1]).sum() + (m[..., 1:] & m[..., :-1]).sum()) for m in (mask, start)]
    return {'ring_change_percent': {f'{a}-{b} px': float(100 * (now[(radius >= a) & (radius < b)].sum() / then[(radius >= a) & (radius < b)].sum() - 1))
                                    for a, b in RINGS_PX}, 'adjacent_pairs_change_percent': 100 * (pairs[0] / pairs[1] - 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sampler', choices=CASES, required=True)
    parser.add_argument('--cases', nargs='+', required=True)
    parser.add_argument('--steps', type=int, default=150)
    parser.add_argument('--every', type=int, default=50)
    parser.add_argument('--evaluated', type=int, default=192)
    args = parser.parse_args()
    out = REPORT / 'gradient_check.json'
    credit = sequential_sampling.threshold_credit
    for case in args.cases:
        cfg = arm_config('F_learned_r1' if args.sampler == 'SeqMRI' else 'L_fixed_s42')
        cfg.sampler.blue_noise_map, setting = CASES[args.sampler][case]
        cfg.sampler.blue_noise_gradient = setting if isinstance(setting, str) else 'average'
        cfg.datasets.num_workers = 4
        train_loader, _ = build_dataloaders(cfg)
        dataset, collate = train_loader.dataset, train_loader.collate_fn
        optimised, held = split_by_volume(dataset, args.evaluated)
        model = started_model(build_train_config(cfg)).train()
        model.sampler.blue_noise_leave_out = 0.0 if isinstance(setting, str) else setting
        model.sampler.blue_noise_neighbourhood = NEIGHBOURHOOD_PX if case.startswith('local') else 0.0
        sequential_sampling.threshold_credit = raw_credit if case == 'raw' else credit
        learned = model.sampler.mask_net.mask if model.sampler.threshold_offset is None else model.sampler.threshold_offset
        learned.requires_grad_(True)
        optimizer = torch.optim.Adam([learned], LR)
        batches = list(loader(dataset, held, collate, 16, False))
        torch.manual_seed(0)
        start_loss, start_psnr, start_mask, volumes = evaluate(model, batches)
        curve, clock, step = [], time.time(), 0
        while step < args.steps:
            for batch in loader(dataset, optimised, collate, 16, True):
                optimizer.zero_grad()
                result, target, _ = forward(model, batch)
                (result['output'] - target).abs().mean().backward()
                optimizer.step()
                step += 1
                if step % args.every == 0:
                    loss, psnr, mask, _ = evaluate(model, batches)
                    moved = float((mask & ~start_mask).sum() / start_mask.sum())
                    change = cluster_bootstrap(psnr - start_psnr, volumes, np.zeros(len(volumes)), draws=4000)
                    curve.append({'step': step, 'loss_change_percent': float(100 * (loss.mean() / start_loss.mean() - 1)),
                                  'psnr_change_db': change['mean'], 'ci95': change['ci95'], 'samples_moved': moved,
                                  **layout(mask, start_mask)})
                    print(f'{args.sampler} {case}: {json.dumps(curve[-1])} {time.time() - clock:.0f} s', flush=True)
                if step == args.steps:
                    break
        stored = json.loads(out.read_text()) if out.exists() else {}
        stored.setdefault(args.sampler, {})[case] = {'start_loss': float(start_loss.mean()), 'start_psnr_db': float(start_psnr.mean()),
                                                     'optimised_slices': len(optimised), 'evaluated_slices': len(held), 'curve': curve}
        out.write_text(json.dumps(stored, indent=2) + '\n')
        del model, optimizer, learned
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
