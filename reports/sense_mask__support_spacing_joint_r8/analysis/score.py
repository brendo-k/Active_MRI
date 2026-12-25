"""Score every network of sense_mask__support_spacing_joint_r8 with every spacing, on all local v1 val volumes.

Networks: own / average / other (this experiment) and null_region (the reused blue-noise baseline), seeds 42-44. Each keeps
its own LOUPE density; only the draw changes:
  own, average, other  the greedy halftone with that arm's kernels (evaluation jitter, exact budget)
  blue                 the greedy halftone with the generic blue-noise kernel (Gaussian, sigma 1.5 px)
  trained              the network's own evaluation mask: for null_region its threshold-map blue noise; for the new networks
                       the same mask as their own arm's kernels (checked)
Per slice, inside the trainer's apodized metric mask: PSNR with the slice's target max as peak (dB), SSIM and NMSE.

    python reports/sense_mask__support_spacing_joint_r8/analysis/score.py --device cuda:0 --networks own_s42 null_region_s42
"""
import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse
import copy
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from activemri.training.builders import build_dataloaders  # noqa: E402
from activemri.training.trainer import build_model  # noqa: E402
from activemri.utils.blue_noise import CLUSTER_SIGMA  # noqa: E402
from activemri.utils.kernel_halftone import KERNEL_RADIUS, SpacingKernels  # noqa: E402
from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402
from activemri.utils.metrics import masked_ssim  # noqa: E402

EXP_DIR = Path('/export/scratch/bkadota/sense_mask__support_spacing_joint_r8')
BASELINE_RUNS = Path('/export/scratch/bkadota/sense_mask__loss_region_r8/runs')
OUT = Path(__file__).resolve().parents[1] / 'results'
SPACINGS = ('own', 'average', 'other')
NETWORKS = tuple(f'{arm}_s{seed}' for seed in (42, 43, 44) for arm in (*SPACINGS, 'null_region'))


def run_dir(network):
    return (BASELINE_RUNS if network.startswith('null_region') else EXP_DIR / 'runs') / network


def load_networks(network, device):
    """(the network as trained, the same weights with the kernel halftone draw)."""
    checkpoint = torch.load(run_dir(network) / 'last_model.pt', map_location='cpu', weights_only=False)
    options = checkpoint['options']
    if checkpoint['epoch'] + 1 != options.num_epochs:
        raise SystemExit(f'{network} stopped at epoch {checkpoint["epoch"] + 1} of {options.num_epochs}')
    halftone = copy.copy(options)
    halftone.selection = 'kernel_halftone'
    models = []
    for choice in (options, halftone):
        model = build_model(choice)
        model.load_state_dict(checkpoint['model'])
        model.store_visuals = False
        models.append(model.to(device).eval())
    return models


def val_loader(num_workers):
    cfg = OmegaConf.load(run_dir('null_region_s42') / '.hydra' / 'config.yaml')
    cfg.datasets.val_limit_volumes = 1.0
    cfg.datasets.num_workers = num_workers
    return build_dataloaders(cfg)[1]


def blue_kernel(batch):
    offsets = torch.arange(-KERNEL_RADIUS, KERNEL_RADIUS + 1).float()
    kernel = torch.exp(-(offsets[:, None] ** 2 + offsets[None] ** 2) / (2 * CLUSTER_SIGMA ** 2))
    return kernel.expand(batch, -1, -1)


@torch.no_grad()
def score(network, kernels, device, num_workers, max_batches=None):
    trained, halftone = load_networks(network, device)
    arm = network.rsplit('_s', 1)[0]
    rows = []
    for index, batch in enumerate(val_loader(num_workers)):
        if max_batches is not None and index >= max_batches:
            break
        kspace, target = batch['kspace'].to(device), batch['target'].to(device)
        target = target if target.dim() == 4 else target.unsqueeze(1)
        region = metric_mask_from_real_kspace(kspace, list(batch['anatomy'])).float()
        old_mask, valid = trained._initial_masks(kspace)
        whole_budget = (trained.mask_budget(old_mask, valid).round() + old_mask.sum((1, 2, 3))).long()
        windows = {name: kernels[name].batch(batch['fname'], batch['slice_id']) for name in SPACINGS}
        draws = {name: halftone(target, kspace, spacing_kernels=windows[name]) for name in SPACINGS}
        draws['blue'] = halftone(target, kspace, spacing_kernels=blue_kernel(len(target)))
        if arm in SPACINGS:
            draws['trained'] = trained(target, kspace, spacing_kernels=windows[arm])
            if not torch.equal(draws['trained']['mask'], draws[arm]['mask']):
                raise RuntimeError(f"{network}: its own evaluation mask differs from the {arm} draw")
        else:
            draws['trained'] = trained(target, kspace)
        peak = target.amax((1, 2, 3))
        for name, pred in draws.items():
            samples = pred['mask'].sum((1, 2, 3)).long()
            if (samples != whole_budget).any():
                raise RuntimeError(f'{network}, {name}: {samples.tolist()} samples, budget {whole_budget.tolist()}')
            error = ((pred['output'] - target).pow(2) * region).sum((1, 2, 3))
            psnr = 10 * torch.log10(peak ** 2 / (error / region.sum((1, 2, 3))))
            nmse = error / (target.pow(2) * region).sum((1, 2, 3))
            ssim = masked_ssim(pred['output'], target, region)
            for i, fname in enumerate(batch['fname']):
                rows.append({'key': f'{Path(fname).name}:{int(batch["slice_id"][i])}', 'protocol': batch['condition'][i],
                             'spacing': name, 'psnr': float(psnr[i]), 'ssim': float(ssim[i]), 'nmse': float(nmse[i]),
                             'samples': int(samples[i])})
    frame = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    suffix = '' if max_batches is None else '_smoke'
    frame.to_csv(OUT / f'{network}_scores{suffix}.csv.gz', index=False, float_format='%.6f')
    print(network, json.dumps({name: round(float(value), 3) for name, value in frame.groupby('spacing').psnr.mean().items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--networks', nargs='+', default=list(NETWORKS), choices=NETWORKS)
    parser.add_argument('--max-batches', type=int, help='score only this many val batches (a smoke test)')
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    kernels = {name: SpacingKernels(EXP_DIR / 'kernels' / f'{name}.npz') for name in SPACINGS}
    for network in args.networks:
        score(network, kernels, args.device, args.num_workers, args.max_batches)


if __name__ == '__main__':
    main()
