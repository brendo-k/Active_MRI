"""Post-hoc, no training: does the protocol kernel's gain need its coil-and-outline shape, or only its sharpness?

The `average` networks keep their learned densities and VarNets; only the kernel of the greedy draw changes. The kernels were
fixed before any score was read:
  average   the protocol kernel they trained with
  radial    the same kernel averaged over angle: its fall-off, without the direction dependence
  sigma087  a Gaussian of sigma 0.87 px, whose weight one pixel away (0.52) is the mean of the protocol kernels' (0.42-0.60)
  sigma100  a Gaussian of sigma 1.00 px (0.61 one pixel away)
The generic kernel of greedy_blue (sigma 1.5 px, 0.80 one pixel away) was scored on these networks by the parent (`blue`).
Writes results/kernel_shape_<network>.csv.gz per network; --summarise joins them into results/kernel_shape.csv.

    python reports/sense_mask__greedy_blue_noise_joint_r8/analysis/kernel_shape.py --device cuda:0 --networks average_s42
    python reports/sense_mask__greedy_blue_noise_joint_r8/analysis/kernel_shape.py --summarise
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import PARENT, RESULTS, SEEDS, kernels, parent

RADIUS = parent.KERNEL_RADIUS
OFFSETS = torch.arange(-RADIUS, RADIUS + 1).float()
DISTANCE = torch.hypot(OFFSETS[:, None], OFFSETS[None])


def gaussian(sigma):
    return torch.exp(-DISTANCE ** 2 / (2 * sigma ** 2))


def radial(windows):
    """Each kernel's mean over rings one pixel wide, interpolated linearly in the distance, zero beyond the crop radius."""
    ring = DISTANCE.round().long().clamp(max=RADIUS + 1)
    counts = torch.bincount(ring.flatten(), minlength=RADIUS + 2)
    profiles = torch.stack([torch.bincount(ring.flatten(), weights=w.flatten().double(), minlength=RADIUS + 2) / counts for w in windows])
    profiles[:, RADIUS + 1] = 0
    low = DISTANCE.floor().long().clamp(max=RADIUS)
    part = (DISTANCE - low).clamp(max=1).double()
    return (profiles[:, low] * (1 - part) + profiles[:, low + 1] * part).float()


@torch.no_grad()
def score(network, device, num_workers):
    halftone = parent.load_networks(network, device)[1]
    average, rows = kernels()['average'], []
    for batch in parent.val_loader(num_workers):
        kspace, target = batch['kspace'].to(device), batch['target'].to(device)
        target = target if target.dim() == 4 else target.unsqueeze(1)
        region = parent.metric_mask_from_real_kspace(kspace, list(batch['anatomy'])).float()
        own = average.batch(batch['fname'], batch['slice_id'])
        windows = {'average': own, 'radial': radial(own), 'sigma087': gaussian(0.87).expand(len(own), -1, -1),
                   'sigma100': gaussian(1.0).expand(len(own), -1, -1)}
        peak = target.amax((1, 2, 3))
        for name, window in windows.items():
            pred = halftone(target, kspace, spacing_kernels=window)
            error = ((pred['output'] - target).pow(2) * region).sum((1, 2, 3))
            psnr = 10 * torch.log10(peak ** 2 / (error / region.sum((1, 2, 3))))
            rows += [{'key': f'{Path(fname).name}:{int(batch["slice_id"][i])}', 'protocol': batch['condition'][i], 'kernel': name,
                      'psnr': float(psnr[i])} for i, fname in enumerate(batch['fname'])]
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / f'kernel_shape_{network}.csv.gz', index=False, float_format='%.6f')
    print(network, frame.groupby('kernel').psnr.mean().round(3).to_dict(), flush=True)


def summarise():
    rows = []
    for seed in SEEDS:
        network = f'average_s{seed}'
        table = pd.read_csv(RESULTS / f'kernel_shape_{network}.csv.gz').pivot(index='key', columns='kernel', values='psnr')
        published = pd.read_csv(PARENT / 'results' / f'{network}_scores.csv.gz').pivot(index='key', columns='spacing', values='psnr').loc[table.index]
        assert np.abs(table['average'] - published['trained']).max() < 1e-3, 'the parent scores are not reproduced'
        table['sigma150'] = published['blue']
        rows += [{'network': network, 'kernel': name, 'psnr': table[name].mean(), 'minus_average_db': (table[name] - table['average']).mean()}
                 for name in ('average', 'radial', 'sigma087', 'sigma100', 'sigma150')]
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / 'kernel_shape.csv', index=False, float_format='%.5f')
    print(frame.pivot(index='kernel', columns='network', values='minus_average_db').assign(mean=lambda t: t.mean(axis=1)).round(3))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--networks', nargs='+', default=[f'average_s{seed}' for seed in SEEDS])
    parser.add_argument('--summarise', action='store_true')
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    if not args.summarise:
        for network in args.networks:
            score(network, args.device, args.num_workers)
    if args.summarise or len(args.networks) == len(SEEDS):
        summarise()


if __name__ == '__main__':
    main()
