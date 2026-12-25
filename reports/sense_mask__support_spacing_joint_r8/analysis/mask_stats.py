"""Where the evaluation masks put their samples, per network, over all val slices (no reconstruction).

Everything excludes the preselected 10 x 10 centre. `asked` = the learned density LOUPE asks for (its probabilities, which
sum to the budget); `taken` = the samples drawn. Radii are distances from k-space centre in px (image 320 x 320).
  asked_r32, taken_r32, ...  share of the budget within 32 / 64 / 96 px
  asked_low_p, taken_low_p   share of the budget at locations with probability under 0.05
  touching                   share of samples with a sample among the four nearest neighbours
Draws: `trained` = the network's own evaluation mask; `blue` = null_region's density with the greedy halftone and the generic
blue-noise kernel. Writes results/mask_stats.csv.

    python reports/sense_mask__support_spacing_joint_r8/analysis/mask_stats.py --device cuda:0
"""
import argparse
from collections import defaultdict

import pandas as pd
import torch

from score import EXP_DIR, NETWORKS, OUT, SPACINGS, SpacingKernels, blue_kernel, load_networks, val_loader

RADII = (32, 64, 96)
LOW_P = 0.05


def touching(mask):
    padded = torch.nn.functional.pad(mask, (1, 1, 1, 1))
    neighbours = padded[..., :-2, 1:-1] + padded[..., 2:, 1:-1] + padded[..., 1:-1, :-2] + padded[..., 1:-1, 2:]
    return neighbours > 0


def statistics(proposal, radius):
    centre = proposal['old_mask'].bool()
    asked, mask = proposal['rescaled'].masked_fill(centre, 0), proposal['mask']
    taken = mask.masked_fill(centre, 0)
    low = proposal['rescaled'] < LOW_P
    share = lambda amount, where: (amount * where).sum((1, 2, 3)) / amount.sum((1, 2, 3))
    out = {'touching': share(taken, touching(mask)), 'asked_low_p': share(asked, low), 'taken_low_p': share(taken, low)}
    for limit in RADII:
        out[f'asked_r{limit}'], out[f'taken_r{limit}'] = share(asked, radius <= limit), share(taken, radius <= limit)
    return out


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    args = parser.parse_args()
    kernels = {name: SpacingKernels(EXP_DIR / 'kernels' / f'{name}.npz') for name in SPACINGS}
    models = {name: load_networks(name, args.device) for name in NETWORKS}
    totals, count = defaultdict(lambda: defaultdict(float)), 0
    for batch in val_loader(args.num_workers):
        kspace = batch['kspace'].to(args.device)
        height, width = kspace.shape[2:4]
        rows, columns = torch.meshgrid(torch.arange(height) - height // 2, torch.arange(width) - width // 2, indexing='ij')
        radius = torch.hypot(rows.float(), columns.float()).to(args.device)
        count += len(kspace)
        for name, (trained, halftone) in models.items():
            arm = name.rsplit('_s', 1)[0]
            window = kernels[arm].batch(batch['fname'], batch['slice_id']) if arm in SPACINGS else None
            draws = {'trained': trained.propose_mask(kspace, spacing_kernels=window)}
            if window is None:
                draws['blue'] = halftone.propose_mask(kspace, spacing_kernels=blue_kernel(len(kspace)))
            for draw, proposal in draws.items():
                for key, value in statistics(proposal, radius).items():
                    totals[name, draw][key] += float(value.sum())
    frame = pd.DataFrame([{'arm': name.rsplit('_s', 1)[0], 'seed': int(name[-2:]), 'draw': draw,
                           **{key: value / count for key, value in sums.items()}} for (name, draw), sums in totals.items()])
    frame.sort_values(['arm', 'draw', 'seed']).to_csv(OUT / 'mask_stats.csv', index=False, float_format='%.5f')
    print(count, 'slices')
    print(frame.groupby(['arm', 'draw']).mean(numeric_only=True).drop(columns='seed').round(3).T.to_string())


if __name__ == '__main__':
    main()
