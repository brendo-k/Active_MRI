"""Where the greedy_sharp evaluation masks put their samples, and whether they follow the learned density, over all val slices
(no reconstruction). Statistics and ranges are those of the two earlier reports, whose rows are copied for the reused arms.

  results/mask_stats.csv      share of samples touching another sample, near the k-space centre, and where p < 0.05 (`trained` =
                              own draw, `average` = the same density drawn with the protocol kernel)
  results/density_follow.csv  share of the locations in each range of p that are sampled, the mean p there, the share of
                              locations with p >= 0.9, and the correlation between p and the mask

    python reports/sense_mask__sharp_greedy_draw_r8/analysis/masks.py --device cuda:0
"""
import argparse
import sys
from collections import defaultdict

import pandas as pd
import torch

from common import RESULTS, SEEDS, WIDE, kernels, load_spacing_script, scorer

sys.modules['score'] = scorer  # the reused mask_stats imports its scorer by that name
statistics = load_spacing_script('mask_stats').statistics
RANGES = {'below_05': (0, 0.05), '05_50': (0.05, 0.5), '50_90': (0.5, 0.9), 'above_90': (0.9, 1.01)}


def add_follow(total, proposal):
    free = (proposal['old_mask'] == 0) & (proposal['valid_mask'] > 0).expand_as(proposal['old_mask'])
    p, mask = proposal['rescaled'].double(), proposal['mask'].double()
    total['locations'] += float(free.sum())
    for name, (low, high) in RANGES.items():
        where = free & (p >= low) & (p < high)
        total[f'n_{name}'] += float(where.sum())
        total[f'taken_{name}'] += float(mask[where].sum())
        total[f'p_{name}'] += float(p[where].sum())
    for i in range(len(p)):
        total['correlation'] += float(torch.corrcoef(torch.stack([p[i][free[i]], mask[i][free[i]]]))[0, 1])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    args = parser.parse_args()
    files = kernels()
    models = {seed: scorer.load_networks(f'greedy_sharp_s{seed}', args.device)[0] for seed in SEEDS}
    stats, follow, count = defaultdict(lambda: defaultdict(float)), defaultdict(lambda: defaultdict(float)), 0
    for batch in scorer.val_loader(args.num_workers):
        kspace = batch['kspace'].to(args.device)
        height, width = kspace.shape[2:4]
        rows, columns = torch.meshgrid(torch.arange(height) - height // 2, torch.arange(width) - width // 2, indexing='ij')
        radius = torch.hypot(rows.float(), columns.float()).to(args.device)
        count += len(kspace)
        for seed, model in models.items():
            for draw, name in (('trained', 'sharp'), ('average', 'average')):
                proposal = model.propose_mask(kspace, spacing_kernels=files[name].batch(batch['fname'], batch['slice_id']))
                for key, value in statistics(proposal, radius).items():
                    stats[seed, draw][key] += float(value.sum())
                if draw == 'trained':
                    add_follow(follow[seed], proposal)
    new = pd.DataFrame([{'arm': 'greedy_sharp', 'seed': seed, 'draw': draw, **{key: value / count for key, value in sums.items()}}
                        for (seed, draw), sums in stats.items()])
    table = pd.concat([new, pd.read_csv(WIDE / 'results' / 'mask_stats.csv')])
    table.sort_values(['arm', 'draw', 'seed']).to_csv(RESULTS / 'mask_stats.csv', index=False, float_format='%.5f')
    new = pd.DataFrame([{'arm': 'greedy_sharp', 'seed': seed, 'correlation': total['correlation'] / count,
                         'share_p_90': total['n_above_90'] / total['locations'],
                         **{f'sampled_if_p_{name}': total[f'taken_{name}'] / max(total[f'n_{name}'], 1) for name in RANGES},
                         **{f'mean_p_{name}': total[f'p_{name}'] / max(total[f'n_{name}'], 1) for name in RANGES}}
                        for seed, total in follow.items()])
    followed = pd.concat([new, pd.read_csv(WIDE / 'results' / 'density_follow.csv')])
    followed.to_csv(RESULTS / 'density_follow.csv', index=False, float_format='%.5f')
    print(count, 'slices')
    print(table.groupby(['arm', 'draw']).mean(numeric_only=True).drop(columns='seed').round(3).T.to_string())
    print(followed.groupby('arm').mean(numeric_only=True).drop(columns='seed').round(3).T.to_string())


if __name__ == '__main__':
    main()
