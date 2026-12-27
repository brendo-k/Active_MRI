"""Post-hoc: do the evaluation masks follow the learned density? Added after mask_stats.py showed 42% of greedy_blue's samples
at locations with probability under 0.05.

Over all val slices, outside the preselected centre and inside the acquired region, for every network with its own draw:
  sampled_if_p_*   share of the locations in that probability range that are sampled; a draw that honours p gives about p
  mean_p_*         mean probability in that range (what the share should be)
  share_p_90       share of the locations with p >= 0.9
  correlation      Pearson correlation between p and the mask, mean over slices
Writes results/density_follow.csv.

    python reports/sense_mask__greedy_blue_noise_joint_r8/analysis/density_follow.py --device cuda:0
"""
import argparse
from collections import defaultdict

import pandas as pd
import torch

from common import ARMS, RESULTS, SEEDS, kernels, own_spacing, parent

RANGES = {'below_05': (0, 0.05), '05_50': (0.05, 0.5), '50_90': (0.5, 0.9), 'above_90': (0.9, 1.01)}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    args = parser.parse_args()
    files = kernels()
    models = {(arm, seed): parent.load_networks(f'{arm}_s{seed}', args.device)[0] for arm in ARMS for seed in SEEDS}
    totals, slices = defaultdict(lambda: defaultdict(float)), 0
    for batch in parent.val_loader(args.num_workers):
        kspace = batch['kspace'].to(args.device)
        slices += len(kspace)
        for (arm, seed), model in models.items():
            spacing = own_spacing(arm)
            windows = None if spacing is None else files[spacing].batch(batch['fname'], batch['slice_id'])
            proposal = model.propose_mask(kspace, spacing_kernels=windows)
            free = (proposal['old_mask'] == 0) & (proposal['valid_mask'] > 0).expand_as(proposal['old_mask'])
            p, mask, total = proposal['rescaled'].double(), proposal['mask'].double(), totals[arm, seed]
            total['locations'] += float(free.sum())
            for name, (low, high) in RANGES.items():
                where = free & (p >= low) & (p < high)
                total[f'n_{name}'] += float(where.sum())
                total[f'taken_{name}'] += float(mask[where].sum())
                total[f'p_{name}'] += float(p[where].sum())
            for i in range(len(p)):
                total['correlation'] += float(torch.corrcoef(torch.stack([p[i][free[i]], mask[i][free[i]]]))[0, 1])
    rows = []
    for (arm, seed), total in totals.items():
        rows.append({'arm': arm, 'seed': seed, 'correlation': total['correlation'] / slices, 'share_p_90': total['n_above_90'] / total['locations'],
                     **{f'sampled_if_p_{name}': total[f'taken_{name}'] / max(total[f'n_{name}'], 1) for name in RANGES},
                     **{f'mean_p_{name}': total[f'p_{name}'] / max(total[f'n_{name}'], 1) for name in RANGES}})
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / 'density_follow.csv', index=False, float_format='%.5f')
    print(slices, 'slices')
    print(frame.groupby('arm').mean(numeric_only=True).drop(columns='seed').round(3).T.to_string())


if __name__ == '__main__':
    main()
