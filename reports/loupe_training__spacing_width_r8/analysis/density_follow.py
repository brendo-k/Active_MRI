"""How closely the evaluation masks of the six new networks follow the learned density p, over all val slices (no reconstruction).

Readouts and ranges are those of reports/sense_mask__greedy_blue_noise_joint_r8/analysis/density_follow.py, whose rows are copied for
the reused arms. Outside the preselected centre and inside the acquired region, each network with its own kernel:
  sampled_if_p_*   share of the locations in that range of p that are sampled; a draw that honours p gives about p
  mean_p_*         mean p in that range
  share_p_90       share of the locations with p >= 0.9
  correlation      Pearson correlation between p and the mask, mean over slices
The masks are drawn again on Yippee; the correlation the scorer stored on CoreHPC has to come out the same (within 0.001).
Writes results/density_follow.csv.

    python reports/loupe_training__spacing_width_r8/analysis/density_follow.py --device cuda:0
"""
import argparse
from collections import defaultdict

import pandas as pd
import torch

import score
from common import BASELINE_RUN, EXP_DIR, GREEDY, RESULTS, SEEDS, WIDTHS

RANGES = {'below_05': (0, 0.05), '05_50': (0.05, 0.5), '50_90': (0.5, 0.9), 'above_90': (0.9, 1.01)}
SAME_MASKS = 0.001


def add_batch(total, proposal):
    free = ((proposal['old_mask'] == 0) & (proposal['valid_mask'] > 0)).expand_as(proposal['mask'])
    p, mask = proposal['rescaled'].double(), proposal['mask'].double()
    total['slices'] += len(p)
    total['locations'] += float(free.sum())
    total['correlation'] += float(score.mask_statistics(proposal)['follow'].sum())
    for name, (low, high) in RANGES.items():
        where = free & (p >= low) & (p < high)
        total[f'n_{name}'] += float(where.sum())
        total[f'taken_{name}'] += float(mask[where].sum())
        total[f'p_{name}'] += float(p[where].sum())


def as_row(width, seed, total):
    return {'arm': f'width_{width}', 'seed': seed, 'correlation': total['correlation'] / total['slices'],
            'share_p_90': total['n_above_90'] / total['locations'],
            **{f'sampled_if_p_{name}': total[f'taken_{name}'] / max(total[f'n_{name}'], 1) for name in RANGES},
            **{f'mean_p_{name}': total[f'p_{name}'] / max(total[f'n_{name}'], 1) for name in RANGES}}


def check_against_corehpc(rows):
    for row in rows:
        stored = pd.read_csv(RESULTS / f'{row["arm"]}_s{row["seed"]}_scores.csv.gz')
        there = stored[stored.width == row['arm'].removeprefix('width_')].follow.mean()
        print(f'{row["arm"]}_s{row["seed"]}: correlation {row["correlation"]:.5f} here, {there:.5f} on CoreHPC')
        if abs(there - row['correlation']) > SAME_MASKS:
            raise SystemExit('the masks drawn here differ from the ones scored on CoreHPC')


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    args = parser.parse_args()
    kernels = score.load_kernels(EXP_DIR / 'kernels')
    models = {(width, seed): score.parent.load_networks(EXP_DIR / 'runs' / f'width_{width}_s{seed}', args.device)[0]
              for width in WIDTHS for seed in SEEDS}
    totals = defaultdict(lambda: defaultdict(float))
    for batch in score.val_loader(BASELINE_RUN, args.num_workers):
        kspace = batch['kspace'].to(args.device)
        for (width, seed), model in models.items():
            windows = kernels[width].batch(batch['fname'], batch['slice_id'])
            add_batch(totals[width, seed], model.propose_mask(kspace, spacing_kernels=windows))
    rows = [as_row(width, seed, total) for (width, seed), total in totals.items()]
    check_against_corehpc(rows)
    table = pd.concat([pd.DataFrame(rows), pd.read_csv(GREEDY / 'results' / 'density_follow.csv')])
    table.to_csv(RESULTS / 'density_follow.csv', index=False, float_format='%.5f')
    print(sorted({int(total['slices']) for total in totals.values()}), 'slices')
    print(table.groupby('arm').mean(numeric_only=True).drop(columns='seed').round(3).T.to_string())


if __name__ == '__main__':
    main()
