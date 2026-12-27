"""Where the greedy_blue evaluation masks put their samples, over all val slices (no reconstruction); the statistics are the
parent's (analysis/mask_stats.py there: share touching a neighbour, share within 32 / 64 / 96 px of the k-space centre, share
at locations with probability under 0.05, the preselected centre excluded).

Draws: `trained` = the network's own mask (generic kernel), `average` = its density drawn with the protocol kernel. The other
arms' rows are copied from the parent's results/mask_stats.csv. Writes results/mask_stats.csv.

    python reports/sense_mask__greedy_blue_noise_joint_r8/analysis/mask_stats.py --device cuda:0
"""
import argparse
import sys
from collections import defaultdict

import pandas as pd
import torch

from common import PARENT, RESULTS, SEEDS, kernels, load_parent, parent

sys.modules['score'] = parent  # the parent's mask_stats imports its scorer by that name
statistics = load_parent('mask_stats').statistics


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    args = parser.parse_args()
    files = kernels()
    models = {seed: parent.load_networks(f'greedy_blue_s{seed}', args.device)[0] for seed in SEEDS}
    totals, count = defaultdict(lambda: defaultdict(float)), 0
    for batch in parent.val_loader(args.num_workers):
        kspace = batch['kspace'].to(args.device)
        height, width = kspace.shape[2:4]
        rows, columns = torch.meshgrid(torch.arange(height) - height // 2, torch.arange(width) - width // 2, indexing='ij')
        radius = torch.hypot(rows.float(), columns.float()).to(args.device)
        count += len(kspace)
        for seed, model in models.items():
            for draw, name in (('trained', 'blue'), ('average', 'average')):
                proposal = model.propose_mask(kspace, spacing_kernels=files[name].batch(batch['fname'], batch['slice_id']))
                for key, value in statistics(proposal, radius).items():
                    totals[seed, draw][key] += float(value.sum())
    new = pd.DataFrame([{'arm': 'greedy_blue', 'seed': seed, 'draw': draw, **{key: value / count for key, value in sums.items()}}
                        for (seed, draw), sums in totals.items()])
    old = pd.read_csv(PARENT / 'results' / 'mask_stats.csv')
    frame = pd.concat([new, old[old.arm.isin(['average', 'null_region'])]])
    frame.sort_values(['arm', 'draw', 'seed']).to_csv(RESULTS / 'mask_stats.csv', index=False, float_format='%.5f')
    print(count, 'slices')
    print(frame.groupby(['arm', 'draw']).mean(numeric_only=True).drop(columns='seed').round(3).T.to_string())


if __name__ == '__main__':
    main()
