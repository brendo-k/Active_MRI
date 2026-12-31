"""What the new draw and the fine-tuning do to the masks, on every slice of the FLAIR dev half (no reconstruction beyond SeqMRI's own).

Per network and draw (the fixed test draw), without the preselected centre:
  touching        share of the samples with another one directly above, below, left or right, after each step
  moved           share of the samples that the starting network, drawn the same way, does not take
  density_change  sum |p - p_start| / sum p_start for the first step's density p, which reads the same data in both networks
  larger_side     share of the samples on the side of k-space (left or right of its middle column) that holds more of them
  crowding        around each sample, the sampled share of the other 80 points of the 9 x 9 patch, averaged over the samples
The last two were added after the comparison had been read, to see whether SeqMRI leaves less room to space its samples.
Writes results/masks.csv.

    CUDA_VISIBLE_DEVICES=0 python reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/masks.py
"""
import argparse
import sys
from collections import defaultdict

import pandas as pd
import torch

from common import PAIRS, REPO, RESULTS, SIGMA, run_dir

sys.path[:0] = [str(REPO), str(REPO / 'scripts' / 'eval')]
import eval_multistep_adaptivity as scorer  # noqa: E402


def load(name, new_draw, device):
    swap = {'selection': 'kernel_halftone', 'spacing_sigma': SIGMA} if new_draw and name not in PAIRS else {}
    return scorer.load_run(run_dir(name), 'last_model.pt', device, **swap)


def touching(mask, centre):
    around = torch.nn.functional.pad(mask, (1, 1, 1, 1))
    neighbours = around[..., :-2, 1:-1] + around[..., 2:, 1:-1] + around[..., 1:-1, :-2] + around[..., 1:-1, 2:]
    taken = mask * (1 - centre)
    return (taken * (neighbours > 0)).sum((1, 2, 3)) / taken.sum((1, 2, 3))


def larger_side(mask, centre):
    columns = (mask * (1 - centre)).sum((1, 2))
    middle = columns.shape[1] // 2
    return torch.maximum(columns[:, :middle].sum(1), columns[:, middle + 1:].sum(1)) / columns.sum(1)


def crowding(mask, centre, reach=4):
    side = 2 * reach + 1
    others = torch.nn.functional.conv2d(mask, torch.ones(1, 1, side, side, device=mask.device, dtype=mask.dtype), padding=reach) - mask
    taken = mask * (1 - centre)
    return (taken * others).sum((1, 2, 3)) / taken.sum((1, 2, 3)) / (side ** 2 - 1)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    # (network, whether it is drawn with the new draw, the network it started from or None)
    wanted = {(start, new_draw, None) for _, start in PAIRS.values() for new_draw in (False, True)}
    wanted |= {(control, new_draw, start) for control, start in PAIRS.values() for new_draw in (False, True)}
    wanted |= {(new, True, start) for new, (_, start) in PAIRS.items()}
    models, options = {}, None
    for name, new_draw, _ in sorted(wanted, key=str):
        models[name, new_draw], checkpoint = load(name, new_draw, args.device)
        options = checkpoint['options']
    settings = argparse.Namespace(workers=4, chunk=8, val_half='dev', data_root=[])
    dataset, collate = scorer.val_data(run_dir('L_blue_s42'), settings)
    totals = defaultdict(list)
    for batch in scorer.loader(dataset, range(len(dataset)), collate, settings):
        part = scorer.labelled(batch, options, args.device)
        drawn = {key: model.sample_trajectory(part['kspace'], part['labels']) for key, model in models.items()}
        centre, _ = next(iter(models.values()))._initial_masks(part['kspace'])
        for name, new_draw, start in wanted:
            masks, details = drawn[name, new_draw]
            row = {f'touching_step_{step + 1}': touching(mask, centre) for step, mask in enumerate(masks)}
            row |= {'touching': row[f'touching_step_{len(masks)}'], 'larger_side': larger_side(masks[-1], centre),
                    'crowding': crowding(masks[-1], centre)}
            if start is not None:
                before, before_details = drawn[start, new_draw]
                own = masks[-1] - centre
                row['moved'] = (own * (before[-1] == 0)).sum((1, 2, 3)) / own.sum((1, 2, 3))
                p, q = details[0]['rescaled'], before_details[0]['rescaled']
                row['density_change'] = (p - q).abs().sum((1, 2, 3)) / q.sum((1, 2, 3))
            totals[name, new_draw].append(pd.DataFrame({key: value.cpu() for key, value in row.items()}))
    table = pd.DataFrame([{'network': name, 'draw': 'new' if new_draw else 'blue noise', **pd.concat(rows).mean()}
                          for (name, new_draw), rows in sorted(totals.items(), key=str)])
    table.to_csv(RESULTS / 'masks.csv', index=False, float_format='%.4f')
    print(table.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
