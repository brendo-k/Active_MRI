"""Swap the draw of finished networks, to see how much of the gain needs training with it (added after the frozen comparison).

A network keeps its learned density and its VarNet; only the way the evaluation mask is drawn changes. The null_region networks,
trained with the blue-noise threshold map, are scored with that map and with the one-at-a-time draw at 0.87 and 1.0 px. The 0.87 px
networks (greedy_sharp) are scored with their own draw and with the threshold map. Kernels are the files the networks were trained
with; slices, metrics and mask readouts are those of score.py. Writes results/swapped_<arm>_s<seed>.csv.gz.

    python reports/loupe_training__spacing_width_r8/analysis/score_draws.py --arm null_region --device cuda:0
"""
import argparse

import pandas as pd
import torch

import score
from common import BASELINE_RUN, KERNEL_FILES, RESULTS, SEEDS, SHARP_EXP_DIR, THRESHOLD_MAP

ARMS = {'null_region': (BASELINE_RUN.parent, (THRESHOLD_MAP, '0.87px', '1.0px')),
        'greedy_sharp': (SHARP_EXP_DIR / 'runs', ('0.87px', THRESHOLD_MAP))}


class NoKernels:
    """Stands in for a kernel file when the mask comes from the threshold map, which takes none."""

    def batch(self, fnames, slice_ids):  # noqa: ARG002
        return None


def load_network(run, draw, device):
    checkpoint = torch.load(run / 'last_model.pt', map_location='cpu', weights_only=False)
    options = checkpoint['options']
    if checkpoint['epoch'] + 1 != options.num_epochs:
        raise SystemExit(f'{run} stopped at epoch {checkpoint["epoch"] + 1} of {options.num_epochs}')
    options.selection = THRESHOLD_MAP if draw == THRESHOLD_MAP else 'kernel_halftone'
    model = score.parent.build_model(options)
    model.load_state_dict(checkpoint['model'])
    model.store_visuals = False
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--max-batches', type=int, help='score only this many val batches and write nothing (a smoke test)')
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    runs, draws = ARMS[args.arm]
    kernels = {draw: NoKernels() if draw == THRESHOLD_MAP else score.parent.SpacingKernels(KERNEL_FILES[draw]) for draw in draws}
    networks = {(seed, draw): load_network(runs / f'{args.arm}_s{seed}', draw, args.device) for seed in SEEDS for draw in draws}
    rows = {seed: [] for seed in SEEDS}
    for index, batch in enumerate(score.val_loader(BASELINE_RUN, args.num_workers)):
        if index == args.max_batches:
            break
        for (seed, draw), network in networks.items():
            rows[seed] += score.score_batch(f'{args.arm}_s{seed}', network, {draw: kernels[draw]}, batch, args.device)
        if index % 100 == 0:
            print(f'{index + 1} batches', flush=True)
    for seed, scored in rows.items():
        frame = pd.DataFrame(scored).rename(columns={'width': 'draw'})
        print(f'{args.arm}_s{seed}', len(frame) // len(draws), 'slices')
        print(frame.groupby('draw').mean(numeric_only=True).round(4).to_string(), flush=True)
        if args.max_batches is None:
            frame.to_csv(RESULTS / f'swapped_{args.arm}_s{seed}.csv.gz', index=False, float_format='%.6f')


if __name__ == '__main__':
    main()
