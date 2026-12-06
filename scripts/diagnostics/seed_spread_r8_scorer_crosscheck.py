"""Checks that seed_spread_r8_score.py reproduces the scorer the proposal names, varnet_train_speed_eval.score
(reports/loupe_training__seed_spread_r8/proposal.md), for one run on its own mask. The reference scorer runs on the same
full val loader with the same seeded draws, and its per-slice PSNR and SSIM are compared with the scores cached in
<scale>.per_slice.npz. Run it on the card type that produced the cache.

    python scripts/diagnostics/seed_spread_r8_scorer_crosscheck.py --run <runs>/J_s42_p20 \
        --cache reports/loupe_training__seed_spread_r8/p20.per_slice.npz \
        --out reports/loupe_training__seed_spread_r8/scorer_crosscheck_p20.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
import seed_spread_r8_score  # noqa: E402
from varnet_train_speed_eval import score as reference_score  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1234, 4321])
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    val_loader = seed_spread_r8_score.full_val_loader(args.run)
    reference = reference_score(args.run, val_loader, torch.device(args.device), args.seeds)
    cached = np.load(args.cache, allow_pickle=True)
    key = f'{args.run.name}@{args.run.name}'
    result = {'run': args.run.name, 'seeds': args.seeds,
              'same_slice_order': bool(np.array_equal(cached['volume'], reference['volume']))}
    for metric in ('psnr', 'ssim'):
        ref, mine = reference[metric].astype(np.float64), cached[f'{key}/{metric}']
        result[metric] = {'reference_pooled': float(ref.mean()), 'cached_pooled': float(mine.mean()),
                          'max_abs_slice_diff': float(np.abs(ref - mine).max()), 'n_slices': int(len(ref))}
    args.out.write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
