"""Score the greedy_blue networks on all local v1 val volumes, as the parent scored its own.

Each network keeps its learned density; only the draw changes:
  blue     the greedy draw with the generic kernel
  average  the greedy draw with the protocol's mean coil-and-outline kernel
  trained  the network's own evaluation mask (checked to equal `blue`)
Per slice, inside the trainer's apodized metric mask: PSNR with the slice's target max as peak (dB), SSIM and NMSE. The
other two arms' scores, with the same draws, are the parent's (results/<network>_scores.csv.gz there).

    python reports/sense_mask__greedy_blue_noise_joint_r8/analysis/score.py --device cuda:0 --networks greedy_blue_s42
"""
import argparse
from pathlib import Path

import pandas as pd
import torch

from common import RESULTS, SEEDS, kernels, parent


@torch.no_grad()
def score(network, files, device, num_workers, max_batches=None):
    trained, halftone = parent.load_networks(network, device)
    rows = []
    for index, batch in enumerate(parent.val_loader(num_workers)):
        if max_batches is not None and index >= max_batches:
            break
        kspace, target = batch['kspace'].to(device), batch['target'].to(device)
        target = target if target.dim() == 4 else target.unsqueeze(1)
        region = parent.metric_mask_from_real_kspace(kspace, list(batch['anatomy'])).float()
        old_mask, valid = trained._initial_masks(kspace)
        whole_budget = (trained.mask_budget(old_mask, valid).round() + old_mask.sum((1, 2, 3))).long()
        windows = {name: file.batch(batch['fname'], batch['slice_id']) for name, file in files.items()}
        draws = {name: halftone(target, kspace, spacing_kernels=window) for name, window in windows.items()}
        draws['trained'] = trained(target, kspace, spacing_kernels=windows['blue'])
        if not torch.equal(draws['trained']['mask'], draws['blue']['mask']):
            raise RuntimeError(f'{network}: its own evaluation mask differs from the generic draw')
        peak = target.amax((1, 2, 3))
        for name, pred in draws.items():
            samples = pred['mask'].sum((1, 2, 3)).long()
            if (samples != whole_budget).any():
                raise RuntimeError(f'{network}, {name}: {samples.tolist()} samples, budget {whole_budget.tolist()}')
            error = ((pred['output'] - target).pow(2) * region).sum((1, 2, 3))
            psnr = 10 * torch.log10(peak ** 2 / (error / region.sum((1, 2, 3))))
            nmse = error / (target.pow(2) * region).sum((1, 2, 3))
            ssim = parent.masked_ssim(pred['output'], target, region)
            for i, fname in enumerate(batch['fname']):
                rows.append({'key': f'{Path(fname).name}:{int(batch["slice_id"][i])}', 'protocol': batch['condition'][i],
                             'spacing': name, 'psnr': float(psnr[i]), 'ssim': float(ssim[i]), 'nmse': float(nmse[i]),
                             'samples': int(samples[i])})
    frame = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    suffix = '' if max_batches is None else '_smoke'
    frame.to_csv(RESULTS / f'{network}_scores{suffix}.csv.gz', index=False, float_format='%.6f')
    print(network, frame.groupby('spacing').psnr.mean().round(3).to_dict(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--networks', nargs='+', default=[f'greedy_blue_s{seed}' for seed in SEEDS])
    parser.add_argument('--max-batches', type=int, help='score only this many val batches (a smoke test)')
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    for network in args.networks:
        score(network, kernels(), args.device, args.num_workers, args.max_batches)


if __name__ == '__main__':
    main()
