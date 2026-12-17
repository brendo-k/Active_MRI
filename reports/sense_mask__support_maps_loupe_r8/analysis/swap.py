"""Mask swap: is pre_network's loss in its learned mask or in its trained network and maps?

For each seed, both trained models decode both arms' evaluation masks (propose_mask, the deterministic unshifted
blue-noise mask) on all val slices, through reconstruct_from_mask. Own-mask decodes take the same path as the swaps, and must
reproduce score.py. Scored like score.py: per-slice PSNR (dB, peak = slice target max) in the trainer and kept regions.

    python reports/sense_mask__support_maps_loupe_r8/analysis/swap.py --device cuda:0 --seeds 42
"""
import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402
from ceiling import region_psnr  # noqa: E402
from score import load_model, val_loader_for  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / 'results'
METHODS = ('null', 'pre')


@torch.no_grad()
def swap(seed, device, num_workers):
    models = {method: load_model(f'{method}_s{seed}', device)[0] for method in METHODS}
    rows = []
    for batch in val_loader_for(f'null_s{seed}', num_workers):
        full_kspace, target = batch['kspace'].to(device), batch['target'].to(device)
        target4 = target.unsqueeze(1)
        masks = {method: model.propose_mask(full_kspace)['mask'] for method, model in models.items()}
        _, support = models['pre'].sensetivity_net(torch.view_as_complex(full_kspace.contiguous()),
                                                   mask_method='pre_network')
        trainer = metric_mask_from_real_kspace(full_kspace, list(batch['anatomy'])).bool()
        regions = {'trainer': trainer, 'kept': trainer & support.bool()}
        scored = {}
        for network, model in models.items():
            maps, _ = model.sense_maps_for(full_kspace)
            for mask_from, mask in masks.items():
                output = model.reconstruct_from_mask(full_kspace, mask, maps)
                scored[f'{network}_net_{mask_from}_mask'] = region_psnr(output, target4, regions)
        for i, anatomy in enumerate(batch['anatomy']):
            row = {'fname': batch['fname'][i], 'slice_id': int(batch['slice_id'][i]), 'anatomy': anatomy, 'seed': seed}
            for name, values in scored.items():
                for key, tensor in values.items():
                    if key.endswith('psnr'):
                        row[f'{name}_{key}'] = float(tensor[i])
            rows.append(row)
    (OUT / f'swap_s{seed}_slices.json').write_text(json.dumps(rows))
    for name in scored:
        print(seed, name, 'trainer PSNR mean', sum(r[f'{name}_trainer_psnr'] for r in rows) / len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    args = parser.parse_args()
    for seed in args.seeds:
        swap(seed, args.device, args.num_workers)


if __name__ == '__main__':
    main()
