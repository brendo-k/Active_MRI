"""Reconstructions, masks and kernels of the example slices, seed 42, for figures.py.

Per protocol two val slices, picked from null_region_s42's scores before looking at any image: the slice of median PSNR
among objects over 25% of the field of view, and the one among objects under 25%. Written to EXP_DIR/examples.npz.

    python reports/sense_mask__support_spacing_joint_r8/analysis/examples.py --device cuda:0
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from score import EXP_DIR, OUT, SPACINGS, SpacingKernels, load_networks, metric_mask_from_real_kspace, val_loader

SEED = 42


def chosen_keys():
    scores = pd.read_csv(OUT / f'null_region_s{SEED}_scores.csv.gz')
    slices = pd.read_csv(OUT / 'kernel_slices.csv').set_index('key')
    scores = scores[scores.spacing == 'trained'].join(slices.support_area, on='key')
    keys = {}
    for protocol, group in scores.groupby('protocol'):
        for size, part in (('large', group[group.support_area >= 0.25]), ('small', group[group.support_area < 0.25])):
            ranked = part.sort_values('psnr')
            keys[f'{protocol}|{size}'] = ranked.key.iloc[len(ranked) // 2]
    return keys


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    device = parser.parse_args().device
    torch.backends.cudnn.benchmark = False
    wanted = chosen_keys()
    dataset_loader = val_loader(0)
    index = {}
    offset = 0
    for part in dataset_loader.dataset.datasets:
        index.update({f'{Path(fname).name}:{int(slice_id)}': offset + i for i, (fname, slice_id) in enumerate(part.examples)})
        offset += len(part)
    batch = dataset_loader.collate_fn([dataset_loader.dataset[index[key]] for key in wanted.values()])
    kspace, target = batch['kspace'].to(device), batch['target'].to(device)
    target = target if target.dim() == 4 else target.unsqueeze(1)
    stored = {'names': np.array(list(wanted)), 'keys': np.array(list(wanted.values())), 'target': target[:, 0].cpu().numpy(),
              'region': metric_mask_from_real_kspace(kspace, list(batch['anatomy']))[:, 0].bool().cpu().numpy()}
    for arm in (*SPACINGS, 'null_region'):
        trained, _ = load_networks(f'{arm}_s{SEED}', device)
        windows = None
        if arm in SPACINGS:
            windows = SpacingKernels(EXP_DIR / 'kernels' / f'{arm}.npz').batch(batch['fname'], batch['slice_id'])
            stored[f'{arm}_kernel'] = windows.numpy()
        pred = trained(target, kspace, spacing_kernels=windows)
        density = trained.propose_mask(kspace, spacing_kernels=windows)['rescaled']
        stored.update({f'{arm}_output': pred['output'][:, 0].cpu().numpy(), f'{arm}_mask': pred['mask'][:, 0].bool().cpu().numpy(),
                       f'{arm}_density': density[:, 0].cpu().numpy()})
    np.savez_compressed(EXP_DIR / 'examples.npz', **stored)
    print(wanted)


if __name__ == '__main__':
    main()
