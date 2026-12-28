"""Spacing kernels of sampler.selection=kernel_halftone, one .npz per arm of sense_mask__support_spacing_joint_r8.

For every train slice (the reference run's volume subset) and every val slice:
  own.npz      w of the slice's coil maps inside its own object support
  other.npz    w of the slice's coil maps inside the support of one random slice of another volume (same protocol, same split)
  average.npz  the mean own kernel of the protocol's train slices (one kernel per protocol)
w is activemri.utils.kernel_halftone.spacing_kernel. The maps are the reference run's sensitivity network's, which reads
only the 10 x 10 k-space centre. The support is an oracle: the metric mask of the fully sampled image, holes filled,
dilated 4 px. slices.csv lists each slice's protocol, support size (fraction of the field of view) and the other slice used.

    python scripts/data/build_spacing_kernels.py --run /export/scratch/bkadota/sense_mask__loss_region_r8/runs/null_region_s42 \
        --out /export/scratch/bkadota/sense_mask__support_spacing_joint_r8/kernels
"""
import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from activemri.training.builders import build_dataloaders  # noqa: E402
from activemri.training.trainer import build_model  # noqa: E402
from activemri.utils.kernel_halftone import spacing_kernel  # noqa: E402
from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402

DILATION = np.hypot(*np.ogrid[-4:5, -4:5]) <= 4.5
OTHER_SEED = 20261224
SPLITS = ('train', 'val')


def tight_support(kspace, anatomies):
    masks = metric_mask_from_real_kspace(kspace, anatomies)[:, 0].bool().cpu().numpy()
    return torch.from_numpy(np.stack([ndimage.binary_dilation(ndimage.binary_fill_holes(mask), DILATION) for mask in masks]))


def ordered_loaders(run, workers):
    """{split: loader} over the run's train subset and all val volumes, in dataset order."""
    cfg = OmegaConf.load(run / '.hydra' / 'config.yaml')
    cfg.datasets.val_limit_volumes = 1.0
    cfg.datasets.num_workers = 0
    loaders = build_dataloaders(cfg)
    return {split: torch.utils.data.DataLoader(loader.dataset, batch_size=8, shuffle=False, num_workers=workers,
                                               collate_fn=loader.collate_fn) for split, loader in zip(SPLITS, loaders)}


def slice_table(loader, split, device):
    rows, supports = [], []
    for batch in loader:
        support = tight_support(batch['kspace'].to(device), batch['anatomy'])
        for i, fname in enumerate(batch['fname']):
            rows.append({'key': f'{Path(fname).name}:{int(batch["slice_id"][i])}', 'volume': Path(fname).name, 'split': split,
                         'protocol': batch['condition'][i], 'support_area': float(support[i].float().mean())})
        supports.append(support)
    return pd.DataFrame(rows), torch.cat(supports)


def choose_others(table, rng):
    """Row index of one random slice of another volume of the same protocol and split, for every row."""
    chosen = np.empty(len(table), int)
    for _, group in table.groupby(['split', 'protocol']):
        for index in group.index:
            chosen[index] = rng.choice(group.index[group.volume != table.volume[index]])
    return chosen


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=16)
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    checkpoint = torch.load(args.run / 'last_model.pt', map_location='cpu', weights_only=False)
    model = build_model(checkpoint['options'])
    model.load_state_dict(checkpoint['model'])
    model = model.to(args.device).eval()

    loaders = ordered_loaders(args.run, args.num_workers)
    tables, supports = zip(*(slice_table(loaders[split], split, args.device) for split in SPLITS))
    table, supports = pd.concat(tables, ignore_index=True), torch.cat(supports)
    assert table.key.is_unique
    others = choose_others(table, np.random.default_rng(OTHER_SEED))
    print(table.groupby(['split', 'protocol']).agg(slices=('key', 'size'), volumes=('volume', 'nunique'),
                                                   support=('support_area', 'median')), flush=True)

    kernels, done = {'own': [], 'other': []}, 0
    for split in SPLITS:
        for batch in loaders[split]:
            index = np.arange(done, done + len(batch['fname']))
            keys = [f'{Path(fname).name}:{int(slice_id)}' for fname, slice_id in zip(batch['fname'], batch['slice_id'])]
            assert keys == table.key[index].tolist()
            maps, _ = model.sense_maps_for(batch['kspace'].to(args.device))
            for arm, chosen in (('own', index), ('other', others[index])):
                kernels[arm].append(spacing_kernel(maps * supports[chosen][:, None].to(args.device)).cpu().numpy())
            done += len(index)
    kernels = {arm: np.concatenate(parts) for arm, parts in kernels.items()}

    args.out.mkdir(parents=True, exist_ok=True)
    keys = table.key.to_numpy(dtype=str)
    for arm, windows in kernels.items():
        np.savez_compressed(args.out / f'{arm}.npz', windows=windows, keys=keys, rows=np.arange(len(keys)))
    protocols = sorted(table.protocol.unique())
    average = np.stack([kernels['own'][((table.split == 'train') & (table.protocol == name)).to_numpy()].mean(0)
                        for name in protocols]).astype(np.float32)
    np.savez_compressed(args.out / 'average.npz', windows=average, keys=keys,
                        rows=table.protocol.map(protocols.index).to_numpy(), protocols=np.array(protocols))
    overlap = [(supports[i] & supports[j]).sum() / (supports[i] | supports[j]).sum() for i, j in enumerate(others)]
    table.assign(other=table.key[others].to_numpy(), other_area=table.support_area[others].to_numpy(),
                 iou_other=np.array(overlap)).to_csv(args.out / 'slices.csv', index=False)
    print(f'{len(keys)} slices written to {args.out}')


if __name__ == '__main__':
    main()
