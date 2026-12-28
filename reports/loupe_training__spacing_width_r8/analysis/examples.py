"""Reconstructions, masks and densities of both widths, seed 42, on the example slices of the earlier reports, for figures.py.

The slices were picked from null_region_s42's scores before anyone looked at an image: per protocol the slice of median PSNR among
objects over 25% of the field of view, and among smaller ones. Written to EXP_DIR/examples.npz.

    python reports/loupe_training__spacing_width_r8/analysis/examples.py --device cuda:0
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import score
from common import BASELINE_RUN, EXP_DIR, SPACING_EXP_DIR, WIDTHS

SAME_TARGET = 1e-6  # of the slice's peak: the number of CPU threads changes the last digits of a target


def batch_of(keys):
    loader = score.val_loader(BASELINE_RUN, 0)
    index, offset = {}, 0
    for part in loader.dataset.datasets:
        index.update({f'{Path(fname).name}:{int(slice_id)}': offset + i for i, (fname, slice_id) in enumerate(part.examples)})
        offset += len(part)
    return loader.collate_fn([loader.dataset[index[key]] for key in keys])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    device = parser.parse_args().device
    torch.backends.cudnn.benchmark = False
    with np.load(SPACING_EXP_DIR / 'examples.npz') as earlier:
        names, keys, stored_target = earlier['names'], earlier['keys'], earlier['target']
    batch = batch_of(keys)
    kspace, target = batch['kspace'].to(device), batch['target'].to(device)
    target = target if target.dim() == 4 else target.unsqueeze(1)
    difference = np.abs(target[:, 0].cpu().numpy() - stored_target).max((1, 2)) / stored_target.max((1, 2))
    if difference.max() > SAME_TARGET:
        raise SystemExit(f'the val slices differ from the earlier examples by {difference.max():.1e} of the peak')
    examples = {'names': names, 'keys': keys}
    for width, file in score.load_kernels(EXP_DIR / 'kernels').items():
        model = score.parent.load_networks(EXP_DIR / 'runs' / f'width_{width}_s42', device)[0]
        windows = file.batch(batch['fname'], batch['slice_id'])
        pred = model(target, kspace, spacing_kernels=windows)
        density = model.propose_mask(kspace, spacing_kernels=windows)['rescaled']
        examples.update({f'width_{width}_kernel': windows.numpy(), f'width_{width}_output': pred['output'][:, 0].cpu().numpy(),
                         f'width_{width}_mask': pred['mask'][:, 0].bool().cpu().numpy(), f'width_{width}_density': density[:, 0].cpu().numpy()})
    assert set(WIDTHS) == {name.split('_')[1] for name in examples if name.startswith('width')}
    np.savez_compressed(EXP_DIR / 'examples.npz', **examples)
    print(dict(zip(names.tolist(), keys.tolist())))


if __name__ == '__main__':
    main()
