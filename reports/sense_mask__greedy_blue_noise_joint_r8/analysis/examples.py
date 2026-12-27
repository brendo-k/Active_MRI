"""greedy_blue_s42's reconstructions, masks and density on the parent's example slices (picked there from null_region_s42's
scores before looking at any image), for figures.py. Written to EXP_DIR/examples.npz.

    python reports/sense_mask__greedy_blue_noise_joint_r8/analysis/examples.py --device cuda:0
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from common import EXP_DIR, kernels, parent


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    device = parser.parse_args().device
    torch.backends.cudnn.benchmark = False
    with np.load(parent.EXP_DIR / 'examples.npz') as stored:
        names, keys, target_before = stored['names'], stored['keys'], stored['target']
    loader = parent.val_loader(0)
    index, offset = {}, 0
    for part in loader.dataset.datasets:
        index.update({f'{Path(fname).name}:{int(slice_id)}': offset + i for i, (fname, slice_id) in enumerate(part.examples)})
        offset += len(part)
    batch = loader.collate_fn([loader.dataset[index[key]] for key in keys])
    kspace, target = batch['kspace'].to(device), batch['target'].to(device)
    target = target if target.dim() == 4 else target.unsqueeze(1)
    assert np.array_equal(target[:, 0].cpu().numpy(), target_before)
    model = parent.load_networks('greedy_blue_s42', device)[0]
    windows = kernels()['blue'].batch(batch['fname'], batch['slice_id'])
    pred = model(target, kspace, spacing_kernels=windows)
    density = model.propose_mask(kspace, spacing_kernels=windows)['rescaled']
    np.savez_compressed(EXP_DIR / 'examples.npz', names=names, keys=keys, greedy_blue_kernel=windows.numpy(),
                        greedy_blue_output=pred['output'][:, 0].cpu().numpy(), greedy_blue_mask=pred['mask'][:, 0].bool().cpu().numpy(),
                        greedy_blue_density=density[:, 0].cpu().numpy())
    print(dict(zip(names.tolist(), keys.tolist())))


if __name__ == '__main__':
    main()
