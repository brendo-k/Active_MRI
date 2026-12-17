"""How well could each arm's output path show the true image, with no undersampling and no reconstruction network?

The model's output image is _output_image(x, S, extent): RSS over coils of S_c x with each coil's k-space cut to the
acquired extent. With pre_network maps S_c is zero outside the support, so even a perfect x leaves a hard edge that the
extent cut turns into ringing. Per val slice, scored like score.py (regions trainer / kept / cut / background, PSNR with
the slice's target max):
  own_maps     x* = sum_c conj(S_c) IFFT(k_c) of the fully sampled k-space, through the arm's own sensitivity net and
               output path: the ceiling the arm's maps and output path allow
  support_only perfect maps: each true coil image times the pre_network support, cut to the extent, then RSS. Arm
               independent: the ceiling of any pre_network model, whatever its network or maps
  no_support   the same without the support; reproduces the target (a check of the operator)
The support_only images go to EXP_DIR/scores/support_only_images.npz for edge_profile.py.

    python reports/sense_mask__support_maps_loupe_r8/analysis/ceiling.py --device cuda:0
"""
import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from activemri.utils.image_processing import fft_2d_img as torch_fft2  # noqa: E402
from activemri.utils.image_processing import ifft_2d_img as torch_ifft2  # noqa: E402
from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402
from score import ARMS, EXP_DIR, load_model, val_loader_for  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / 'results'


def rss(coil_images):
    return coil_images.abs().pow(2).sum(dim=1, keepdim=True).sqrt()


def region_psnr(image, target, regions):
    peak = target.amax(dim=(1, 2, 3))
    error = (image - target).pow(2)
    result = {}
    for name, region in regions.items():
        weights = region.float()
        count = weights.sum(dim=(1, 2, 3))
        sse = (error * weights).sum(dim=(1, 2, 3))
        result[f'{name}_sse'] = sse
        result[f'{name}_psnr'] = 10 * torch.log10(peak ** 2 / (sse / count.clamp(min=1)).clamp(min=1e-20))
    return result


@torch.no_grad()
def ceilings(arm, device, num_workers, with_support_only):
    model, _, _ = load_model(arm, device)
    rows, support_only_images, keys = [], [], []
    for batch in val_loader_for(arm, num_workers):
        full_kspace, target = batch['kspace'].to(device), batch['target'].to(device).unsqueeze(1)
        kspace = torch.view_as_complex(full_kspace.contiguous())
        maps, _ = model.sense_maps_for(full_kspace)
        _, support = model.sensetivity_net(kspace, mask_method='pre_network')
        extent = model._kspace_extent(full_kspace)
        valid = model._valid_kspace_mask(full_kspace)
        coil_images = torch_ifft2(kspace)
        own_maps = model._output_image((coil_images * maps.conj()).sum(dim=1, keepdim=True), maps, extent, valid)
        support_only = rss(torch_ifft2(torch_fft2(coil_images * support) * extent))
        no_support = rss(torch_ifft2(torch_fft2(coil_images) * extent))

        trainer = metric_mask_from_real_kspace(full_kspace, list(batch['anatomy'])).bool()
        inside = support.bool()
        regions = {'trainer': trainer, 'kept': trainer & inside, 'cut': trainer & ~inside, 'background': ~trainer}
        scored = {'own_maps': region_psnr(own_maps, target, regions)}
        if with_support_only:
            scored['support_only'] = region_psnr(support_only, target, regions)
            scored['no_support'] = region_psnr(no_support, target, regions)
            support_only_images.append(support_only[:, 0].half().cpu())
        rows_extent = extent[:, 0].amax(dim=-1).mean(dim=-1), extent[:, 0].amax(dim=-2).mean(dim=-1)
        for i, anatomy in enumerate(batch['anatomy']):
            row = {'fname': batch['fname'][i], 'slice_id': int(batch['slice_id'][i]), 'anatomy': anatomy,
                   'extent_rows_fraction': float(rows_extent[0][i]), 'extent_cols_fraction': float(rows_extent[1][i])}
            for name, values in scored.items():
                for key, tensor in values.items():
                    row[f'{name}_{key}'] = float(tensor[i])
            rows.append(row)
            keys.append(f'{batch["fname"][i]}:{int(batch["slice_id"][i])}')
    (OUT / f'{arm}_ceiling_slices.json').write_text(json.dumps(rows))
    if with_support_only:
        reference_keys = np.load(EXP_DIR / 'scores' / 'reference_images.npz')['keys']
        assert list(reference_keys) == keys, 'val order differs from score.py'
        np.savez_compressed(EXP_DIR / 'scores' / 'support_only_images.npz', output=torch.cat(support_only_images).numpy(),
                            keys=np.array(keys))
    print(arm, 'own_maps trainer PSNR mean', np.mean([r['own_maps_trainer_psnr'] for r in rows]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--arms', nargs='+', default=list(ARMS))
    args = parser.parse_args()
    for arm in args.arms:
        ceilings(arm, args.device, args.num_workers, with_support_only=arm == ARMS[0])


if __name__ == '__main__':
    main()
