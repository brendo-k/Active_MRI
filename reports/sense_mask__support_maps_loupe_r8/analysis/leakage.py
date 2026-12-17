"""Does the pre arm spend its maps on leaking signal past the support edge?

The training loss is L1 over the whole image, background included, but pre_network maps are zero outside the support.
The only way such a model can put signal into the background is through the output's extent cut: RSS of S_c x with
each coil's k-space cut to the acquired extent, which rings past a hard edge. Brain FLAIR is acquired on about 67% of
the columns, so it has this path; knee is acquired on the whole grid, so it has none.

Per val slice and arm, from the trained model's own maps S (sense_maps_for) and its decode of its own evaluation mask:
  background_fill   mean output over mean target outside the support (0: nothing leaks; 1: background matched)
  map_beyond_extent share of the maps' k-space energy (sum over coils of |FFT(S_c)|^2) outside the acquired extent
  coil_images_beyond_extent  the same share for the coil images S_c x of the model's complex reconstruction x: the
                    energy the output's extent cut removes, which is what rings past the support edge
  map_coherence     energy-weighted coherence of the maps with the true coil images c_c inside the kept region:
                    sum |sum_c conj(S_c) c_c|^2 / sum (RSS(S)^2 RSS(c)^2); 1 when the maps span the coil images
The beyond-extent shares of the support-only perfect maps (c_c times the support over RSS(c)) and of the true coil
images times the support go in the null_s42 rows as perfect_*: what an exact pre_network model would show.

    python reports/sense_mask__support_maps_loupe_r8/analysis/leakage.py --device cuda:0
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

from activemri.utils.image_processing import fft_2d_img as torch_fft2  # noqa: E402
from activemri.utils.image_processing import ifft_2d_img as torch_ifft2  # noqa: E402
from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402
from score import ARMS, load_model, val_loader_for  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / 'results'


def beyond_extent_share(maps, extent):
    spectrum = torch_fft2(maps).abs().pow(2).sum(dim=1, keepdim=True)
    return (spectrum * (1 - extent)).sum(dim=(1, 2, 3)) / spectrum.sum(dim=(1, 2, 3)).clamp(min=1e-20)


def coherence(maps, coil_images, region):
    projection = (coil_images * maps.conj()).sum(dim=1, keepdim=True).abs().pow(2)
    norms = maps.abs().pow(2).sum(dim=1, keepdim=True) * coil_images.abs().pow(2).sum(dim=1, keepdim=True)
    weights = region.float()
    return (projection * weights).sum(dim=(1, 2, 3)) / (norms * weights).sum(dim=(1, 2, 3)).clamp(min=1e-20)


@torch.no_grad()
def leakage(arm, device, num_workers, with_perfect):
    model, _, _ = load_model(arm, device)
    rows = []
    for batch in val_loader_for(arm, num_workers):
        full_kspace, target = batch['kspace'].to(device), batch['target'].to(device)
        kspace = torch.view_as_complex(full_kspace.contiguous())
        prediction = model(target, full_kspace)
        output = prediction['output']
        maps, _ = model.sense_maps_for(full_kspace)
        _, support = model.sensetivity_net(kspace, mask_method='pre_network')
        extent = model._kspace_extent(full_kspace)
        coil_images = torch_ifft2(kspace)
        trainer = metric_mask_from_real_kspace(full_kspace, list(batch['anatomy'])).bool()
        outside = ~support.bool()
        target4 = target.unsqueeze(1)
        readouts = {
            'background_fill': (output * outside).sum(dim=(1, 2, 3)) / (target4 * outside).sum(dim=(1, 2, 3)).clamp(min=1e-20),
            'map_beyond_extent': beyond_extent_share(maps, extent),
            'coil_images_beyond_extent': beyond_extent_share(maps * prediction['recon_complex'], extent),
            'map_coherence': coherence(maps, coil_images, trainer & support.bool()),
        }
        if with_perfect:
            perfect = coil_images * support / coil_images.abs().pow(2).sum(dim=1, keepdim=True).sqrt().clamp(min=1e-12)
            readouts['perfect_map_beyond_extent'] = beyond_extent_share(perfect, extent)
            readouts['perfect_coil_images_beyond_extent'] = beyond_extent_share(coil_images * support, extent)
        for i, anatomy in enumerate(batch['anatomy']):
            rows.append({'fname': batch['fname'][i], 'slice_id': int(batch['slice_id'][i]), 'anatomy': anatomy,
                         **{name: float(values[i]) for name, values in readouts.items()}})
    (OUT / f'{arm}_leakage_slices.json').write_text(json.dumps(rows))
    print(arm, {name: round(sum(r[name] for r in rows) / len(rows), 4) for name in rows[0] if name not in
                ('fname', 'slice_id', 'anatomy')}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--arms', nargs='+', default=list(ARMS))
    args = parser.parse_args()
    for arm in args.arms:
        leakage(arm, args.device, args.num_workers, with_perfect=arm == ARMS[0])


if __name__ == '__main__':
    main()
