"""Readout 5: what the VarNet's per-coil k-space holds outside the support (the 'slack' hypothesis).

The VarNet carries one k-space per coil. Its U-Net correction is written through the maps, F(S_c U(x)), and its output
reads through them, sum_c conj(S_c) F^H k_c. With maps zeroed outside the support (pre), coil-image content there is
never corrected and never read, yet it still enters the data-consistency step M (k - y). Hypothesis: it can absorb part
of the measured data, so the image inside the support is fitted to less of it.

Per seed, both region-loss models decode their own evaluation mask through the plain cascade loop (VarNetBlock.forward,
the same arithmetic as the fused path), on all val slices. With g_c = F^H k_c the final coil images, c the true coil
images (fully sampled, zero outside the acquired extent), support = pre_network support (threshold 0.1):
  outside_share      sum over coils and pixels outside the support of |g|^2 / the same over all pixels; also for c
  outside_error      ||g - c||^2 outside the support / ||c||^2 (whole image)
  inside_error       ||g - c||^2 inside the support / ||c||^2
  low_k_outside      energy of F(g x outside) in the central 10 x 10 of k-space / energy of F(g) there; also for c
  dc_residual        ||M (k - y)||^2 / ||M y||^2 at the final cascade
Probe (out of distribution): `projected` zeroes every coil image outside the support after each cascade,
k <- F(1_support F^H k), so the data can only be explained inside; scored as the trainer does (trainer and kept PSNR).

    python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/coil_state.py --device cuda:0 --seed 42
"""
import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, RESULTS, arm, source_slices  # noqa: E402
from maps_probes import region_scores, support_at  # noqa: E402

sys.path.insert(0, str(REPO))
from activemri.reconstructors.VarNet import FFT_AXES, VarNetBlock, center, uncenter  # noqa: E402
from activemri.utils.image_processing import ifft_2d_img as torch_ifft2  # noqa: E402
from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402
from score import load_model, val_loader_for  # noqa: E402


def cascades(varnet, masked_kspace, maps, mask, support=None):
    """Final uncentered coil k-space of the plain cascade loop; with `support`, coil images are zeroed outside it
    after every cascade."""
    ref, maps, mask = uncenter(masked_kspace), uncenter(maps), uncenter(mask)
    support = None if support is None else uncenter(support)
    k = ref.clone()
    for cascade in varnet.cascades:
        k = cascade(k, ref, mask, maps)
        if support is not None:
            k = torch.fft.fft2(torch.fft.ifft2(k, dim=FFT_AXES, norm='ortho') * support, dim=FFT_AXES, norm='ortho')
    return k, maps


def per_sample(values):
    return values.flatten(1).sum(dim=1)


@torch.no_grad()
def run(seed, device, num_workers, max_batches):
    models = {method: load_model(arm(method, seed), device)[0] for method in ('null', 'pre')}
    reference = {method: source_slices(method, seed) for method in models}
    rows = []
    for batch_index, batch in enumerate(val_loader_for(arm('null', seed), num_workers)):
        if max_batches is not None and batch_index >= max_batches:
            break
        full_kspace, target = batch['kspace'].to(device), batch['target'].to(device).unsqueeze(1)
        kspace = torch.view_as_complex(full_kspace.contiguous())
        support = support_at(kspace, 0.1).float()
        trainer = metric_mask_from_real_kspace(full_kspace, list(batch['anatomy'])).bool()
        regions = {'trainer': trainer, 'kept': trainer & support.bool()}
        coils = torch_ifft2(kspace)
        coil_energy = per_sample(coils.abs().pow(2))
        centre = torch.zeros_like(support)
        h, w = support.shape[-2] // 2, support.shape[-1] // 2
        centre[..., h - 5:h + 5, w - 5:w + 5] = 1
        centre_u = uncenter(centre)
        outside_u = 1 - uncenter(support)

        def low_k_outside(images_u):
            outside = torch.fft.fft2(images_u * outside_u, dim=FFT_AXES, norm='ortho')
            whole = torch.fft.fft2(images_u, dim=FFT_AXES, norm='ortho')
            return per_sample((outside * centre_u).abs().pow(2)) / per_sample((whole * centre_u).abs().pow(2))

        coils_u = uncenter(coils)
        stats = {'truth_outside_share': per_sample((coils.abs().pow(2)) * (1 - support)) / coil_energy,
                 'truth_low_k_outside': low_k_outside(coils_u)}
        for method, model in models.items():
            maps, _ = model.sense_maps_for(full_kspace)
            mask = model.propose_mask(full_kspace)['mask']
            masked = mask * kspace
            extent = model._kspace_extent(full_kspace)
            k_final, maps_u = cascades(model.reconstructor, masked, maps, mask)
            images_u = torch.fft.ifft2(k_final, dim=FFT_AXES, norm='ortho')
            error = (images_u - coils_u).abs().pow(2)
            stats[f'{method}_outside_share'] = per_sample(images_u.abs().pow(2) * outside_u) / per_sample(images_u.abs().pow(2))
            stats[f'{method}_outside_error'] = per_sample(error * outside_u) / coil_energy
            stats[f'{method}_inside_error'] = per_sample(error * (1 - outside_u)) / coil_energy
            stats[f'{method}_low_k_outside'] = low_k_outside(images_u)
            mask_u, ref_u = uncenter(mask), uncenter(masked)
            stats[f'{method}_dc_residual'] = (per_sample((mask_u * (k_final - ref_u)).abs().pow(2))
                                              / per_sample(ref_u.abs().pow(2)))
            plain = model._coil_rss(VarNetBlock.sens_reduce(k_final, maps_u), maps, extent)
            for key, value in region_scores(plain, target, regions).items():
                stats[f'{method}_plain_{key}'] = value
            k_projected, _ = cascades(model.reconstructor, masked, maps, mask, support)
            projected = model._coil_rss(VarNetBlock.sens_reduce(k_projected, maps_u), maps, extent)
            for key, value in region_scores(projected, target, regions).items():
                stats[f'{method}_projected_{key}'] = value
        for i in range(len(batch['fname'])):
            key = f'{batch["fname"][i]}:{int(batch["slice_id"][i])}'
            row = {'key': key, 'condition': reference['null'].loc[key, 'condition'], 'seed': seed}
            row.update({name: float(value[i]) for name, value in stats.items()})
            rows.append(row)
    for method in models:
        diff = np.abs([row[f'{method}_plain_trainer_psnr'] - reference[method].loc[row['key'], 'trainer_psnr'] for row in rows])
        assert diff.max() < 0.05, f'{method}: plain cascade loop differs from the scorer by {diff.max():.3f} dB'
    suffix = '' if max_batches is None else '_smoke'
    (RESULTS / f'coil_state_s{seed}_slices{suffix}.json').write_text(json.dumps(rows))
    print(seed, len(rows), 'slices', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--max-batches', type=int)
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    run(args.seed, args.device, args.num_workers, args.max_batches)


if __name__ == '__main__':
    main()
