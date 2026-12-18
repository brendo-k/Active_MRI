"""Readout 6: does the support help a plain CG-SENSE solve on real val data (no network)?

The training-free support study used data consistent with the support model. Real coil images hold signal outside the
pre_network support (background noise, tissue under the threshold), which a forward model with zeroed maps cannot
represent. This solves min ||M F S x - y||^2 + lambda ||x||^2 by K conjugate-gradient steps from x = 0 on every val slice,
with y the slice's measured k-space under the null_region run's own evaluation mask, and two map sets:
  full      the null_region run's sensitivity maps (unit norm over the whole field of view)
  support   the same maps times the pre_network support (threshold 0.1)
lambda in LAMBDAS, K in ITERS. The output goes through the trainer's path (coil RSS of S_c x, cut to the acquired extent)
and is scored like score.py: PSNR (dB, peak = slice target max) in the trainer metric mask and in its kept part.

    python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/cg_sense.py --device cuda:0 --seed 42
"""
import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, arm, source_slices  # noqa: E402
from maps_probes import region_scores, support_at  # noqa: E402

from activemri.reconstructors.VarNet import FFT_AXES, center, uncenter  # noqa: E402
from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402
from score import load_model, val_loader_for  # noqa: E402

LAMBDAS = (0.0, 0.01, 0.05)
ITERS = (1, 2, 3, 5, 10, 20)


def solve(kspace_u, maps_u, mask_u, lam):
    """{K: centred image [B, 1, H, W]} after K CG steps from 0 on (A^H A + lam I) x = A^H y, A = mask F maps."""
    def expand(x):
        return torch.fft.fft2(x * maps_u, dim=FFT_AXES, norm='ortho')

    def reduce(k):
        return (torch.fft.ifft2(k, dim=FFT_AXES, norm='ortho') * maps_u.conj()).sum(dim=1, keepdim=True)

    def dot(a, b):
        return (a.conj() * b).real.sum(dim=(1, 2, 3), keepdim=True)

    b = reduce(mask_u * kspace_u)
    x, r = torch.zeros_like(b), b
    p, rr = r, dot(r, r)
    out = {}
    for step in range(1, max(ITERS) + 1):
        ap = reduce(mask_u * expand(p)) + lam * p
        alpha = rr / dot(p, ap).clamp(min=1e-30)
        x = x + alpha * p
        r = r - alpha * ap
        rr_next = dot(r, r)
        p = r + rr_next / rr.clamp(min=1e-30) * p
        rr = rr_next
        if step in ITERS:
            out[step] = center(x)
    return out


@torch.no_grad()
def run(seed, device, num_workers, max_batches):
    model = load_model(arm('null', seed), device)[0]
    reference = source_slices('null', seed)
    rows = []
    for batch_index, batch in enumerate(val_loader_for(arm('null', seed), num_workers)):
        if max_batches is not None and batch_index >= max_batches:
            break
        full_kspace, target = batch['kspace'].to(device), batch['target'].to(device).unsqueeze(1)
        kspace = torch.view_as_complex(full_kspace.contiguous())
        support = support_at(kspace, 0.1).float()
        trainer = metric_mask_from_real_kspace(full_kspace, list(batch['anatomy'])).bool()
        regions = {'trainer': trainer, 'kept': trainer & support.bool()}
        maps, _ = model.sense_maps_for(full_kspace)
        mask = model.propose_mask(full_kspace)['mask']
        extent = model._kspace_extent(full_kspace)
        stats = {}
        for name, map_set in (('full', maps), ('support', maps * support)):
            for lam in LAMBDAS:
                for k, image in solve(uncenter(kspace), uncenter(map_set), uncenter(mask), lam).items():
                    output = model._coil_rss(image, map_set, extent)
                    for key, value in region_scores(output, target, regions).items():
                        if key.endswith('psnr'):
                            stats[f'{name}_lam{lam}_K{k}_{key}'] = value
        for i in range(len(batch['fname'])):
            key = f'{batch["fname"][i]}:{int(batch["slice_id"][i])}'
            rows.append({'key': key, 'condition': reference.loc[key, 'condition'], 'seed': seed,
                         **{name: float(value[i]) for name, value in stats.items()}})
    suffix = '' if max_batches is None else '_smoke'
    (RESULTS / f'cg_sense_s{seed}_slices{suffix}.json').write_text(json.dumps(rows))
    print(seed, len(rows), 'slices', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-batches', type=int)
    args = parser.parse_args()
    run(args.seed, args.device, args.num_workers, args.max_batches)


if __name__ == '__main__':
    main()
