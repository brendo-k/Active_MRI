"""Readouts 2 and 4: how the two arms' sensitivity maps differ, and decode probes that swap maps, supports and the
output's extent cut. One seed per call: both region-loss models of the seed (null_region, pre_region) on all val slices.

Definitions (per slice, k = fully sampled coil k-space, c = IFFT(k) the true coil images, zero outside the acquired
extent as the target is):
  support_t      RSS of the IFFT of the 10 x 10 k-space centre > t x its max (pre_network uses t = 0.1)
  kept / cut     metric mask inside / outside support_0.1; kept_edge = kept pixels within 8 px (Chebyshev) of the
                 support edge, kept_interior = the rest
  S_ideal        c / RSS(c): the unit-norm maps for which S_ideal^H c = RSS(c), the target
  raw maps       a model's sensitivity net with no support zeroing (unit norm per pixel); its arm maps are these times
                 support_0.1 for pre, unchanged for null
  overlap(S, T)  |sum_c conj(S_c) T_c| per pixel (1 = same up to a per-pixel phase, which the RSS loss leaves free),
                 averaged over a region weighted by target^2
  map ceiling    output path (coil RSS of S_c x, each coil's k-space cut to the acquired extent) at x = S^H c: what the
                 arm's maps and output path allow with no undersampling and no network
Decodes use each model's own deterministic evaluation mask (propose_mask), as score.py does:
  own            own maps (must reproduce the merged report's per-slice PSNR)
  no_extent_cut  own recon, output without cutting the coil k-space to the acquired extent (out of distribution)
  pre_net_null_maps   pre network with the null run's raw maps, rotated per pixel to pre's raw-map phase, times
                 support_0.1 (out of distribution)
  null_net_zeroed     null network with its own maps times support_0.1 (out of distribution)
  null_net_pre_maps   null network with pre's raw maps rotated to null's phase, not zeroed (out of distribution)
  pre_net_support_t   pre network with its raw maps times support_t, t = 0.05 and 0.02 (out of distribution)
Zero-filled share: share of the zero-filled SENSE image's energy (null maps, own mask) outside support_0.1, against the
same share of the fully sampled SENSE image: the aliasing a pre network never sees.
PSNR per region as score.py: peak = the slice's target max, MSE over the region's pixels.

    python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/maps_probes.py --device cuda:0 --seed 42
"""
import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, RESULTS, SCRATCH, arm, source_slices  # noqa: E402

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'reports' / 'sense_mask__support_maps_loupe_r8' / 'analysis'))
from activemri.utils.image_processing import ifft_2d_img as torch_ifft2  # noqa: E402
from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402
from score import load_model, val_loader_for  # noqa: E402

THRESHOLDS = (0.1, 0.05, 0.02)
EDGE_PX = 8
FIGURE_SLICES = 3


def support_at(kspace, threshold):
    centre = torch.zeros_like(kspace)
    h, w = kspace.shape[-2] // 2, kspace.shape[-1] // 2
    centre[..., h - 5:h + 5, w - 5:w + 5] = 1
    rss = torch_ifft2(kspace * centre).abs().pow(2).sum(dim=1, keepdim=True).sqrt()
    return rss > threshold * rss.amax(dim=(-2, -1), keepdim=True)


def erode(region, pixels):
    return -F.max_pool2d(-region.float(), 2 * pixels + 1, stride=1, padding=pixels) > 0.5


def rotate_to(source, reference):
    """`source` maps times the per-pixel phase that best aligns them with `reference`."""
    inner = (source.conj() * reference).sum(dim=1, keepdim=True)
    return source * torch.exp(1j * torch.angle(inner))


def overlap(maps, other):
    return (maps.conj() * other).sum(dim=1, keepdim=True).abs()


def weighted_mean(values, weights):
    return (values * weights).sum(dim=(1, 2, 3)) / weights.sum(dim=(1, 2, 3)).clamp(min=1e-20)


def region_scores(image, target, regions):
    peak = target.amax(dim=(1, 2, 3))
    error = (image - target).pow(2)
    out = {}
    for name, region in regions.items():
        weights = region.float()
        sse = (error * weights).sum(dim=(1, 2, 3))
        out[f'{name}_sse'] = sse
        out[f'{name}_psnr'] = 10 * torch.log10(peak ** 2 / (sse / weights.sum(dim=(1, 2, 3)).clamp(min=1)).clamp(min=1e-20))
    return out


def decode(model, full_kspace, mask, maps, extent):
    recon, _, _ = model._run_reconstructor(full_kspace.contiguous(), mask, maps, None, model._recon_support(None, extent))
    return recon, model._coil_rss(recon, maps, extent)


def figure_keys(seed):
    """Per protocol, the slice whose pre - null trainer PSNR gap sits at the protocol's 25th percentile."""
    null, pre = source_slices('null', seed), source_slices('pre', seed)
    gap = pre.loc[null.index].trainer_psnr - null.trainer_psnr
    keys = []
    for protocol, group in gap.groupby(null.condition):
        keys.append((group - group.quantile(0.25)).abs().idxmin())
    return keys


@torch.no_grad()
def run(seed, device, num_workers, max_batches):
    models = {method: load_model(arm(method, seed), device)[0] for method in ('null', 'pre')}
    reference = source_slices('null', seed)
    wanted = set(figure_keys(seed))
    rows, figure = [], {}
    for batch_index, batch in enumerate(val_loader_for(arm('null', seed), num_workers)):
        if max_batches is not None and batch_index >= max_batches:
            break
        full_kspace, target = batch['kspace'].to(device), batch['target'].to(device).unsqueeze(1)
        kspace = torch.view_as_complex(full_kspace.contiguous())
        supports = {t: support_at(kspace, t) for t in THRESHOLDS}
        support = supports[0.1]
        trainer = metric_mask_from_real_kspace(full_kspace, list(batch['anatomy'])).bool()
        kept = trainer & support
        interior = kept & erode(support, EDGE_PX)
        regions = {'trainer': trainer, 'kept': kept, 'cut': trainer & ~support, 'kept_edge': kept & ~interior,
                   'kept_interior': interior}
        extent = models['null']._kspace_extent(full_kspace)
        valid = models['null']._valid_kspace_mask(full_kspace)
        coils = torch_ifft2(kspace)
        rss = coils.abs().pow(2).sum(dim=1, keepdim=True).sqrt()
        ideal = coils / rss.clamp(min=1e-12)
        energy = target.pow(2)

        raw = {method: model.sensetivity_net(kspace, mask_method=None)[0] for method, model in models.items()}
        arm_maps = {'null': raw['null'], 'pre': raw['pre'] * support}
        check, _ = models['pre'].sense_maps_for(full_kspace)
        assert torch.allclose(check, arm_maps['pre'], atol=1e-5), 'pre maps != raw maps x support_0.1'

        stats = {}
        for method in ('null', 'pre'):
            for name in ('kept_interior', 'kept_edge'):
                stats[f'{method}_ideal_overlap_{name}'] = weighted_mean(overlap(raw[method], ideal), energy * regions[name])
            ceiling = models[method]._output_image((coils * arm_maps[method].conj()).sum(dim=1, keepdim=True),
                                                   arm_maps[method], extent, valid)
            for key, value in region_scores(ceiling, target, regions).items():
                stats[f'{method}_ceiling_{key}'] = value
        for name in ('kept_interior', 'kept_edge'):
            stats[f'pre_null_overlap_{name}'] = weighted_mean(overlap(raw['pre'], raw['null']), energy * regions[name])

        masks = {method: model.propose_mask(full_kspace)['mask'] for method, model in models.items()}
        zero_filled = (torch_ifft2(kspace * masks['null']) * raw['null'].conj()).sum(dim=1, keepdim=True).abs().pow(2)
        full_sense = (coils * raw['null'].conj()).sum(dim=1, keepdim=True).abs().pow(2)
        outside = (~support).float()
        stats['zero_filled_outside_share'] = (zero_filled * outside).sum(dim=(1, 2, 3)) / zero_filled.sum(dim=(1, 2, 3))
        stats['full_outside_share'] = (full_sense * outside).sum(dim=(1, 2, 3)) / full_sense.sum(dim=(1, 2, 3))

        ones = torch.ones_like(extent)
        outputs = {}
        for method, model in models.items():
            recon, outputs[f'{method}_own'] = decode(model, full_kspace, masks[method], arm_maps[method], extent)
            outputs[f'{method}_no_extent_cut'] = model._coil_rss(recon, arm_maps[method], ones)
        null_rotated = rotate_to(raw['null'], raw['pre'])
        pre_rotated = rotate_to(raw['pre'], raw['null'])
        probes = {'pre_net_null_maps': ('pre', null_rotated * support),
                  'null_net_zeroed': ('null', raw['null'] * support),
                  'null_net_pre_maps': ('null', pre_rotated)}
        for t in THRESHOLDS[1:]:
            probes[f'pre_net_support_{t}'] = ('pre', raw['pre'] * supports[t])
        for name, (method, maps) in probes.items():
            outputs[name] = decode(models[method], full_kspace, masks[method], maps, extent)[1]
        for name, image in outputs.items():
            for key, value in region_scores(image, target, regions).items():
                stats[f'{name}_{key}'] = value

        for i in range(len(batch['fname'])):
            key = f'{batch["fname"][i]}:{int(batch["slice_id"][i])}'
            row = {'key': key, 'fname': batch['fname'][i], 'slice_id': int(batch['slice_id'][i]),
                   'condition': reference.loc[key, 'condition'], 'seed': seed,
                   **{f'area_{t}': float(supports[t][i].float().mean()) for t in THRESHOLDS},
                   **{f'{name}_count': float(regions[name][i].float().sum()) for name in regions}}
            row.update({name: float(value[i]) for name, value in stats.items()})
            rows.append(row)
            if key in wanted:
                figure[key] = {'target': target[i, 0], 'support_0.1': support[i, 0], 'support_0.02': supports[0.02][i, 0],
                               'trainer': trainer[i, 0], 'ideal': ideal[i], 'null_raw': raw['null'][i],
                               'pre_raw': raw['pre'][i], 'null_mask': masks['null'][i, 0],
                               **{name: image[i, 0] for name, image in outputs.items()}}
    own_check = np.array([[row['null_own_trainer_psnr'], reference.loc[row['key'], 'trainer_psnr']] for row in rows])
    assert np.abs(own_check[:, 0] - own_check[:, 1]).max() < 0.05, f'own decode differs: {np.abs(own_check[:, 0] - own_check[:, 1]).max()}'
    pre_reference = source_slices('pre', seed)
    pre_check = np.abs(np.array([row['pre_own_trainer_psnr'] - pre_reference.loc[row['key'], 'trainer_psnr'] for row in rows]))
    assert pre_check.max() < 0.05, f'pre own decode differs: {pre_check.max()}'
    suffix = '' if max_batches is None else '_smoke'
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f'maps_probes_s{seed}_slices{suffix}.json').write_text(json.dumps(rows))
    SCRATCH.mkdir(parents=True, exist_ok=True)
    torch.save({key: {name: value.cpu() for name, value in entry.items()} for key, entry in figure.items()},
               SCRATCH / f'figure_slices_s{seed}{suffix}.pt')
    print(seed, len(rows), 'slices; own decode max |dPSNR| null', float(np.abs(own_check[:, 0] - own_check[:, 1]).max()),
          'pre', float(pre_check.max()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--max-batches', type=int, help='a smoke test on this many val batches')
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    run(args.seed, args.device, args.num_workers, args.max_batches)


if __name__ == '__main__':
    main()
