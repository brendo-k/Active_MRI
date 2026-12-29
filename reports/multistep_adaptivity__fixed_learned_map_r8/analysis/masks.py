"""What fine-tuning did to the masks: how far each run's masks moved from its starting network's, and how evenly they are
spaced.

For every run found in <runs> and the four starting networks, on every FLAIR dev slice with the map at zero shift:
- moved: share of the run's samples (outside the 10 x 10 centre) that its starting network does not take, and the mean
  blue-noise threshold of the samples it lost and of the new ones (a low one = early in the even pattern's order);
- g1: how often two adjacent locations are both sampled, over what independent draws from the mask's own local density
  would give (Gaussian, 3 px; 1 = independent, 0 = never), outside the centre;
- density: mean sampled share by distance from the k-space centre (10 px rings).
Also saves, for the figures, each learned map and two example slices (the starting SeqMRI network's 25th and 50th
percentile dev slices by PSNR) with their step masks, reconstructions and targets.

    CUDA_VISIBLE_DEVICES=0 .venv/bin/python reports/multistep_adaptivity__fixed_learned_map_r8/analysis/masks.py \
        --runs /export/scratch/bkadota/multistep_adaptivity__fixed_learned_map_r8/runs \
        --out reports/multistep_adaptivity__fixed_learned_map_r8/masks \
        --examples /export/scratch/bkadota/multistep_adaptivity__fixed_learned_map_r8/masks_examples.npz
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / 'scripts' / 'eval')]

import eval_multistep_adaptivity as scorer  # noqa: E402
from activemri.utils.multistep import masked_slice_metrics  # noqa: E402

BASELINES = Path('/export/scratch/bkadota/sdd_sync/runs')
START_SCORES = Path('/export/scratch/bkadota/sdd_sync/scores/F_blue_s42.npz')
STARTS = ('F_blue_s42', 'L_blue_s42', 'L_blue_s43', 'L_blue_s44')
EXAMPLE_PERCENTILES = (25, 50)
DENSITY_SIGMA, RING = 3.0, 10


def start_of(run):
    return 'F_blue_s42' if run.startswith('F_') else f'L_blue_{run.split("_")[2]}'


def blur(values, sigma=DENSITY_SIGMA):
    offsets = torch.arange(-9, 10, device=values.device, dtype=values.dtype)
    kernel = torch.exp(-offsets ** 2 / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    out = F.conv2d(values, kernel[None, None, :, None], padding=(9, 0))
    return F.conv2d(out, kernel[None, None, None, :], padding=(0, 9))


def adjacency(new, free):
    """(observed, expected) counts of adjacent sampled pairs among the free locations [B, 1, H, W]."""
    density = blur(new) / blur(free).clamp(min=1e-6)
    observed = expected = 0.0
    for shift in ((0, 1), (1, 0)):
        inside = free[..., shift[0]:, shift[1]:] * free[..., :free.shape[-2] - shift[0], :free.shape[-1] - shift[1]]
        def pair(values):
            return values[..., shift[0]:, shift[1]:] * values[..., :values.shape[-2] - shift[0], :values.shape[-1] - shift[1]]
        observed = observed + (pair(new) * inside).flatten(1).sum(1)
        expected = expected + (pair(density) * inside).flatten(1).sum(1)
    return observed, expected


@torch.no_grad()
def dev_masks(run, dataset, collate, args):
    """The run's step masks on every dev slice: ([slices, steps, H, W] uint8, centre and valid masks, its model)."""
    model, _ = scorer.load_run(run, 'last_model.pt', args.device)
    model.store_visuals = False
    steps, centres, valids = [], [], []
    for batch in scorer.loader(dataset, np.arange(len(dataset)), collate, args):
        kspace = batch['kspace'].to(args.device)
        masks, _ = model.sample_trajectory(kspace)
        centre, valid = model._initial_masks(kspace)
        steps.append(torch.stack([m[:, 0] for m in masks], 1).byte().cpu())
        centres.append(centre.byte().cpu())
        valids.append(valid.byte().cpu())
    return torch.cat(steps), torch.cat(centres), torch.cat(valids), model


def describe(masks, centre, valid, reference, thresholds):
    height, width = masks.shape[-2:]
    radius = torch.hypot(torch.arange(height)[:, None] - height // 2.0, torch.arange(width)[None] - width // 2.0)
    totals = dict(moved=0.0, taken=0.0, observed=0.0, expected=0.0, lost_threshold=0.0, new_threshold=0.0)
    ring_taken, ring_free = torch.zeros(23), torch.zeros(23)
    ring = (radius / RING).long().clamp(max=22).flatten()
    for start in range(0, len(masks), 32):
        free = ((1 - centre[start:start + 32]) * valid[start:start + 32]).float()
        new = masks[start:start + 32, -1:].float() * free
        old = reference[start:start + 32, -1:].float() * free
        observed, expected = adjacency(new, free)
        totals['moved'] += float((new * (1 - old)).sum())
        totals['taken'] += float(new.sum())
        totals['lost_threshold'] += float((old * (1 - new) * thresholds).sum())
        totals['new_threshold'] += float((new * (1 - old) * thresholds).sum())
        totals['observed'] += float(observed.sum())
        totals['expected'] += float(expected.sum())
        ring_taken.index_add_(0, ring, new.sum((0, 1)).flatten())
        ring_free.index_add_(0, ring, free.sum((0, 1)).flatten())
    swapped = max(totals['moved'], 1.0)  # as many lost as new: every run takes its slice's whole budget
    return {'moved': totals['moved'] / totals['taken'], 'g1': totals['observed'] / totals['expected'],
            'adjacent_pairs_per_slice': totals['observed'] / len(masks),
            'mean_threshold_of_lost_samples': totals['lost_threshold'] / swapped,
            'mean_threshold_of_new_samples': totals['new_threshold'] / swapped,
            'density_by_ring': (ring_taken / ring_free.clamp(min=1)).tolist()}


def example_slices():
    psnr = np.load(START_SCORES)['psnr'][:, 0]
    return [int(np.argsort(psnr)[round(p / 100 * (len(psnr) - 1))]) for p in EXAMPLE_PERCENTILES]


@torch.no_grad()
def reconstructions(model, dataset, collate, positions, masks, args):
    """The example slices' target, metric mask, reconstruction [2, H, W] and PSNR (dB) for the run's final masks."""
    batch = collate([dataset[position] for position in positions])
    part = scorer.labelled(batch, SimpleNamespace(label_classes=['brain'], label_key='anatomy'), args.device)
    image = model.reconstruct_from_mask(part['kspace'], masks[positions, -1:].float().to(args.device),
                                        model.sense_maps_for(part['kspace'])[0])
    psnr = masked_slice_metrics(image, part['target'], part['metric_mask'])['psnr']
    named = [f"{f.removeprefix('file_brain_').removesuffix('.h5')} slice {int(s)}" for f, s in zip(batch['fname'], batch['slice_id'])]
    return {'target': part['target'][:, 0].cpu().numpy(), 'metric_mask': part['metric_mask'].flatten(1).cpu().numpy().reshape(
        len(positions), *image.shape[-2:]), 'named': np.array(named)}, image[:, 0].float().cpu().numpy(), psnr.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='output stem: <out>.json')
    parser.add_argument('--examples', type=Path, required=True, help='.npz for the figures (15 MB, kept out of the repo)')
    parser.add_argument('--chunk', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    args.val_half, args.data_root = 'dev', []
    dataset, collate = scorer.val_data(BASELINES / 'F_blue_s42', args)
    runs = {name: BASELINES / name for name in STARTS}
    runs.update({path.parent.name: path.parent for path in sorted(args.runs.expanduser().glob('[FL]_*/last_model.pt'))})
    references, result, examples, positions = {}, {}, {}, example_slices()
    for name, folder in runs.items():
        masks, centre, valid, model = dev_masks(folder, dataset, collate, args)
        if name in STARTS:
            references[name] = masks
        result[name] = describe(masks, centre, valid, references[name if name in STARTS else start_of(name)],
                                model.sampler.blue_noise.cpu())
        shared, image, psnr = reconstructions(model, dataset, collate, positions, masks, args)
        examples.update(shared)
        examples.update({f'{name}__steps': masks[positions].numpy(), f'{name}__image': image, f'{name}__psnr': psnr})
        offset = model.sampler.threshold_offset
        if offset is not None:
            learned = (model.sampler.slope * offset).cpu()
            seen = valid.any(dim=0)[0] > 0
            result[name]['learned_map_rms_logits'] = float(learned[seen].pow(2).mean().sqrt())
            examples[f'{name}__learned_map'] = learned.numpy()
        print(f"{name}: moved {result[name]['moved']:.3f}, g1 {result[name]['g1']:.3f}", flush=True)
        del model
        torch.cuda.empty_cache()
    args.out.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
    np.savez_compressed(args.examples, **examples)


if __name__ == '__main__':
    main()
