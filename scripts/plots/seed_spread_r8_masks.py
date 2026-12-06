"""Agreement between the loupe_training__seed_spread_r8 joint masks (reports/loupe_training__seed_spread_r8/proposal.md).

For one operating point (--scale full or p20), the J masks p = sigmoid(slope * logit), before the per-slice budget
rescale, compared over the learnable region: the union of the val slices' acquired k-space, minus the pre-selected
centre.
- Pearson correlation of p, unsmoothed, in the smooth band (normalised 4 px Gaussian blur inside the region) and in the
  pixel band (p minus its smooth band), per pair of seeds;
- Dice of the top-k masks, k = each map's expected sample count in the region; chance = the region's sampling density;
  the draw-noise reference is the expected Dice of two independent Bernoulli draws of the same p (sum p^2 / sum p);
- the radial profile, mean p in 4 px rings about DC: the largest absolute difference between two seeds' profiles, and
  the expected sample count inside radius 48 px;
- the right-band count (rows within 12 of centre, columns more than 72 right of centre; sum of p), as in
  scripts/plots/loupe_mask_commitment_r8_masks.py.

    python scripts/plots/seed_spread_r8_masks.py --runs-dir ~/scratch/loupe_training__seed_spread_r8/runs --scale full \
        --out ~/scratch/loupe_training__seed_spread_r8/scores/masks_full.json
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter

import _path  # noqa: F401
from activemri.training.builders import build_dataloaders
from activemri.training.trainer import build_model

MASK_KEY = 'sampler.mask_net.mask'
SMOOTH_SIGMA_PX = 4.0
RING_WIDTH_PX = 4
INNER_RADIUS_PX = 48
BAND_HALF_ROWS, BAND_RIGHT_OFFSET = 12, 72


def probability_map(run_dir):
    ckpt = torch.load(run_dir / 'last_model.pt', map_location='cpu', weights_only=False)
    weights = {k.removeprefix('module.'): v for k, v in ckpt['model'].items()}[MASK_KEY]
    if weights.shape[0] != 1:
        raise ValueError(f'{run_dir} holds {weights.shape[0]} masks; expected one shared mask')
    return torch.sigmoid(ckpt['options'].slope * weights[0, ..., 0].double()).numpy()


@torch.no_grad()
def learnable_region(run_dir, device, val_limit_volumes=None):
    """Union of the val slices' acquired k-space, minus the pre-selected centre, as a bool [H, W]."""
    ckpt = torch.load(run_dir / 'last_model.pt', map_location='cpu', weights_only=False)
    model = build_model(ckpt['options']).to(device).eval()
    cfg = OmegaConf.load(run_dir / '.hydra' / 'config.yaml')
    cfg.datasets.limit_volumes = 1
    cfg.datasets.val_limit_volumes = val_limit_volumes
    acquired, centre = None, None
    for batch in build_dataloaders(cfg)[1]:
        old_mask, valid = model._initial_masks(batch['kspace'].to(device))
        acquired = valid.amax(dim=0)[0] if acquired is None else torch.maximum(acquired, valid.amax(dim=0)[0])
        centre = model._init_mask(batch['kspace'][:1].to(device))[0, 0]
    return ((acquired > 0) & (centre == 0)).cpu().numpy()


def smooth_band(p, region):
    weight = region.astype(float)
    return np.where(region, gaussian_filter(p * weight, SMOOTH_SIGMA_PX, mode='constant')
                    / np.maximum(gaussian_filter(weight, SMOOTH_SIGMA_PX, mode='constant'), 1e-12), 0.0)


def correlation(a, b, region):
    return float(np.corrcoef(a[region], b[region])[0, 1])


def top_k(p, region):
    k = int(round(p[region].sum()))
    chosen = np.zeros(p.shape, bool)
    flat = np.flatnonzero(region)
    chosen.flat[flat[np.argsort(p.flat[flat])[::-1][:k]]] = True
    return chosen


def dice(a, b):
    return float(2 * (a & b).sum() / (a.sum() + b.sum()))


def radius_px(shape):
    rows = np.arange(shape[0]) - shape[0] // 2
    cols = np.arange(shape[1]) - shape[1] // 2
    return np.hypot(rows[:, None], cols[None, :])


def radial_profile(p, region):
    rings = (radius_px(p.shape) // RING_WIDTH_PX).astype(int)
    counts = np.bincount(rings[region])
    sums = np.bincount(rings[region], weights=p[region], minlength=len(counts))
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def right_band(p):
    centre_row, centre_col = p.shape[0] // 2, p.shape[1] // 2
    return float(p[centre_row - BAND_HALF_ROWS:centre_row + BAND_HALF_ROWS + 1, centre_col + BAND_RIGHT_OFFSET:].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs-dir', type=Path, required=True)
    parser.add_argument('--scale', choices=['full', 'p20'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--val-limit-volumes', type=float, help='build the region from a fraction of val (smoke tests only)')
    args = parser.parse_args()

    suffix = '_p20' if args.scale == 'p20' else ''
    runs = {seed: args.runs_dir.expanduser() / f'J_s{seed}{suffix}' for seed in args.seeds}
    maps = {seed: probability_map(run) for seed, run in runs.items()}
    region = learnable_region(runs[args.seeds[0]], torch.device(args.device), args.val_limit_volumes)
    smooth = {seed: smooth_band(p, region) for seed, p in maps.items()}
    binary = {seed: top_k(p, region) for seed, p in maps.items()}
    profiles = {seed: radial_profile(p, region) for seed, p in maps.items()}
    inner = region & (radius_px(region.shape) < INNER_RADIUS_PX)

    per_mask = {seed: {'expected_samples': float(p[region].sum()), 'density': float(p[region].mean()),
                       'draw_noise_dice': float((p[region] ** 2).sum() / p[region].sum()),
                       'expected_samples_inside_48px': float(p[inner].sum()), 'right_band': right_band(p)}
                for seed, p in maps.items()}
    pairs = {}
    for a, b in itertools.combinations(args.seeds, 2):
        pairs[f'{a}-{b}'] = {
            'corr_unsmoothed': correlation(maps[a], maps[b], region),
            'corr_smooth_band': correlation(smooth[a], smooth[b], region),
            'corr_pixel_band': correlation(maps[a] - smooth[a], maps[b] - smooth[b], region),
            'dice_top_k': dice(binary[a], binary[b]),
            'radial_profile_max_abs_diff': float(np.nanmax(np.abs(profiles[a] - profiles[b]))),
        }
    means = {key: float(np.mean([pair[key] for pair in pairs.values()])) for key in next(iter(pairs.values()))}
    result = {'scale': args.scale, 'region_locations': int(region.sum()), 'smooth_sigma_px': SMOOTH_SIGMA_PX,
              'per_mask': per_mask, 'pairs': pairs, 'pair_means': means,
              'radial_profiles': {seed: np.nan_to_num(profile).tolist() for seed, profile in profiles.items()}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({'per_mask': per_mask, 'pair_means': means}, indent=1))


if __name__ == '__main__':
    main()
