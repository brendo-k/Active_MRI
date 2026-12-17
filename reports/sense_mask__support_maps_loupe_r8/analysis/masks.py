"""C1 and the mask readouts: does the support-trained LOUPE map differ from the control's, and how?

p = sigmoid(slope * logit) of each run's learned map, compared over the 320 x 320 grid minus the 10 x 10 pre-selected
centre (the union of every val slice's acquired region; knee slices fill the grid), with the seed-spread study's
definitions:
  smooth band   p blurred by a 4 px Gaussian, normalised by the blurred region
  pixel band    p minus its smooth band
  top-k Dice    overlap of the k = sum(p) highest-p locations
C1 (frozen): for each seed, corr_smooth(pre_s, null_s) is below the lowest within-arm between-seed smooth-band
correlation (3 null pairs and 3 pre pairs); met if true for 3 of 3 seeds.

Descriptive: ring sums and shares of p (distance from DC, px; p is the map before the sampler's per-slice budget rescale,
so its sum is not a sample count), share of p right of the DC column, committed share (p < 0.05 or > 0.95), and from each run's evaluation masks on val (scores/<arm>_images.npz): mean mask per protocol, its ring counts,
and the PSF side-peak ratio (largest |IFFT(mask)|^2 beyond 20 px of the centre over its median there), per slice.

    python reports/sense_mask__support_maps_loupe_r8/analysis/masks.py
"""
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

EXP_DIR = Path(os.environ.get('EXP_DIR', '/export/scratch/bkadota/sense_mask__support_maps_loupe_r8'))
RESULTS = Path(__file__).resolve().parent.parent / 'results'
SEEDS = (42, 43, 44)
METHODS = ('null', 'pre')
ARMS = tuple(f'{method}_s{seed}' for seed in SEEDS for method in METHODS)
RINGS = ((0, 32), (32, 64), (64, 96), (96, 128), (128, 1e9))
PSF_MIN_OFFSET = 20


def probability(arm):
    checkpoint = torch.load(EXP_DIR / 'runs' / arm / 'last_model.pt', map_location='cpu', weights_only=False)
    logits = checkpoint['model']['sampler.mask_net.mask']
    assert logits.shape[0] == 1, logits.shape
    return torch.sigmoid(checkpoint['options'].slope * logits[0, ..., 0].double()).numpy()


def radius(shape):
    rows = np.arange(shape[0]) - shape[0] // 2
    cols = np.arange(shape[1]) - shape[1] // 2
    return np.hypot(rows[:, None], cols[None, :])


def smooth(p, region):
    weights = region.astype(float)
    blurred = gaussian_filter(p * weights, 4.0, mode='constant')
    return np.where(region, blurred / np.maximum(gaussian_filter(weights, 4.0, mode='constant'), 1e-12), 0)


def corr(a, b, region):
    return float(np.corrcoef(a[region], b[region])[0, 1])


def top_k(p, region):
    k = int(round(p[region].sum()))
    flat = np.flatnonzero(region)
    out = np.zeros(p.shape, bool)
    out.flat[flat[np.argsort(p.flat[flat])[::-1][:k]]] = True
    return out


def ring_sums(values, r):
    return {f'{lo}-{hi if hi < 1e9 else "inf"}': float(values[(r >= lo) & (r < hi)].sum()) for lo, hi in RINGS}


def psf_side_peak(masks):
    psf = np.abs(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(masks.astype(float), axes=(-2, -1))),
                                 axes=(-2, -1))) ** 2
    outside = radius(masks.shape[-2:]) > PSF_MIN_OFFSET
    side = psf[:, outside]
    return side.max(axis=1) / np.median(side, axis=1)


def main():
    maps = {arm: probability(arm) for arm in ARMS}
    shape = maps[ARMS[0]].shape
    centre = np.zeros(shape, bool)
    centre[shape[0] // 2 - 5:shape[0] // 2 + 5, shape[1] // 2 - 5:shape[1] // 2 + 5] = True
    region = ~centre
    r = radius(shape)
    right = np.zeros(shape, bool)
    right[:, shape[1] // 2 + 1:] = True
    smoothed = {arm: smooth(p, region) for arm, p in maps.items()}
    binary = {arm: top_k(p, region) for arm, p in maps.items()}

    per_map = {}
    for arm, p in maps.items():
        inside = np.where(region, p, 0)
        rings = ring_sums(inside, r)
        per_map[arm] = {'raw_p_sum_before_budget_rescale': float(inside.sum()),
                        'committed_share': float(((p[region] < 0.05) | (p[region] > 0.95)).mean()),
                        'right_of_dc_share': float(inside[right].sum() / inside.sum()),
                        'ring_sums': rings,
                        'ring_shares': {ring: value / inside.sum() for ring, value in rings.items()}}

    pairs = {}
    for a, b in itertools.combinations(ARMS, 2):
        pairs[f'{a}|{b}'] = {
            'corr_unsmoothed': corr(maps[a], maps[b], region),
            'corr_smooth_band': corr(smoothed[a], smoothed[b], region),
            'corr_pixel_band': corr(maps[a] - smoothed[a], maps[b] - smoothed[b], region),
            'dice_top_k': float(2 * (binary[a] & binary[b]).sum() / (binary[a].sum() + binary[b].sum()))}

    def smooth_corr(a, b):
        return pairs.get(f'{a}|{b}', pairs.get(f'{b}|{a}'))['corr_smooth_band']

    within = {f'{method}_s{s}|{method}_s{t}': smooth_corr(f'{method}_s{s}', f'{method}_s{t}')
              for method in METHODS for s, t in itertools.combinations(SEEDS, 2)}
    floor = min(within.values())
    cross = {seed: smooth_corr(f'pre_s{seed}', f'null_s{seed}') for seed in SEEDS}
    c1 = {'within_arm_smooth_corr': within, 'within_arm_min': floor, 'cross_arm_same_seed_smooth_corr': cross,
          'seeds_below_floor': int(sum(value < floor for value in cross.values())),
          'met': all(value < floor for value in cross.values())}

    evaluation = {}
    for arm in ARMS:
        images = np.load(EXP_DIR / 'scores' / f'{arm}_images.npz')
        masks = images['mask']
        rows = json.loads((RESULTS / f'{arm}_slices.json').read_text())
        conditions = np.array([row['condition'] for row in rows])
        ratios = psf_side_peak(masks)
        evaluation[arm] = {}
        for condition in sorted(set(conditions)):
            chosen = conditions == condition
            mean_mask = masks[chosen].mean(axis=0)
            evaluation[arm][condition] = {
                'slices': int(chosen.sum()), 'mean_samples_per_slice': float(masks[chosen].sum(axis=(1, 2)).mean()),
                'ring_counts_per_slice': ring_sums(mean_mask * region, r),
                'right_of_dc_share': float((mean_mask * region)[right].sum() / (mean_mask * region).sum()),
                'psf_side_peak_ratio_mean': float(ratios[chosen].mean()),
                'psf_side_peak_ratio_median': float(np.median(ratios[chosen]))}
            np.save(EXP_DIR / 'scores' / f'{arm}_mean_eval_mask_{condition}.npy', mean_mask.astype(np.float32))

    result = {'c1': c1, 'per_map': per_map, 'pairs': pairs, 'evaluation_masks': evaluation}
    np.savez_compressed(EXP_DIR / 'scores' / 'probability_maps.npz', **maps)
    (RESULTS / 'masks.json').write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(c1, indent=1))
    for arm in ARMS:
        print(arm, json.dumps(per_map[arm]))


if __name__ == '__main__':
    main()
