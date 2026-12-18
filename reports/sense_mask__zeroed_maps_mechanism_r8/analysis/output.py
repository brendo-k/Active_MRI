"""Readout 3: where in the image and in k-space pre's extra error sits, and whether pre is biased.

Reads the val images the merged report's scorer saved (float16): $EXP_DIR/scores/<arm>_images.npz (output, sampling
mask) for null_region / pre_region of each seed, and the parked report's reference_images.npz (target, pre_network
support, metric mask). Error e = output - target, in units of the slice's target max (peak). Per protocol and seed:
  depth bands    kept pixels (metric mask inside the support) by Euclidean distance to the nearest pixel outside the
                 support (px): mean e^2 of each arm, and the band's share of the kept-region gap
                 sum(e_pre^2 - e_null^2) over the band / the same over the kept region
  signed error   mean e per band (> 0: too bright)
  spectrum       |FFT2(e x kept)|^2 in radial bins of |k| / k_max (k_max = half the grid; 0.02 = 3.2 px, the 10 x 10
                 preselected centre), split into locations the arm's own mask sampled and did not sample: each bin's
                 share of pre - null. The kept window leaves out the cut rim, where pre's error is minus the target
  gain, offset   per slice least squares output = a target + b over the kept region, b in units of peak
  smooth error   per slice kept-region PSNR (dB, as the scorer) of e, of e minus its kept-region mean, and of e minus
                 its smooth part (Gaussian-weighted local mean over the kept region, sigma 8 px): the pre - null kept
                 gap left after each removal

    python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/output.py
"""
import json

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, gaussian_filter

from common import EXP_DIR, PROTOCOLS, RESULTS, SEEDS, arm, source_slices

REFERENCE = '/export/scratch/bkadota/sense_mask__support_maps_loupe_r8/scores/reference_images.npz'
DEPTHS = {'0-2 px': (0, 2), '2-4 px': (2, 4), '4-8 px': (4, 8), '8-16 px': (8, 16), '16-32 px': (16, 32),
          '>32 px': (32, 1e9)}
SMOOTH_SIGMA = 8
RADII = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5])


def radial_index(size):
    k = np.fft.fftshift(np.fft.fftfreq(size)) * 2
    radius = np.hypot(*np.meshgrid(k, k, indexing='ij'))
    return np.digitize(radius, RADII[1:-1])


def main():
    reference = np.load(REFERENCE)
    keys = reference['keys']
    target_all, support_all, trainer_all = reference['target'], reference['pre_support'], reference['trainer_mask']
    conditions = source_slices('null', 42).loc[keys, 'condition'].values
    bins = radial_index(target_all.shape[-1])
    depth_rows, spectrum_rows, fit_rows, smooth_rows = [], [], [], []
    for seed in SEEDS:
        images = {m: np.load(EXP_DIR / 'scores' / f'{arm(m, seed)}_images.npz') for m in ('null', 'pre')}
        for m, data in images.items():
            assert (data['keys'] == keys).all(), f'{m} s{seed}: val order differs from the reference'
        outputs = {m: data['output'] for m, data in images.items()}
        masks = {m: data['mask'] for m, data in images.items()}
        for protocol in PROTOCOLS:
            index = np.flatnonzero(conditions == protocol)
            depth = {name: {'null_sq': 0.0, 'pre_sq': 0.0, 'null_signed': 0.0, 'pre_signed': 0.0, 'pixels': 0}
                     for name in DEPTHS}
            spectrum = {(m, sampled): np.zeros(len(RADII) - 1) for m in ('null', 'pre') for sampled in (True, False)}
            for i in index:
                target = target_all[i].astype(np.float32)
                peak = target.max()
                support, trainer = support_all[i], trainer_all[i]
                kept = trainer & support
                inside_depth = distance_transform_edt(support)
                errors = {m: (outputs[m][i].astype(np.float32) - target) / peak for m in ('null', 'pre')}
                for name, (low, high) in DEPTHS.items():
                    band = kept & (inside_depth > low) & (inside_depth <= high)
                    entry = depth[name]
                    entry['pixels'] += int(band.sum())
                    for m, e in errors.items():
                        entry[f'{m}_sq'] += float((e[band] ** 2).sum())
                        entry[f'{m}_signed'] += float(e[band].sum())
                for m, e in errors.items():
                    power = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(e * kept), norm='ortho'))) ** 2
                    for sampled in (True, False):
                        where = masks[m][i] == sampled
                        spectrum[(m, sampled)] += np.bincount(bins[where], power[where], minlength=len(RADII) - 1)
                    if kept.sum() > 10:
                        weight = gaussian_filter(kept.astype(np.float32), SMOOTH_SIGMA)
                        smooth = gaussian_filter(e * kept, SMOOTH_SIGMA) / np.maximum(weight, 1e-6)
                        n = kept.sum()
                        sse = {'raw': (e[kept] ** 2).sum(), 'mean_removed': ((e[kept] - e[kept].mean()) ** 2).sum(),
                               'smooth_removed': ((e - smooth)[kept] ** 2).sum()}
                        smooth_rows.append({'seed': seed, 'protocol': protocol, 'method': m, 'slice': int(i),
                                            **{f'psnr_{k}': float(10 * np.log10(n / max(v, 1e-30))) for k, v in sse.items()}})
                        t, o = target[kept] / peak, outputs[m][i].astype(np.float32)[kept] / peak
                        a, b = np.polyfit(t, o, 1)
                        fit_rows.append({'seed': seed, 'protocol': protocol, 'method': m, 'gain': float(a),
                                         'offset': float(b), 'bias': float((o - t).mean())})
            gap = sum(d['pre_sq'] - d['null_sq'] for d in depth.values())
            for name, d in depth.items():
                n = max(d['pixels'], 1)
                depth_rows.append({'seed': seed, 'protocol': protocol, 'band': name, 'pixels': d['pixels'],
                                   'null_mse': d['null_sq'] / n, 'pre_mse': d['pre_sq'] / n,
                                   'pre_over_null': d['pre_sq'] / max(d['null_sq'], 1e-30),
                                   'gap_share': (d['pre_sq'] - d['null_sq']) / gap if gap else np.nan,
                                   'null_signed': d['null_signed'] / n, 'pre_signed': d['pre_signed'] / n})
            total = sum(spectrum[('pre', s)].sum() - spectrum[('null', s)].sum() for s in (True, False))
            for sampled in (True, False):
                for b in range(len(RADII) - 1):
                    difference = spectrum[('pre', sampled)][b] - spectrum[('null', sampled)][b]
                    spectrum_rows.append({'seed': seed, 'protocol': protocol, 'sampled': sampled,
                                          'radius': f'{RADII[b]:.2f}-{RADII[b + 1]:.2f}',
                                          'null_power': float(spectrum[('null', sampled)][b]),
                                          'pre_power': float(spectrum[('pre', sampled)][b]),
                                          'gap_share': float(difference / total)})
        print('seed', seed, 'done', flush=True)
    depth, spectrum, fits = pd.DataFrame(depth_rows), pd.DataFrame(spectrum_rows), pd.DataFrame(fit_rows)
    smooth = pd.DataFrame(smooth_rows).pivot_table(index=['seed', 'protocol', 'slice'], columns='method',
                                                   values=['psnr_raw', 'psnr_mean_removed', 'psnr_smooth_removed'])
    smooth_gap = pd.DataFrame({k: smooth[(f'psnr_{k}', 'pre')] - smooth[(f'psnr_{k}', 'null')]
                               for k in ('raw', 'mean_removed', 'smooth_removed')}).groupby(['protocol', 'seed']).mean()
    out = {'depth': depth_rows, 'spectrum': spectrum_rows,
           'smooth_gap': smooth_gap.reset_index().to_dict('records'),
           'fit_means': fits.groupby(['protocol', 'method', 'seed'])[['gain', 'offset', 'bias']].mean().reset_index().to_dict('records')}
    (RESULTS / 'output.json').write_text(json.dumps(out, indent=1) + '\n')
    pd.set_option('display.width', 220)
    print(depth.groupby(['protocol', 'band'], sort=False)[['pixels', 'null_mse', 'pre_mse', 'pre_over_null', 'gap_share',
                                                          'null_signed', 'pre_signed']].mean().round(5).to_string())
    print(spectrum.groupby(['protocol', 'sampled', 'radius'])[['gap_share']].mean().round(3).unstack('sampled').to_string())
    print(smooth_gap.round(3).to_string())
    print(fits.groupby(['protocol', 'method'])[['gain', 'offset', 'bias']].mean().round(4).to_string())


if __name__ == '__main__':
    main()
