"""How much do the heads in the FLAIR data vary in in-plane orientation? Is D4 (90° turns, flips) or a small rotation
(the original SeqMRI's uniform ±15°) the closer model of it?

For every central slice (the middle half of each volume) of the local FLAIR volumes, the training loader's target
image (320 x 320, the orientation the networks see) gives:
- head mask: the slice smoothed (Gaussian, sigma 3 px), thresholded by Otsu's method, holes filled, largest component;
  a slice whose mask covers more than 70% of the grid is left out (noise-dominated);
- principal-axis angle: the head mask's long axis, in degrees from the image's vertical axis (positive =
  counter-clockwise), with its elongation (long / short axis standard deviation);
- midline angle: the rotation in [-90°, 90°) that makes the smoothed, masked image most mirror-symmetric left-right
  (2° steps, then 0.25° steps within ±2° of the best), a second estimate that does not rely on the head's outline;
  ±90° means the midline runs horizontally;
- centroid offset of the head mask from the grid centre, in pixels.

A volume's angle is the median over its central slices. Writes <out>/head_orientation.{json,txt,png}.

    python scripts/diagnostics/head_orientation.py --out <folder>
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from activemri.datasets.fastmri_data import FastMRIDataset  # noqa: E402

MANIFEST = Path(__file__).resolve().parents[2] / 'configs/datasets/fastmri_local_v1/manifest.csv'
ROOT = Path('/export/scratch/bkadota/fastmri_raw/brain')
COARSE_ANGLES = np.arange(-90, 90, 2.0)


MAX_MASK_FRACTION = 0.7


def otsu_threshold(values, bins=256):
    counts, edges = np.histogram(values, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    weight = np.cumsum(counts)
    mean = np.cumsum(counts * centres)
    between = (mean[-1] * weight / weight[-1] - mean) ** 2 / np.maximum(weight * (weight[-1] - weight), 1)
    return centres[int(np.argmax(between))]


def head_mask(image):
    smooth = ndimage.gaussian_filter(image, 3)
    mask = smooth > otsu_threshold(smooth.ravel())
    mask = ndimage.binary_fill_holes(ndimage.binary_opening(mask, iterations=2))
    labels, count = ndimage.label(mask)
    if not count:
        return mask
    return labels == (np.argmax(np.bincount(labels.ravel())[1:]) + 1)


def principal_axis(mask):
    rows, cols = np.nonzero(mask)
    y, x = rows - rows.mean(), cols - cols.mean()
    covariance = np.cov(np.stack([x, -y]))  # x right, y up
    values, vectors = np.linalg.eigh(covariance)
    long_axis = vectors[:, 1]
    angle = np.degrees(np.arctan2(-long_axis[0], long_axis[1]))  # from vertical, counter-clockwise positive
    angle = (angle + 90) % 180 - 90
    return float(angle), float(np.sqrt(values[1] / values[0])), (float(rows.mean() - 159.5), float(cols.mean() - 159.5))


def midline_angle(image, mask):
    rows, cols = np.nonzero(mask)
    centre = np.array([rows.mean(), cols.mean()])
    shift = np.array(image.shape) / 2 - centre
    centred = ndimage.shift(ndimage.gaussian_filter(image, 2) * mask, shift, order=1)
    def symmetry(angle):
        turned = ndimage.rotate(centred, -angle, reshape=False, order=1)
        return np.corrcoef(turned.ravel(), turned[:, ::-1].ravel())[0, 1]

    coarse = COARSE_ANGLES[int(np.argmax([symmetry(angle) for angle in COARSE_ANGLES]))]
    fine = np.arange(coarse - 2, coarse + 2.01, 0.25)
    scores = [symmetry(angle) for angle in fine]
    best = (fine[int(np.argmax(scores))] + 90) % 180 - 90
    return float(best), float(np.max(scores))


def circular_median_deg(angles):
    """Median of line orientations (period 180°): unwrap around the circular mean first."""
    doubled = np.radians(np.asarray(angles) * 2)
    centre = np.degrees(np.angle(np.exp(1j * doubled).mean())) / 2
    unwrapped = (np.asarray(angles) - centre + 90) % 180 - 90 + centre
    return float((np.median(unwrapped) + 90) % 180 - 90)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = [row for row in csv.DictReader(open(MANIFEST))
            if row['cls'] == 'FLAIR' and os.path.exists(ROOT / row['hpc_relpath'])]
    volumes = []
    for row in rows:
        path = ROOT / row['hpc_relpath']
        data = FastMRIDataset(path.parent, 'brain', [320, 320], num_coils=int(row['coils']), min_energy_fraction=0,
                              file_names=[path.name], readout_crop=True)
        n = len(data)
        slices = []
        central = n - 2 * (n // 4)
        for index in range(n // 4, n - n // 4):
            image = data[index]['target'].numpy().squeeze()
            mask = head_mask(image)
            if mask.mean() > MAX_MASK_FRACTION:
                continue
            axis, elongation, offset = principal_axis(mask)
            midline, symmetry = midline_angle(image, mask)
            slices.append({'slice': index, 'axis_deg': axis, 'elongation': elongation, 'midline_deg': midline,
                           'symmetry': symmetry, 'centroid_offset_px': offset})
        if len(slices) < max(2, central // 2):
            print(f"{row['file']:42s} {row['split']:5s} left out: {len(slices)} of {central} central slices usable")
            continue
        volumes.append({'file': row['file'], 'split': row['split'], 'field': row['field'], 'model': row['model'],
                        'axis_deg': float(np.median([s['axis_deg'] for s in slices])),
                        'midline_deg': circular_median_deg([s['midline_deg'] for s in slices]),
                        'elongation': float(np.median([s['elongation'] for s in slices])),
                        'slices': slices})
        print(f"{row['file']:42s} {row['split']:5s} axis {volumes[-1]['axis_deg']:+6.1f}  "
              f"midline {volumes[-1]['midline_deg']:+6.1f}  elongation {volumes[-1]['elongation']:.2f}", flush=True)

    axis = np.array([v['axis_deg'] for v in volumes])
    midline = np.array([v['midline_deg'] for v in volumes])
    slice_midline = np.array([s['midline_deg'] for v in volumes for s in v['slices']])
    within = np.array([np.std([s['midline_deg'] for s in v['slices']]) for v in volumes])
    summary = {
        'n_volumes': len(volumes), 'n_volumes_local': len(rows), 'n_slices': int(len(slice_midline)),
        'volume_midline_deg': {'median': float(np.median(midline)), 'sd': float(np.std(midline)),
                               'p5_p95': np.percentile(midline, [5, 95]).tolist(),
                               'min_max': [float(midline.min()), float(midline.max())],
                               'fraction_abs_above_5': float(np.mean(np.abs(midline) > 5)),
                               'fraction_abs_above_10': float(np.mean(np.abs(midline) > 10)),
                               'fraction_abs_above_15': float(np.mean(np.abs(midline) > 15)),
                               'fraction_abs_above_45': float(np.mean(np.abs(midline) > 45)),
                               'volumes_abs_above_15': sorted((v['file'], v['midline_deg']) for v in volumes
                                                              if abs(v['midline_deg']) > 15)},
        'volume_axis_deg': {'median': float(np.median(axis)), 'sd': float(np.std(axis)),
                            'p5_p95': np.percentile(axis, [5, 95]).tolist(),
                            'min_max': [float(axis.min()), float(axis.max())]},
        'axis_vs_midline_correlation': float(np.corrcoef(axis, midline)[0, 1]),
        'within_volume_midline_sd_deg_median': float(np.median(within)),
        'elongation_median': float(np.median([v['elongation'] for v in volumes])),
        'long_axis_horizontal_volumes': int(np.sum(np.abs(axis) > 45)),
    }
    (out / 'head_orientation.json').write_text(json.dumps({'summary': summary, 'volumes': volumes}, indent=2) + '\n')
    lines = [json.dumps(summary, indent=2)]
    (out / 'head_orientation.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    bins = np.arange(-90, 91, 2)
    left.hist(midline, bins=bins, color='#2a78d6', alpha=0.8, label='per volume (median of central slices)')
    left.axvspan(-15, 15, color='#999999', alpha=0.15, label="original SeqMRI's ±15° range")
    left.set_xlabel('head rotation from upright, degrees (midline estimate, counter-clockwise +)')
    left.set_ylabel('volumes')
    left.legend(fontsize=8)
    left.set_title(f'{len(volumes)} local FLAIR volumes')
    right.scatter(midline, axis, s=10, color='#2a78d6')
    right.plot([-30, 30], [-30, 30], color='#999999', lw=0.8)
    right.set_xlabel('midline estimate, degrees')
    right.set_ylabel('principal-axis estimate, degrees')
    right.set_title(f'two estimates agree? r = {summary["axis_vs_midline_correlation"]:.2f}')
    figure.tight_layout()
    figure.savefig(out / 'head_orientation.png', dpi=100)


if __name__ == '__main__':
    main()
