"""Example slices per scanner: the lowest-, median- and highest-WM-SNR local volume of each model, its first middle
slice with the brain mask, and the tissue ROIs (CSF / deep WM / cortical ribbon) the census used.

    python reports/flair_dataset_census/render_examples.py
"""
import pathlib
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'scripts/data'))
import flair_image_census as census  # noqa: E402

MODEL_ORDER = ['Aera', 'Skyra', 'Prisma_fit', 'Biograph_mMR', 'TrioTim']
ROI_COLOURS = {'csf': (0.2, 0.4, 1.0), 'wm': (0.1, 0.8, 0.3), 'gm': (1.0, 0.6, 0.0)}


def example_slice(row):
    fname = census.ROOT / row.hpc_relpath
    dataset = census.FastMRIDataset(root=fname.parent, anatomy='brain', image_shape=[census.GRID] * 2,
                                    num_coils=int(row.coils), file_names=[fname.name], min_energy_fraction=0.2,
                                    readout_crop=True)
    slice_ids = [sid for _, sid in dataset.examples]
    middle_count = max(1, int(round(census.MIDDLE_FRACTION * len(slice_ids))))
    sid = slice_ids[(len(slice_ids) - middle_count) // 2 + middle_count // 2]
    stats = census.slice_stats(dataset, fname, sid)
    brain = census.brain_mask(stats['rss'], stats['support'])
    rois, _, _ = census.tissue_rois(stats['rss'], brain)
    return sid, stats, brain, rois


def main():
    strata = pd.read_csv(REPO / 'configs/datasets/fastmri_local_v1/flair_strata.csv')
    manifest = pd.read_csv(census.MANIFEST).set_index('file')
    local = strata[strata.snr_wm.notna()]
    fig, axes = plt.subplots(len(MODEL_ORDER), 6, figsize=(24, 4.2 * len(MODEL_ORDER)))
    for r, model in enumerate(MODEL_ORDER):
        sub = local[local.model == model].sort_values('snr_wm')
        picks = [sub.iloc[0], sub.iloc[len(sub) // 2], sub.iloc[-1]]
        for c, (label, pick) in enumerate(zip(['lowest', 'median', 'highest'], picks)):
            sid, stats, brain, rois = example_slice(manifest.loc[pick.file])
            image = stats['rss'] / np.percentile(stats['rss'][brain], 99)
            ax = axes[r, 2 * c]
            ax.imshow(image, cmap='gray', vmin=0, vmax=1.1)
            ax.contour(brain, colors='y', linewidths=0.6)
            ax.set_title(f'{model} {label} WM SNR {pick.snr_wm:.0f}\n{pick.coils} ch, {pick.readout} readout, '
                         f'{pick.slice_mm:g} mm, slice {sid}', fontsize=9)
            overlay = np.dstack([image.clip(0, 1)] * 3) * 0.6
            for name, colour in ROI_COLOURS.items():
                overlay[rois[name]] = colour
            ax = axes[r, 2 * c + 1]
            ax.imshow(overlay)
            ax.set_title(f'ROIs: CSF blue, WM green, cortex orange\ncortex/WM {pick.gm_over_wm:.2f}, '
                         f'CSF/WM {pick.csf_over_wm:.2f}', fontsize=9)
    for ax in axes.flat:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(HERE / 'figures/examples_by_scanner.png', dpi=70)


if __name__ == '__main__':
    main()
