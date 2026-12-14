"""Example slices per scanner for one contrast: the lowest-, median- and highest-SNR volume of each model, its central
middle slice, and the region the census measured (knee: the eroded metric mask; brain: the SynthStrip brain mask, plus
the CSF / GM / WM classes).

    python reports/contrast_dataset_census/render_examples.py --cls T2 --metrics results/T2_image_metrics.csv
    python render_examples.py --cls T1POST --metrics T1POST_image_metrics.csv --rows rows_T1POST.csv --root DATA --out FIG
"""
import argparse
import pathlib
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'scripts/data'))
import image_census as census  # noqa: E402

MODEL_ORDER = ['Avanto', 'Aera', 'Skyra', 'Prisma_fit', 'Biograph_mMR', 'TrioTim']
ROI_COLOURS = {'csf': (0.2, 0.4, 1.0), 'wm': (0.1, 0.8, 0.3), 'gm': (1.0, 0.6, 0.0)}


def example_slice(row, cls, root, sif):
    anatomy = census.anatomy_of(cls)
    fname = root / row.hpc_relpath
    dataset = census.FastMRIDataset(root=fname.parent, anatomy=anatomy, image_shape=[census.GRID] * 2,
                                    num_coils=int(row.coils), file_names=[fname.name], min_energy_fraction=0.2,
                                    readout_crop=True)
    slice_ids = [sid for _, sid in dataset.examples]
    middle_count = max(1, int(round(census.MIDDLE_FRACTION * len(slice_ids))))
    sid = slice_ids[(len(slice_ids) - middle_count) // 2 + middle_count // 2]
    if anatomy == 'knee':
        stats = census.slice_stats(dataset, fname, sid, anatomy)
        return sid, stats, census.object_mask(stats['support']), {}
    stats = {s: census.slice_stats(dataset, fname, s, anatomy) for s in slice_ids}
    brains, _ = census.brain_regions(stats, slice_ids, fname, sif)
    rois, _, _ = census.tissue_rois(stats[sid]['rss'], brains[sid], cls in census.BRIGHT_CSF_CLASSES)
    return sid, stats[sid], brains[sid], rois


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cls', required=True)
    parser.add_argument('--metrics', required=True)
    parser.add_argument('--rows', help='CSV with file, hpc_relpath, coils, model; default: the local manifest')
    parser.add_argument('--root')
    parser.add_argument('--sif', default=str(census.SYNTHSTRIP_SIF), help='SynthStrip apptainer image (brain)')
    parser.add_argument('--out', help='default: figures/examples_<cls>.png next to this script')
    args = parser.parse_args()
    anatomy = census.anatomy_of(args.cls)
    root = pathlib.Path(args.root) if args.root else census.LOCAL_ROOT / anatomy
    rows = (pd.read_csv(args.rows) if args.rows else pd.read_csv(census.MANIFEST)).set_index('file')
    metrics = pd.read_csv(args.metrics).merge(rows[['model', 'coils']], left_on='file', right_index=True)
    snr = 'snr_object_median' if anatomy == 'knee' else 'snr_wm'
    metrics = metrics[metrics[snr].notna()]
    models = [m for m in MODEL_ORDER if m in set(metrics.model)]
    fig, axes = plt.subplots(len(models), 6, figsize=(24, 4.2 * len(models)), squeeze=False)
    for r, model in enumerate(models):
        sub = metrics[metrics.model == model].sort_values(snr)
        picks = [sub.iloc[0], sub.iloc[len(sub) // 2], sub.iloc[-1]]
        for c, (label, pick) in enumerate(zip(['lowest', 'median', 'highest'], picks)):
            sid, stats, region, rois = example_slice(rows.loc[pick.file], args.cls, root, pathlib.Path(args.sif))
            image = stats['rss'] / np.percentile(stats['rss'][region], 99)
            ax = axes[r, 2 * c]
            ax.imshow(image, cmap='gray', vmin=0, vmax=1.1)
            ax.set_title(f'{args.cls} {model} {label} SNR {pick[snr]:.0f}\n{pick.coils} ch, slice {sid}, '
                         f'{pick.file[:-3]}', fontsize=8)
            overlay = np.dstack([image.clip(0, 1)] * 3) * 0.6
            for name, colour in ROI_COLOURS.items():
                if name in rois:
                    overlay[rois[name]] = colour
            ax = axes[r, 2 * c + 1]
            ax.imshow(overlay)
            ax.contour(region, colors='y', linewidths=0.6)
            ax.set_title('yellow: measured region' + ('' if not rois else
                         f'; CSF blue, WM green, GM orange\nGM/WM {pick.gm_over_wm:.2f}, CSF/WM {pick.csf_over_wm:.2f}'),
                         fontsize=8)
    for ax in axes.flat:
        ax.axis('off')
    fig.tight_layout()
    out = pathlib.Path(args.out) if args.out else HERE / f'figures/examples_{args.cls}.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=60)


if __name__ == '__main__':
    main()
