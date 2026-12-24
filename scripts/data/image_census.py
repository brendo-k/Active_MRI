"""Per-volume image statistics of fastMRI multicoil volumes on the grid the trainer sees (readout crop, 320x320, energy
filter 0.2, brain row flip), for any contrast: the FLAIR census (`flair_image_census.py`) generalised to brain T2 / T1
and knee PD / PDFS.

Shared with the FLAIR census (same definitions, same helpers):
- coil noise covariance Psi from air pixels >= AIR_MARGIN px outside the trainer's metric mask (a slice with fewer than
  MIN_AIR_PX air pixels, common on knee, uses Psi pooled over the volume's other slices; `psi_pooled_slices`); brain is
  cross-checked against a readout band just outside the cropped FOV (`band_over_air`); knee has no such band (the
  object and the anti-alias roll-off fill the whole oversampled readout), so its `band_over_air` is NaN
- linearised RSS SNR = |m| / sqrt(0.5 m^H Psi m / |m|^2); RSS noise floor correction sqrt(max(mean(RSS^2) - tr Psi, 0))
- reference noise ceiling: per slice 20 log10(slice max / RMS noise SD in the metric mask), averaged over slices

Segmentation-free, every contrast (`region_stats`, columns object_*): median pixel SNR and the spread (q90 / q10) of the
N4-corrected, floor-corrected intensity over one region per middle slice: knee = the metric mask less a 3 px rim
(`object_mask`); brain = the SynthStrip brain mask (`brain_masks`, run on the trainer-grid RSS volume), less a
BRAIN_EDGE_PX rim. The FLAIR census's intensity brain extraction keeps the scalp on T2 / T1 TSE, hence SynthStrip.
Tissue classes, brain (`tissue_rois`): CSF / GM / WM as 3-class Otsu intensity classes of the N4-corrected image inside
the brain mask (T2: WM < GM < CSF; T1: CSF < GM < WM).

    python scripts/data/image_census.py --cls T2 --out reports/dataset_census/T2/image_metrics.csv
    python scripts/data/image_census.py --cls PD --out ... --rows rows.csv --root /path/to/fastmri/knee/data
"""
import argparse
import multiprocessing as mp
import pathlib
import re
import subprocess
import tempfile

import h5py
import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from scipy import ndimage

import _path  # noqa: F401
from activemri.datasets.fastmri_data import FastMRIDataset
from activemri.utils.metric_mask import metric_support_mask
from flair_image_census import (AIR_MARGIN, CSF_SMOOTH_PX, GRID, LESION_QUANTILE, MIDDLE_FRACTION, coil_images,
                                floor_corrected, n4_corrected)

REPO = pathlib.Path(__file__).resolve().parents[2]
MANIFEST = REPO / 'configs/datasets/fastmri_local_v1/manifest.csv'
LOCAL_ROOT = pathlib.Path('/export/scratch/bkadota/fastmri_raw')
BRAIN_BAND = (0.20, 0.25)
MIN_AIR_PX = 2000
BRAIN_EDGE_PX = 2
SYNTHSTRIP_SIF = pathlib.Path('/export/scratch/bkadota/tools/synthstrip/synthstrip.sif')
SYNTHSTRIP_THREADS = 4
KNEE_EDGE_PX = 3
KNEE_CLASSES = ('PD', 'PDFS')
BRIGHT_CSF_CLASSES = ('T2',)
T1_BRIGHT_TAIL = 0.02
MIN_OBJECT_PX = 500


def anatomy_of(cls):
    return 'knee' if cls in KNEE_CLASSES else 'brain'


def manifest_rows(cls, root):
    manifest = pd.read_csv(MANIFEST)
    rows = manifest[manifest.protocol == cls]
    return rows[rows.apply(lambda r: (root / r.hpc_relpath).exists(), axis=1)]


def band_noise_power(raw_kspace, acquired_columns, band):
    """Mean per-coil noise power in readout rows `band` (fractions of the readout from either edge), grid scale."""
    readout = raw_kspace.shape[-2]
    hybrid = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(raw_kspace, axes=-2), axis=-2, norm='ortho'), axes=-2)
    lo, hi = (int(round(f * readout)) for f in band)
    rows = np.r_[lo:max(hi, lo + 1), readout - max(hi, lo + 1):readout - lo]
    return float(np.median((np.abs(hybrid[:, rows][:, :, acquired_columns]) ** 2).mean(axis=0)))


def slice_stats(dataset, fname, slice_id, anatomy, pooled_psi=None):
    kspace, _, _ = dataset.slice_kspace(fname, slice_id)
    images = coil_images(kspace)
    rss = images.abs().pow(2).sum(0).sqrt()
    acquired = kspace.abs().sum(0) > 0
    support = metric_support_mask(kspace[None], [anatomy])[0, 0] > 0
    near_object = F.max_pool2d(support[None, None].float(), 2 * AIR_MARGIN + 1, 1, AIR_MARGIN)[0, 0] > 0
    air = images[:, ~near_object]
    own_psi = (air @ air.conj().T / max(air.shape[1], 1)).numpy()
    psi = own_psi if pooled_psi is None else pooled_psi

    if anatomy == 'knee':
        band = np.nan
    else:
        with h5py.File(fname, 'r') as data:
            raw = data['kspace'][slice_id]
        band = band_noise_power(raw, np.abs(raw).sum(axis=(0, 1)) > 0, BRAIN_BAND) * acquired.sum().item() / GRID ** 2

    coil = images.numpy().reshape(images.shape[0], -1)
    noise_var = 0.5 * np.einsum('cp,cd,dp->p', coil.conj(), psi, coil).real / np.maximum(rss.numpy().ravel() ** 2, 1e-30)
    noise_sd = np.sqrt(noise_var).reshape(rss.shape)
    centre = slice(GRID // 2 - 5, GRID // 2 + 5)
    low = torch.zeros_like(kspace)
    low[..., centre, centre] = kspace[..., centre, centre]
    norm_factor = coil_images(low).abs().pow(2).sum(0).sqrt().max().item()
    diag = np.sqrt(np.real(np.diag(psi)))
    coherence = np.abs(psi) / np.maximum(np.outer(diag, diag), 1e-30)
    off_diagonal = ~np.eye(len(diag), dtype=bool)
    trace_psi = float(np.real(np.trace(psi)))
    return dict(rss=rss.numpy(), noise_sd=noise_sd, support=support.numpy(), trace_psi=trace_psi,
                air_px=int(air.shape[1]), own_psi=own_psi, band_over_air=band / max(trace_psi / len(diag), 1e-30),
                noise_coherence=float(coherence[off_diagonal].mean()) if off_diagonal.any() else 0.0,
                norm_factor=norm_factor, acquired_fraction=acquired.float().mean().item())


def otsu_thresholds(values, count):
    """`count` Otsu thresholds (count + 1 classes) of a 1-D array, ascending."""
    threshold = sitk.OtsuMultipleThresholdsImageFilter()
    threshold.SetNumberOfThresholds(count)
    threshold.Execute(sitk.GetImageFromArray(values[None].astype(np.float32)))
    return sorted(threshold.GetThresholds())


def tissue_rois(image, brain, bright_csf):
    """Boolean (CSF, WM, GM) ROIs of one slice and the N4 bias field (image / corrected). N4 runs inside the brain mask,
    then 3 Otsu classes of the smoothed log intensity (T2: WM < GM < CSF; T1: CSF < GM < WM), each eroded by 1 px
    against partial volume; WM loses its LESION_QUANTILE tail away from GM (T2: brightest; T1: darkest).
    T1 only: the brightest T1_BRIGHT_TAIL of the brain (vessels, sinus, enhancement) is left out of the Otsu fit and of
    WM; otherwise it takes the top class and WM is labelled GM (seen on Aera AXT1). On T2 the bright tail is CSF."""
    corrected = n4_corrected(image, brain)
    log_image = ndimage.gaussian_filter(np.log(np.maximum(corrected, 1e-12)), CSF_SMOOTH_PX)
    values = log_image[brain]
    cap = np.inf if bright_csf else np.quantile(values, 1 - T1_BRIGHT_TAIL)
    low, high = otsu_thresholds(values[values <= cap], 2)
    dark, middle = brain & (log_image < low), brain & (log_image >= low) & (log_image < high)
    bright = brain & (log_image >= high) & (log_image <= cap)
    classes = dict(wm=dark, gm=middle, csf=bright) if bright_csf else dict(csf=dark, gm=middle, wm=bright)
    rois = {name: ndimage.binary_erosion(roi) for name, roi in classes.items()}
    if rois['wm'].any():
        values = corrected[rois['wm']]
        rois['wm'] &= ((corrected <= np.quantile(values, LESION_QUANTILE)) if bright_csf
                       else (corrected >= np.quantile(values, 1 - LESION_QUANTILE)))
    field = image / np.maximum(corrected, 1e-30)
    return rois, float(classes['csf'].sum() / brain.sum()), field


def voxel_size_mm(fname):
    """(readout, phase, slice) voxel size of the trainer grid: the readout crop and the k-space crop keep the sample
    spacing, so pixels keep the encoded FOV / matrix; slice = the recon slice thickness (gaps are not in the header)."""
    with h5py.File(fname, 'r') as data:
        header, shape = data['ismrmrd_header'][()].decode(), data['kspace'].shape
    encoded = re.search(r'<encodedSpace>.*?<fieldOfView_mm>\s*<x>([\d.]+)</x>\s*<y>([\d.]+)</y>', header, re.S)
    thickness = re.search(r'<reconSpace>.*?<fieldOfView_mm>.*?<z>([\d.]+)</z>', header, re.S)
    return float(encoded.group(1)) / shape[-2], float(encoded.group(2)) / shape[-1], float(thickness.group(1))


def synthstrip(volume, voxel, sif, reverse_slices):
    """SynthStrip brain mask (slices, H, W) of an RSS volume (slices, H, W). Axes go to NIfTI as rows -> anterior to
    posterior, columns -> patient right to left (radiological), slices -> inferior to superior unless reversed."""
    with tempfile.TemporaryDirectory(dir=sif.resolve().parent) as tmp:
        data = np.transpose(volume[::-1] if reverse_slices else volume, (2, 1, 0)).astype(np.float32)
        nib.save(nib.Nifti1Image(data, np.diag([-voxel[1], -voxel[0], voxel[2], 1.0])), f'{tmp}/image.nii.gz')
        run = subprocess.run(['apptainer', 'exec', '-B', tmp, str(sif.resolve()), 'mri_synthstrip', '-i',
                              f'{tmp}/image.nii.gz', '-m', f'{tmp}/mask.nii.gz', '-t', str(SYNTHSTRIP_THREADS)],
                             capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(f'SynthStrip failed ({run.returncode}): {run.stderr[-2000:]}')
        mask = np.transpose(np.asarray(nib.load(f'{tmp}/mask.nii.gz').dataobj) > 0, (2, 1, 0))
    return mask[::-1] if reverse_slices else mask


def brain_masks(volume, voxel, sif):
    """SynthStrip in both slice orders (the files do not record which end is superior); the wrong order gives about
    half the brain volume (1.7-2.2x smaller on a pilot of 5 scanners), so the larger mask wins. Returns the mask and
    the larger / smaller volume ratio (near 1 = the order was ambiguous)."""
    ascending, descending = (synthstrip(volume, voxel, sif, reverse) for reverse in (False, True))
    big, small = sorted((ascending, descending), key=lambda m: m.sum(), reverse=True)
    return big, dict(brain_slices_reversed=big is descending, brain_order_ratio=float(big.sum() / max(small.sum(), 1)))


def brain_regions(stats, slice_ids, fname, sif):
    """{slice id: SynthStrip brain mask less a BRAIN_EDGE_PX rim, within the metric mask}, and the order diagnostics."""
    volume = np.stack([stats[sid]['rss'] for sid in slice_ids])
    masks, order = brain_masks(volume, voxel_size_mm(fname), sif)
    regions = {sid: ndimage.binary_erosion(mask, iterations=BRAIN_EDGE_PX) & stats[sid]['support']
               for sid, mask in zip(slice_ids, masks)}
    return regions, order


def object_mask(support):
    """The trainer's metric mask less a KNEE_EDGE_PX rim: on PDFS fat-suppressed marrow sits near the air level, so no
    intensity threshold separates the knee from air, while the metric mask already follows the leg."""
    return ndimage.binary_erosion(support, iterations=KNEE_EDGE_PX)


def floor_corrected_values(values, trace_psi):
    return np.sqrt(np.maximum(values ** 2 - trace_psi, 0.0))


def brain_tissue(stats, middle, brains, trace_psi, band_over_air, bright_csf):
    pooled = {name: {tissue: [] for tissue in ('csf', 'wm', 'gm')} for name in ('rss', 'noise_sd', 'field')}
    csf_fractions = []
    for sid in middle:
        s = stats[sid]
        if brains[sid].sum() < MIN_OBJECT_PX:
            continue
        rois, csf_fraction, field = tissue_rois(s['rss'], brains[sid], bright_csf)
        csf_fractions.append(csf_fraction)
        for name, roi in rois.items():
            pooled['rss'][name].append(s['rss'][roi])
            pooled['noise_sd'][name].append(s['noise_sd'][roi])
            pooled['field'][name].append(field[roi])
    tissue = {'csf_fraction_brain': float(np.mean(csf_fractions)) if csf_fractions else np.nan,
              'tissue_slices': len(csf_fractions)}
    for name in ('csf', 'wm', 'gm'):
        rss, noise, field = (np.concatenate(pooled[k][name]) if pooled[k][name] else np.zeros(0)
                             for k in ('rss', 'noise_sd', 'field'))
        tissue[f'{name}_px'] = int(rss.size)
        tissue[f'{name}_signal'] = floor_corrected(rss, trace_psi) if rss.size else np.nan
        tissue[f'{name}_signal_band_psi'] = floor_corrected(rss, trace_psi * band_over_air) if rss.size else np.nan
        tissue[f'{name}_signal_n4'] = tissue[f'{name}_signal'] / field.mean() if rss.size else np.nan
        tissue[f'{name}_rss_mean'] = float(rss.mean()) if rss.size else np.nan
        tissue[f'{name}_noise_sd'] = float(np.median(noise)) if noise.size else np.nan
    t = tissue
    wm_sd = t['wm_noise_sd']
    return dict(
        snr_wm=t['wm_signal'] / wm_sd,
        snr_gm=t['gm_signal'] / t['gm_noise_sd'],
        cnr_gm_wm=(t['gm_signal'] - t['wm_signal']) / wm_sd,
        gm_over_wm=t['gm_signal'] / t['wm_signal'],
        csf_over_wm=t['csf_signal'] / t['wm_signal'],
        csf_over_wm_uncorrected=t['csf_rss_mean'] / t['wm_rss_mean'],
        gm_over_wm_n4=t['gm_signal_n4'] / t['wm_signal_n4'],
        csf_over_wm_n4=t['csf_signal_n4'] / t['wm_signal_n4'],
        csf_over_wm_band_psi=t['csf_signal_band_psi'] / t['wm_signal_band_psi'],
        csf_floor_over_wm=float(np.sqrt(trace_psi)) / t['wm_signal'],
        reference_signal=t['wm_signal'],
        **tissue,
    )


def region_stats(stats, middle, trace_psi, regions):
    """Segmentation-free statistics of one region per middle slice ({slice id: mask}; knee: the eroded metric mask;
    brain: the brain mask): N4 inside it, then the floor-corrected, bias-corrected intensity quantiles and the median pixel SNR."""
    values, noise, fills = [], [], []
    for sid in middle:
        s = stats[sid]
        knee = regions[sid]
        if knee.sum() < MIN_OBJECT_PX:
            continue
        corrected = n4_corrected(s['rss'], knee)
        field = s['rss'] / np.maximum(corrected, 1e-30)
        values.append(floor_corrected_values(s['rss'][knee], trace_psi) / field[knee])
        noise.append(s['noise_sd'][knee] / field[knee])
        fills.append(knee.sum() / s['support'].sum())
    if not values:
        return dict(object_px=0)
    values, noise = np.concatenate(values), np.concatenate(noise)
    snr = values / np.maximum(noise, 1e-30)
    q10, q50, q90 = np.quantile(values, [0.1, 0.5, 0.9])
    return dict(
        object_px=int(values.size),
        object_over_support=float(np.median(fills)),
        object_signal_median=float(q50),
        object_q90_over_q10=float(q90 / max(q10, 1e-30)),
        object_q90_over_q50=float(q90 / max(q50, 1e-30)),
        snr_object_median=float(np.median(snr)),
        snr_object_q90=float(np.quantile(snr, 0.9)),
        snr_object_q99=float(np.quantile(snr, 0.99)),
        reference_signal=float(q50),
    )


def volume_stats(job):
    torch.set_num_threads(1)
    row, cls, root = pd.Series(job['row']), job['cls'], pathlib.Path(job['root'])
    anatomy = anatomy_of(cls)
    fname = root / row.hpc_relpath
    dataset = FastMRIDataset(root=fname.parent, anatomy=anatomy, image_shape=[GRID, GRID], num_coils=int(row.coils),
                             file_names=[fname.name], min_energy_fraction=0.2, readout_crop=True)
    slice_ids = [sid for _, sid in dataset.examples]
    stats = {sid: slice_stats(dataset, fname, sid, anatomy) for sid in slice_ids}
    short = [sid for sid in slice_ids if stats[sid]['air_px'] < MIN_AIR_PX]
    weights = {sid: stats[sid]['air_px'] for sid in slice_ids if sid not in short}
    if short and weights:
        pooled = sum(w * stats[sid]['own_psi'] for sid, w in weights.items()) / sum(weights.values())
        stats.update({sid: slice_stats(dataset, fname, sid, anatomy, pooled_psi=pooled) for sid in short})
    middle_count = max(1, int(round(MIDDLE_FRACTION * len(slice_ids))))
    start = (len(slice_ids) - middle_count) // 2
    middle = slice_ids[start:start + middle_count]
    trace_psi = float(np.mean([stats[sid]['trace_psi'] for sid in middle]))
    band_over_air = float(np.median([stats[sid]['band_over_air'] for sid in slice_ids])) if anatomy == 'brain' else np.nan

    if anatomy == 'knee':
        tissue = region_stats(stats, middle, trace_psi, {sid: object_mask(stats[sid]['support']) for sid in middle})
    else:
        brains, order = brain_regions(stats, slice_ids, fname, pathlib.Path(job['sif']))
        tissue = {**region_stats(stats, middle, trace_psi, brains), **order,
                  **brain_tissue(stats, middle, brains, trace_psi, band_over_air, cls in BRIGHT_CSF_CLASSES)}

    support_snr = [np.median((stats[sid]['rss'] / np.maximum(stats[sid]['noise_sd'], 1e-30))[stats[sid]['support']])
                   for sid in slice_ids]
    ceilings = [20 * np.log10(stats[sid]['rss'].max() / np.sqrt(np.mean(stats[sid]['noise_sd'][stats[sid]['support']] ** 2)))
                for sid in slice_ids]
    reference = tissue.get('reference_signal', np.nan)
    return dict(
        file=row.file,
        cls=cls,
        slices_used=len(slice_ids),
        middle_slices=len(middle),
        acquired_fraction=float(np.mean([stats[sid]['acquired_fraction'] for sid in slice_ids])),
        air_px_min=int(min(stats[sid]['air_px'] for sid in slice_ids)),
        psi_pooled_slices=len(short),
        psi_unavailable=not weights,
        noise_sd_per_coil=float(np.sqrt(trace_psi / int(row.coils) / 2)),
        noise_coherence=float(np.mean([stats[sid]['noise_coherence'] for sid in slice_ids])),
        band_over_air=band_over_air,
        snr_support_median=float(np.median(support_snr)),
        reference_signal_normalised=reference / np.mean([stats[sid]['norm_factor'] for sid in middle]),
        peak_over_norm=float(np.median([stats[sid]['rss'].max() / stats[sid]['norm_factor'] for sid in slice_ids])),
        reference_psnr_ceiling_db=float(np.mean(ceilings)),
        **tissue,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cls', required=True, choices=['T2', 'PD', 'PDFS', 'T1', 'T1PRE', 'T1POST'])
    parser.add_argument('--out', required=True)
    parser.add_argument('--rows', help='CSV with file, hpc_relpath, coils (and strata columns); default: the local manifest')
    parser.add_argument('--root', help='folder hpc_relpath is relative to; default: local fastmri_raw/<anatomy>')
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--sif', default=str(SYNTHSTRIP_SIF), help='SynthStrip apptainer image (brain)')
    parser.add_argument('--limit', type=int, default=None, help='volumes per scanner model (pilot)')
    parser.add_argument('--shard', default='0/1', help='i/n: process every n-th row starting at i (job arrays)')
    args = parser.parse_args()
    root = pathlib.Path(args.root) if args.root else LOCAL_ROOT / anatomy_of(args.cls)
    rows = pd.read_csv(args.rows) if args.rows else manifest_rows(args.cls, root)
    if args.limit:
        rows = rows.groupby('model').head(args.limit)
    index, count = map(int, args.shard.split('/'))
    rows = rows.iloc[index::count]
    jobs = [dict(row=r.to_dict(), cls=args.cls, root=str(root), sif=args.sif) for _, r in rows.iterrows()]
    results = []
    with mp.get_context('forkserver').Pool(args.workers) as pool:
        for i, result in enumerate(pool.imap_unordered(volume_stats, jobs)):
            results.append(result)
            print(f'{i + 1}/{len(jobs)} {result["file"]}', flush=True)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).sort_values('file').to_csv(out, index=False)
    print(f'wrote {len(results)} volumes to {out}')


if __name__ == '__main__':
    main()
