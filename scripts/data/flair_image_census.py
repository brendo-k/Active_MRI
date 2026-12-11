"""Per-volume image statistics of the local FLAIR volumes, on the grid the trainer sees (readout crop, 320x320, energy filter).

For every slice the loader keeps:
- reference noise ceiling: per slice 20 log10(slice max / RMS noise SD in the metric mask), the PSNR the noisy
  reference alone costs with the trainer's data range (slice max), averaged over slices like the scorer
- coil noise covariance Psi from air pixels (>= AIR_MARGIN px outside the trainer's metric mask) of the coil images;
  cross-checked against the readout band just outside the cropped FOV (`band_over_air`, ~0.95 expected: filter roll-off)
- SNR map of the RSS image, linearised: SNR = |m| / sqrt(0.5 m^H Psi m / |m|^2)
- tissue ROIs in the middle slices: brain extraction (`brain_mask`, drops skull and scalp), N4 bias correction, then
  CSF / cortical-ribbon GM / deep WM (`tissue_rois`)
- tissue intensities corrected for the RSS noise floor: sqrt(max(mean(RSS^2) - tr Psi, 0))

    python scripts/data/flair_image_census.py --out reports/flair_dataset_census/image_metrics.csv --workers 24
"""
import argparse
import multiprocessing as mp
import pathlib

import h5py
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from scipy import ndimage

import _path  # noqa: F401
from activemri.datasets.fastmri_data import FastMRIDataset
from activemri.utils.metric_mask import metric_support_mask

REPO = pathlib.Path(__file__).resolve().parents[2]
MANIFEST = REPO / 'configs/datasets/fastmri_local_v1/manifest.csv'
ROOT = pathlib.Path('/export/scratch/bkadota/fastmri_raw/brain')
GRID = 320
AIR_MARGIN = 20
SEVER_PX = 5
CLOSE_PX = 4
EDGE_PX = 2
MIDDLE_FRACTION = 0.5
CSF_RATIO = 2.0
CSF_CORE_RATIO = 3.0
RIBBON_PX = (1, 5)
DEEP_PX = 20
CSF_MARGIN_PX = 3
LESION_QUANTILE = 0.95
CSF_SMOOTH_PX = 1.5
HEMISPHERE_FLAG = 0.6
MIN_SOLIDITY = 0.7
MIN_HEMISPHERE_SHARE = 0.3
BAND = (0.20, 0.25)


def local_flair_rows():
    manifest = pd.read_csv(MANIFEST)
    flair = manifest[manifest.cls == 'FLAIR']
    return flair[flair.apply(lambda r: (ROOT / r.hpc_relpath).exists(), axis=1)]


def coil_images(kspace):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(kspace, dim=(-2, -1)), norm='ortho'), dim=(-2, -1))


def band_noise_power(raw_kspace, acquired_columns):
    """Mean per-coil noise power in the readout band just outside the cropped FOV, scaled to the grid image."""
    readout = raw_kspace.shape[-2]
    hybrid = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(raw_kspace, axes=-2), axis=-2, norm='ortho'), axes=-2)
    lo, hi = (int(f * readout) for f in BAND)
    rows = np.r_[lo:hi, readout - hi:readout - lo]
    return float(np.median((np.abs(hybrid[:, rows][:, :, acquired_columns]) ** 2).mean(axis=0)))


def tissue_rois(image, brain):
    """Boolean (CSF, WM, GM) ROIs of one slice and the N4 bias field (image / corrected). Intensity-only GM/WM mixtures
    fail on FLAIR (the histogram is not bimodal), so GM and WM are geometric: CSF is nulled (smoothed N4-corrected
    intensity below half the brain median; core below a third, eroded by 1 px, so the noisy image does not select its
    own low-noise pixels); GM is the cortical ribbon RIBBON_PX deep from the brain edge minus CSF; WM is tissue at least
    DEEP_PX from the edge and CSF_MARGIN_PX from CSF, minus its brightest LESION_QUANTILE (lesions)."""
    corrected = n4_corrected(image, brain)
    log_image = ndimage.gaussian_filter(np.log(np.maximum(corrected, 1e-12)), CSF_SMOOTH_PX)
    median = np.median(log_image[brain])
    csf = brain & (log_image < median - np.log(CSF_RATIO))
    csf_core = ndimage.binary_erosion(brain & (log_image < median - np.log(CSF_CORE_RATIO)))
    depth = ndimage.distance_transform_edt(brain)
    near_csf = ndimage.binary_dilation(csf, iterations=CSF_MARGIN_PX)
    gm = brain & ~csf & (depth >= RIBBON_PX[0]) & (depth <= RIBBON_PX[1])
    deep = brain & ~near_csf & (depth >= DEEP_PX)
    wm = deep & (corrected <= np.quantile(corrected[deep], LESION_QUANTILE)) if deep.any() else deep
    field = image / np.maximum(corrected, 1e-30)
    return dict(csf=csf_core, wm=wm, gm=gm), float(csf.sum() / brain.sum()), field


def hemisphere_balance(brain):
    """Smaller over larger brain area left and right of the brain's centre column; low values flag a one-sided mask."""
    columns = np.nonzero(brain.any(axis=0))[0]
    middle = (columns.min() + columns.max()) // 2
    left, right = brain[:, :middle].sum(), brain[:, middle:].sum()
    return float(min(left, right) / max(left, right, 1))


def brain_mask(image, support):
    """Bright tissue inside the head (Otsu on smoothed log intensity), cut from the scalp by an erosion, the solid
    (not ring-shaped) components at least MIN_HEMISPHERE_SHARE of the largest (both hemispheres when the falx splits them), dilated back, closed and hole-filled so ventricles and sulcal CSF are kept; skull and scalp are not."""
    smooth = ndimage.gaussian_filter(np.log(np.maximum(image, 1e-12)), 1.5)
    values = smooth[support]
    threshold = sitk.OtsuThresholdImageFilter()
    threshold.Execute(sitk.GetImageFromArray(values[None].astype(np.float32)))
    bright = (smooth > threshold.GetThreshold()) & support
    core = ndimage.binary_erosion(bright, iterations=SEVER_PX)
    labels, count = ndimage.label(core)
    if count == 0:
        return np.zeros_like(support)
    ids = np.arange(1, count + 1)
    sizes = ndimage.sum(core, labels, ids)
    filled = np.array([ndimage.binary_fill_holes(labels == i).sum() for i in ids])
    solid = sizes / np.maximum(filled, 1) > MIN_SOLIDITY
    if not solid.any():
        return np.zeros_like(support)
    keep = ids[solid & (sizes >= MIN_HEMISPHERE_SHARE * sizes[solid].max())]
    brain = ndimage.binary_dilation(np.isin(labels, keep), iterations=SEVER_PX) & bright
    brain = ndimage.binary_closing(brain, structure=np.ones((3, 3)), iterations=CLOSE_PX)
    brain = ndimage.binary_fill_holes(brain)
    return ndimage.binary_erosion(brain, iterations=EDGE_PX) & support


def n4_corrected(image, mask):
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50, 50, 30])
    corrected = corrector.Execute(sitk.GetImageFromArray(image.astype(np.float32)),
                                  sitk.GetImageFromArray(mask.astype(np.uint8)))
    return sitk.GetArrayFromImage(corrected)


def slice_stats(dataset, fname, slice_id):
    kspace, _, _ = dataset.slice_kspace(fname, slice_id)
    images = coil_images(kspace)
    rss = images.abs().pow(2).sum(0).sqrt()
    acquired = kspace.abs().sum(0) > 0
    support = metric_support_mask(kspace[None], ['brain'])[0, 0] > 0
    near_head = F.max_pool2d(support[None, None].float(), 2 * AIR_MARGIN + 1, 1, AIR_MARGIN)[0, 0] > 0
    air = images[:, ~near_head]
    psi = (air @ air.conj().T / air.shape[1]).numpy()

    with h5py.File(fname, 'r') as data:
        raw = data['kspace'][slice_id]
    band = band_noise_power(raw, np.abs(raw).sum(axis=(0, 1)) > 0) * acquired.sum().item() / GRID ** 2

    coil = images.numpy().reshape(images.shape[0], -1)
    noise_var = 0.5 * np.einsum('cp,cd,dp->p', coil.conj(), psi, coil).real / np.maximum(rss.numpy().ravel() ** 2, 1e-30)
    noise_sd = np.sqrt(noise_var).reshape(rss.shape)
    center = kspace * 0
    center[..., GRID // 2 - 5:GRID // 2 + 5, GRID // 2 - 5:GRID // 2 + 5] = kspace[..., GRID // 2 - 5:GRID // 2 + 5, GRID // 2 - 5:GRID // 2 + 5]
    norm_factor = coil_images(center).abs().pow(2).sum(0).sqrt().max().item()
    diag = np.sqrt(np.real(np.diag(psi)))
    coherence = np.abs(psi) / np.outer(diag, diag)
    off_diagonal = ~np.eye(len(diag), dtype=bool)
    return dict(rss=rss.numpy(), noise_sd=noise_sd, support=support.numpy(), trace_psi=float(np.real(np.trace(psi))),
                band_over_air=band / float(np.real(np.trace(psi)) / len(diag)),
                noise_coherence=float(coherence[off_diagonal].mean()) if off_diagonal.any() else 0.0,
                norm_factor=norm_factor, acquired_fraction=acquired.float().mean().item())


def floor_corrected(rss, trace_psi):
    return float(np.sqrt(max(np.mean(rss ** 2) - trace_psi, 0.0)))


def volume_stats(row_dict):
    torch.set_num_threads(1)
    row = pd.Series(row_dict)
    fname = ROOT / row.hpc_relpath
    dataset = FastMRIDataset(root=fname.parent, anatomy='brain', image_shape=[GRID, GRID], num_coils=int(row.coils),
                             file_names=[fname.name], min_energy_fraction=0.2, readout_crop=True)
    slice_ids = [sid for _, sid in dataset.examples]
    stats = {sid: slice_stats(dataset, fname, sid) for sid in slice_ids}
    middle_count = max(1, int(round(MIDDLE_FRACTION * len(slice_ids))))
    start = (len(slice_ids) - middle_count) // 2
    middle = slice_ids[start:start + middle_count]

    pooled = {name: {tissue: [] for tissue in ('csf', 'wm', 'gm')} for name in ('rss', 'noise_sd', 'field')}
    csf_fractions, brain_over_support, balances = [], [], []
    for sid in middle:
        s = stats[sid]
        brain = brain_mask(s['rss'], s['support'])
        if brain.sum() < 500:
            continue
        rois, csf_fraction, field = tissue_rois(s['rss'], brain)
        csf_fractions.append(csf_fraction)
        brain_over_support.append(brain.sum() / s['support'].sum())
        balances.append(hemisphere_balance(brain))
        for name, roi in rois.items():
            pooled['rss'][name].append(s['rss'][roi])
            pooled['noise_sd'][name].append(s['noise_sd'][roi])
            pooled['field'][name].append(field[roi])
    trace_psi = np.mean([stats[sid]['trace_psi'] for sid in middle])
    band_over_air = float(np.median([stats[sid]['band_over_air'] for sid in slice_ids]))

    tissue = {'csf_fraction': float(np.mean(csf_fractions)) if csf_fractions else np.nan,
              'brain_over_support': float(np.median(brain_over_support)) if brain_over_support else np.nan,
              'hemisphere_balance_min': float(np.min(balances)) if balances else np.nan,
              'one_sided_slices': int(np.sum(np.array(balances) < HEMISPHERE_FLAG))}
    for name in ('csf', 'wm', 'gm'):
        rss, noise, field = (np.concatenate(pooled[k][name]) if pooled[k][name] else np.zeros(0)
                             for k in ('rss', 'noise_sd', 'field'))
        tissue[f'{name}_px'] = int(rss.size)
        tissue[f'{name}_signal'] = floor_corrected(rss, trace_psi) if rss.size else np.nan
        tissue[f'{name}_signal_band_psi'] = floor_corrected(rss, trace_psi * band_over_air) if rss.size else np.nan
        tissue[f'{name}_signal_n4'] = tissue[f'{name}_signal'] / field.mean() if rss.size else np.nan
        tissue[f'{name}_rss_mean'] = float(rss.mean()) if rss.size else np.nan
        tissue[f'{name}_noise_sd'] = float(np.median(noise)) if noise.size else np.nan

    snr_slices, support_snr, peak_over_norm = [], [], []
    for sid in slice_ids:
        s = stats[sid]
        snr = s['rss'] / np.maximum(s['noise_sd'], 1e-30)
        support_snr.append(np.median(snr[s['support']]))
        peak_over_norm.append(s['rss'].max() / s['norm_factor'])
        snr_slices.append(sid)
    wm_sd = tissue['wm_noise_sd']
    slice_ceilings = [20 * np.log10(stats[sid]['rss'].max() / np.sqrt(np.mean(stats[sid]['noise_sd'][stats[sid]['support']] ** 2)))
                      for sid in slice_ids]
    return dict(
        file=row.file,
        slices_used=len(slice_ids),
        middle_slices=len(middle),
        acquired_fraction=float(np.mean([stats[sid]['acquired_fraction'] for sid in slice_ids])),
        noise_sd_per_coil=float(np.sqrt(trace_psi / int(row.coils) / 2)),
        noise_coherence=float(np.mean([stats[sid]['noise_coherence'] for sid in slice_ids])),
        band_over_air=band_over_air,
        snr_support_median=float(np.median(support_snr)),
        snr_wm=tissue['wm_signal'] / wm_sd,
        snr_gm=tissue['gm_signal'] / tissue['gm_noise_sd'],
        cnr_gm_wm=(tissue['gm_signal'] - tissue['wm_signal']) / wm_sd,
        gm_over_wm=tissue['gm_signal'] / tissue['wm_signal'],
        csf_over_wm=tissue['csf_signal'] / tissue['wm_signal'],
        csf_over_wm_uncorrected=tissue['csf_rss_mean'] / tissue['wm_rss_mean'],
        gm_over_wm_n4=tissue['gm_signal_n4'] / tissue['wm_signal_n4'],
        csf_over_wm_n4=tissue['csf_signal_n4'] / tissue['wm_signal_n4'],
        csf_over_wm_band_psi=tissue['csf_signal_band_psi'] / tissue['wm_signal_band_psi'],
        csf_floor_over_wm=float(np.sqrt(trace_psi)) / tissue['wm_signal'],
        wm_signal_raw=tissue['wm_signal'],
        wm_signal_normalised=tissue['wm_signal'] / np.mean([stats[sid]['norm_factor'] for sid in middle]),
        peak_over_norm=float(np.median(peak_over_norm)),
        reference_psnr_ceiling_db=float(np.mean(slice_ceilings)),
        **tissue,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()
    rows = local_flair_rows()
    if args.limit:
        rows = rows.groupby('model').head(args.limit)
    with mp.get_context('forkserver').Pool(args.workers) as pool:
        results = []
        for i, result in enumerate(pool.imap_unordered(volume_stats, [r.to_dict() for _, r in rows.iterrows()])):
            results.append(result)
            print(f'{i + 1}/{len(rows)} {result["file"]}', flush=True)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).sort_values('file').to_csv(out, index=False)
    print(f'wrote {len(results)} volumes to {out}')


if __name__ == '__main__':
    main()
