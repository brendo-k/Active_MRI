"""Knee fluid maps for echo-train option B, built once per volume and cached on disk.

Only fluid needs a map: muscle (T2 32 ms), cartilage (37) and fat (50) follow nearly the same echo curve, so reading
them all at the representative (cartilage) weights changes the full-grid gate by <= 1 dB, while fluid (T2 767 ms) carries
the whole option B cost (docs/experiments/echo_train_sim/design.md, knee section). Everything outside the fluid map reads
the representative weights.

PDFS (fluid is the brightest tissue): coil-RSS volume on the training grid, a generous body mask, N4 bias correction
(SimpleITK; FAST's own bias correction leaves the side-to-side coil shading, so coil-near muscle landed in the bright
class), then FSL FAST with FAST_CLASSES classes and no further bias correction; the brightest class's partial-volume
fraction is the fluid fraction.

PD: fluid and fat are both bright, so intensity cannot separate them. A small 2D U-Net (`FluidNet`) maps the N4-corrected
PD image to the fluid fraction, trained on the patients scanned with both PD and PDFS (labels: the PDFS fraction above,
slices checked for alignment, `pair_alignment`; scripts/preprocess/train_knee_fluid_net.py). It runs on every PD volume,
paired or not, so all PD maps come from one method.

Both: the fraction becomes fluid's share of each pixel's signal with the scan's own intensities, fraction x fluid
brightness / pixel signal (`fluid_signal_share`), since a half-fluid pixel gives fluid most of its signal on PDFS (fat
suppressed) but much less on PD (fat bright). The cache holds `maps` [S, 1, H, W] uint8 (share x 255), `slice_ids` and
the settings with quality checks (`qc`), in the brain cache's layout (`brain_tissue_maps.TissueMapCache`).
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch import nn

from activemri.physics.brain_tissue_maps import (head_mask, noise_floor, oriented_affine, save_volume_maps,
                                                 tissue_brightness, volume_cache_path, _run_fsl)

CACHE_VERSION = 1
TISSUES = ('fluid',)
MAPPED_CONTRASTS = ('knee-PD', 'knee-PDFS')
FAST_CLASSES = 4
FAST_SMOOTHNESS = 0.3
N4_SHRINK = (4, 4, 1)  # rows, columns, slices
N4_ITERATIONS = (50, 50, 50, 50)
PLAUSIBLE_FLUID_FRACTION = (0.005, 0.2)  # of the body
SKIN_BAND_MM = 3.0
FLUID_CORE = 0.5
FLUID_RIM_PX = 2
PAIR_MAX_SHIFT_PX = 3.0  # from the median shift; per-slice cross-contrast estimates scatter 1-2 px
PAIR_MIN_CORRELATION = 0.3  # edge maps; 0.28-0.56 per pair on the local pairs (12-05)
EDGE_SMOOTHING_PX = 1.5
BUILDER = 'scripts/preprocess/build_knee_tissue_maps.py'
FALLBACK = 'echo_train.knee_segmentation: intensity'


def knee_body(volume, metric_body):
    """[S, H, W] bool: the smoothed image above the noise floor multiple, holes filled, largest component, or the
    trainer's metric-mask body."""
    return head_mask(volume, noise_floor(volume, metric_body)) | np.asarray(metric_body, dtype=bool)


def n4_corrected(volume, body, voxel_mm):
    """The volume [S, H, W] divided by N4's bias field (fitted inside `body` on a shrunken grid), zero outside the body,
    scaled so its body maximum is 1."""
    import SimpleITK as sitk
    image = sitk.GetImageFromArray(np.asarray(volume, dtype=np.float32))
    image.SetSpacing((voxel_mm[1], voxel_mm[0], voxel_mm[2]))
    mask = sitk.GetImageFromArray(np.asarray(body, dtype=np.uint8))
    mask.CopyInformation(image)
    shrink = [N4_SHRINK[1], N4_SHRINK[0], N4_SHRINK[2]]
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations(list(N4_ITERATIONS))
    n4.Execute(sitk.Shrink(image, shrink), sitk.Shrink(mask, shrink))
    corrected = np.asarray(volume) / np.exp(sitk.GetArrayFromImage(n4.GetLogBiasFieldAsImage(image)))
    corrected = corrected * body
    return (corrected / max(corrected[body].max(), 1e-12)).astype(np.float32)


def fast_fluid_fraction(corrected, voxel_mm, workdir, fsl_dir):
    """FAST's partial-volume fraction [S, H, W] of the brightest of FAST_CLASSES classes (classes ranked by
    membership-weighted mean intensity) of an N4-corrected PDFS volume, and every class's mean intensity."""
    import nibabel as nib
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(corrected.transpose(1, 2, 0), oriented_affine(voxel_mm)), workdir / 'n4.nii.gz')
    _run_fsl(fsl_dir, Path(fsl_dir) / 'bin' / 'fast', '-t', 2, '-n', FAST_CLASSES, '-H', FAST_SMOOTHNESS, '-N',
             '-o', workdir / 'seg', workdir / 'n4')
    pves = [nib.load(workdir / f'seg_pve_{k}.nii.gz').get_fdata().transpose(2, 0, 1) for k in range(FAST_CLASSES)]
    levels = [float((pve * corrected).sum() / pve.sum()) if pve.sum() > 0 else 0.0 for pve in pves]
    return pves[int(np.argmax(levels))].astype(np.float32), sorted(levels)


def without_skin_connected(fraction, body, voxel_mm):
    """The fraction [S, H, W] with every in-plane region of FLUID_CORE-or-more fraction (grown into its partial-volume
    rim) that reaches within SKIN_BAND_MM of the body edge set to zero: joint fluid never touches the skin, while
    failed fat suppression lights up the subcutaneous rim and lands in the bright class."""
    cleaned = np.array(fraction, dtype=np.float32)
    band_px = SKIN_BAND_MM / min(voxel_mm[0], voxel_mm[1])
    for s, (slice_fraction, slice_body) in enumerate(zip(fraction, body)):
        if not slice_body.any():
            continue
        skin = slice_body & (ndimage.distance_transform_edt(slice_body) <= band_px)
        labels, count = ndimage.label(slice_fraction >= FLUID_CORE)
        touching = np.unique(labels[skin & (labels > 0)])
        if touching.size:
            dropped = ndimage.binary_dilation(np.isin(labels, touching), iterations=FLUID_RIM_PX)
            cleaned[s][dropped] = 0
    return cleaned


def fluid_signal_share(fraction, volume, corrected, body):
    """(Fluid's share of each pixel's signal [S, H, W] in [0, 1]: fraction x fluid brightness / the pixel's signal;
    fluid brightness). Signal: the RSS `volume` with its noise floor (outside the body) removed in power, then bias
    corrected by `corrected` / `volume` (`n4_corrected`), so fluid has one brightness across the coil shading."""
    volume = np.asarray(volume, dtype=np.float64)
    floor = noise_floor(volume, body)
    bias_correction = np.divide(corrected, volume, out=np.zeros_like(volume), where=volume > 0)
    signal = np.sqrt(np.maximum(volume ** 2 - floor ** 2, 0.0)) * bias_correction * body
    bright = tissue_brightness(signal, fraction * body, 0.0)
    share = np.divide(fraction * bright, signal, out=np.zeros_like(signal), where=signal > 0)
    return np.clip(share, 0, 1) * body, bright


def edges(image):
    return ndimage.gaussian_gradient_magnitude(np.asarray(image, dtype=np.float64), EDGE_SMOOTHING_PX)


def pair_alignment(pd_volume, pdfs_volume):
    """(Per-slice shifts [S, 2] in px that move the PDFS slice onto the PD slice, from phase correlation of edge
    magnitude: bone cortex, joint line and skin show on both; the volume's median shift; per-slice correlation of the
    edge maps after the median shift)."""
    from skimage.registration import phase_cross_correlation
    shifts = np.array([phase_cross_correlation(edges(pd), edges(pdfs), upsample_factor=4, normalization=None)[0]
                       for pd, pdfs in zip(pd_volume, pdfs_volume)])
    median = np.median(shifts, axis=0)
    correlations = np.array([np.corrcoef(edges(pd).ravel(), ndimage.shift(edges(pdfs), median, order=1).ravel())[0, 1]
                             for pd, pdfs in zip(pd_volume, pdfs_volume)])
    return shifts, median, np.nan_to_num(correlations)


def aligned_label(pdfs_fraction, pd_volume, pdfs_volume):
    """(The PDFS fluid fraction moved onto the PD grid by the volume's median shift [S, H, W], the slices to train on:
    their own shift within PAIR_MAX_SHIFT_PX of the median and edge correlation >= PAIR_MIN_CORRELATION, alignment
    summary)."""
    shifts, median, correlations = pair_alignment(pd_volume, pdfs_volume)
    moved = np.stack([ndimage.shift(f, median, order=1) for f in pdfs_fraction])
    deviation = np.hypot(*(shifts - median).T)
    keep = np.nonzero((deviation <= PAIR_MAX_SHIFT_PX) & (correlations >= PAIR_MIN_CORRELATION))[0]
    summary = {'median_shift_px': median.tolist(), 'slices_kept': int(keep.size), 'slices': len(shifts),
               'median_correlation': float(np.median(correlations))}
    return np.clip(moved, 0, 1), keep, summary


def shifted_copies(maps, tolerance_px):
    """Every integer in-plane shift within +-`tolerance_px` of `maps` [B, 1, H, W] (zero filled, not wrapped):
    [K, B, 1, H, W], K = (2 tolerance + 1)^2, the unshifted copy at K // 2. The residual per-slice PD/PDFS
    misregistration after the median shift is 1-2 px, so label comparisons take the best of these."""
    padded = torch.nn.functional.pad(maps, [tolerance_px] * 4)
    height, width = maps.shape[-2:]
    span = range(2 * tolerance_px + 1)
    return torch.stack([padded[..., r:r + height, c:c + width] for r in span for c in span])


def normalised_input(corrected, body):
    """Network input: the N4-corrected slice(s) over the body's 99th percentile."""
    scale = np.quantile(corrected[np.asarray(body, dtype=bool)], 0.99) if np.any(body) else 1.0
    return (corrected / max(scale, 1e-12)).astype(np.float32)


class FluidNet(nn.Module):
    """N4-corrected, normalised PD slice [B, 1, H, W] -> fluid fraction logits [B, 1, H, W]."""

    def __init__(self, chans=16, depth=4):
        super().__init__()
        from activemri.reconstructors.unet_backbone import Unet
        self.unet = Unet(1, 1, depth=depth, chans=chans)
        self.bias = nn.Parameter(torch.tensor(-3.0))  # the backbone's last conv has none; fluid is rare

    def forward(self, x):
        return self.unet(x) + self.bias

    @torch.no_grad()
    def fraction(self, corrected, body, device='cpu', batch=8):
        """Fluid fraction [S, H, W] of an N4-corrected volume, zero outside the body."""
        self.eval()
        x = torch.from_numpy(normalised_input(corrected, body))[:, None]
        out = [torch.sigmoid(self(x[i:i + batch].to(device))).cpu() for i in range(0, len(x), batch)]
        return torch.cat(out)[:, 0].numpy() * body


def quality_flags(fraction, body):
    low, high = PLAUSIBLE_FLUID_FRACTION
    mean = float(fraction[body].mean()) if body.any() else 0.0
    return [] if low <= mean <= high else [f'fluid fraction {mean:.1%} of the body outside {low:.1%}-{high:.0%}']


def save_knee_maps(cache_dir, fname, slice_ids, share, settings):
    path = volume_cache_path(cache_dir, fname, share.shape[-2:], CACHE_VERSION)
    save_volume_maps(path, slice_ids, share[:, None], {**settings, 'cache_version': CACHE_VERSION,
                                                        'tissues': list(TISSUES)})
    return path


def save_prepared(path, settings, **arrays):
    """One volume's preparation (RSS volume, body, N4 image, voxel size, optional PDFS fluid fraction; floats stored as
    float16) and its settings, atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
    stored = {k: v.astype(np.float16) if v.dtype in (np.float32, np.float64) and k != 'voxel_mm' else v
              for k, v in arrays.items()}
    np.savez_compressed(partial, settings=json.dumps(settings), **stored)
    partial.replace(path)
