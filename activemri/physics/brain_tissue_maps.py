"""Brain tissue maps from FSL for echo-train option B, built once per volume and cached on disk.

FAST needs a skull-stripped input: on a whole fastMRI head it spends two of its three classes on background noise and
puts every tissue into the third (docs/experiments/echo_train_sim/fsl_skull_strip_check.png). BET alone is not
reliable on these thin stacks (16 slices of 4.5-7.5 mm cover less than a brain's height): its 3D surface skips the
vertex slices and, on some volumes, runs far outside the head (34% of the mask outside it on file_brain_AXFLAIR_202_6000550,
2-3x the head's area on upper slices; no BET option fixes it). So each volume goes
  1. coil-RSS volume on the training grid (`FastMRIDataset.slice_kspace`, one intensity scale through the stack);
  2. a generous head mask (`head_mask`: smoothed image above HEAD_NOISE_MULTIPLE x the noise floor, holes filled,
     largest component), since the trainer's metric mask can sit tight on the brain and miss the scalp;
  3. skull stripping (`skull_strip`) with SynthStrip (Hoopes et al., NeuroImage 2022; the freesurfer/synthstrip Docker
     image), a network trained to strip any contrast and resolution. It needs the volume's true orientation (rows
     anterior to posterior, slices inferior to superior: `oriented_affine`); with a bare diagonal affine it cut off
     whole hemispheres. The mask is clipped to the head shrunk by SKULL_MARGIN_MM, holes filled, largest component per
     slice, and slices whose brain covers less than MIN_SLICE_BRAIN_HEAD of their head (thin, blurred caps at the top
     of the stack, where FAST called whole caps CSF) are left without a brain, so they read option A's weights. BET,
     tried first, ran far outside the head on some volumes and recovered caps only by labelling them wrongly;
  4. FAST -n 3 -H 0.3 on the stripped brain for every contrast. FLAIR with 4 classes had matched anatomy on some volumes
     and let grey matter swallow white matter on others (WM 16-18%); 3 classes split plausibly on every volume tried,
     with grey matter under-counted (WM 38-53%, GM 18-36%) but consistently. Classes are named by their
     membership-weighted mean intensity (FAST_CLASSES), so a class with few confident voxels cannot land in the wrong slot;
  5. FAST's volume fractions turned into signal shares: a mixed pixel splits its signal by fraction x the tissue's
     brightness (mean of its confident voxels, or membership-weighted when it has fewer than MIN_CONFIDENT_VOXELS,
     with the coil-RSS noise floor removed in power: sqrt(b^2 - floor^2));
  6. the head outside the brain added back as `extracerebral` (scalp, skull, muscle, fat).
Background outside the head is in no map, so the simulator reads it with the representative weights. Every volume's
quality checks (`qc`: method, BET share outside the head, slices recovered, brain/head ratios, shares, flags) go into
the cache and the build summary.

The cache holds, per training grid (H x W) and volume, `maps` [S, 4, H, W] uint8 (WM, GM, CSF, extracerebral; value / 255
is the signal share) for every slice of the file, `slice_ids` [S], and the build settings. Building needs FSL and
nibabel; reading needs neither.
"""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy import ndimage

CACHE_VERSION = 5  # 2: signal shares; 3: noise floor removed; 4: head-clipped BET, 3 FAST classes, QC; 5: SynthStrip
TISSUES = ('WM', 'GM', 'CSF', 'extracerebral')
BRAIN_TISSUES = TISSUES[:3]
FAST_CLASSES = {'FLAIR': ('CSF', 'WM', 'GM'), 'T2': ('WM', 'GM', 'CSF'), 'T1': ('CSF', 'GM', 'WM')}  # darkest first
BRIGHTNESS_ORDER = FAST_CLASSES  # the contrasts the FSL maps cover
FAST_IMAGE_TYPE = {'FLAIR': 2, 'T2': 2, 'T1': 1}
FAST_SMOOTHNESS = 0.3
SYNTHSTRIP_IMAGE = 'freesurfer/synthstrip:1.8'
SKULL_MARGIN_MM = 4.0
MIN_SLICE_BRAIN_HEAD = 0.15
STRIP_OUTSIDE_LIMIT = 0.02  # a mask with more of itself outside the head fails the volume
HEAD_NOISE_MULTIPLE = 3.0
HEAD_SMOOTHING_PX = 2.0
CONFIDENT_MEMBERSHIP = 0.9
MIN_CONFIDENT_VOXELS = 100
PLAUSIBLE_SHARES = {'WM': (0.2, 0.7), 'GM': (0.15, 0.6), 'CSF': (0.05, 0.35)}
MAX_BRAIN_HEAD_RATIO = 0.9


def volume_cache_path(cache_dir, fname, image_shape, version=CACHE_VERSION):
    return Path(cache_dir) / f'v{version}' / f'{image_shape[0]}x{image_shape[1]}' / f'{Path(fname).stem}.npz'


def header_value(header, path):
    """Number in the first element reached by the nested tags in `path` of an ISMRMRD header."""
    pattern = ''.join(f'<{tag}>.*?' for tag in path[:-1]) + f'<{path[-1]}>([^<]*)</{path[-1]}>'
    return float(re.search(pattern, header, re.S).group(1))


def voxel_size_mm(header, image_shape):
    """(row, column, slice) voxel size in mm of an image of `image_shape` covering the header's recon field of view."""
    return (header_value(header, ('reconSpace', 'fieldOfView_mm', 'x')) / image_shape[0],
            header_value(header, ('reconSpace', 'fieldOfView_mm', 'y')) / image_shape[1],
            header_value(header, ('encodedSpace', 'fieldOfView_mm', 'z')))


def _run_fsl(fsl_dir, *command):
    environment = dict(os.environ, FSLDIR=str(fsl_dir), FSLOUTPUTTYPE='NIFTI_GZ', OMP_NUM_THREADS='1',
                       PATH=f'{Path(fsl_dir) / "bin"}:{os.environ["PATH"]}')
    subprocess.run([str(part) for part in command], check=True, env=environment, capture_output=True)


def signal_shares(fractions, brightness, brain):
    """{tissue: share of each pixel's signal} from FAST's volume fractions ({tissue: [S, H, W]}) and each tissue's
    brightness in the volume ({tissue: float}): fraction x brightness over its sum across tissues, inside `brain`
    (bool [S, H, W]); zero outside it and wherever no tissue has signal."""
    weighted = {name: fractions[name] * max(brightness[name], 0.0) for name in fractions}
    total = sum(weighted.values())
    inside = np.asarray(brain, dtype=bool) & (total > 0)
    return {name: np.divide(value, total, out=np.zeros_like(total, dtype=np.float64), where=inside)
            for name, value in weighted.items()}


def noise_floor(volume, body):
    """RMS of the image outside the body (bool [S, H, W]), where only noise is."""
    outside = ~np.asarray(body, dtype=bool) & (volume > 0)
    return float(np.sqrt(np.mean(volume[outside] ** 2))) if outside.any() else 0.0


def largest_component(mask):
    labels, count = ndimage.label(mask)
    if count <= 1:
        return mask.astype(bool)
    sizes = ndimage.sum(mask, labels, range(1, count + 1))
    return labels == (1 + int(np.argmax(sizes)))


def head_mask(volume, floor):
    """[S, H, W] bool: per slice, the smoothed image above HEAD_NOISE_MULTIPLE x the noise floor, holes filled, the
    largest component (scalp included, unlike the trainer's tight metric mask)."""
    masks = []
    for image in volume:
        smooth = ndimage.gaussian_filter(image, HEAD_SMOOTHING_PX)
        mask = ndimage.binary_fill_holes(smooth > HEAD_NOISE_MULTIPLE * floor)
        masks.append(largest_component(mask) if mask.any() else mask)
    return np.stack(masks)


def oriented_affine(voxel_mm):
    """NIfTI affine of a [rows, cols, slices] volume on the training grid: rows run anterior to posterior (anterior at the
    top of the image), columns across left-right, slices inferior to superior."""
    row, col, depth = voxel_mm
    return np.array([[0.0, col, 0.0, 0.0], [-row, 0.0, 0.0, 0.0], [0.0, 0.0, depth, 0.0], [0.0, 0.0, 0.0, 1.0]])


def run_synthstrip(workdir, image='rss.nii.gz', mask='strip_mask.nii.gz', threads=1):
    """SynthStrip's brain mask of `workdir/image` (Docker, CPU), written to `workdir/mask`."""
    command = ['docker', 'run', '--rm', '-u', f'{os.getuid()}:{os.getgid()}', '-v', f'{Path(workdir).resolve()}:/data',
               SYNTHSTRIP_IMAGE, '-i', f'/data/{image}', '-m', f'/data/{mask}', '-t', str(threads)]
    subprocess.run(command, check=True, capture_output=True)


def skull_strip(volume, head, voxel_mm, workdir):
    """(brain mask [S, H, W] bool, quality checks): SynthStrip, clipped to the head shrunk by SKULL_MARGIN_MM, with slices
    whose brain covers less than MIN_SLICE_BRAIN_HEAD of their head left without a brain."""
    import nibabel as nib

    workdir = Path(workdir)
    run_synthstrip(workdir)
    brain = nib.load(workdir / 'strip_mask.nii.gz').get_fdata().transpose(2, 0, 1) > 0
    outside = float((brain & ~head).sum() / max(brain.sum(), 1))
    margin = max(1, int(round(SKULL_MARGIN_MM / voxel_mm[0])))
    head_area = np.maximum(head.reshape(len(head), -1).sum(1), 1)
    clipped, dropped = [], 0
    for slice_brain, slice_head, area in zip(brain, head, head_area):
        mask = ndimage.binary_fill_holes(slice_brain & ndimage.binary_erosion(slice_head, iterations=margin))
        mask = largest_component(mask) if mask.any() else mask
        if mask.any() and mask.sum() / area < MIN_SLICE_BRAIN_HEAD:
            mask, dropped = np.zeros_like(mask), dropped + 1
        clipped.append(mask)
    brain = np.stack(clipped)
    head_slices = head.reshape(len(head), -1).any(axis=1)
    brain_slices = brain.reshape(len(brain), -1).any(axis=1)
    ratios = brain.reshape(len(brain), -1).sum(1) / head_area
    qc = {'method': 'synthstrip', 'strip_outside_head': outside, 'slices_dropped_small': dropped,
          'slices_with_brain': int(brain_slices.sum()), 'head_slices': int(head_slices.sum()),
          'brain_head_ratio_max': float(ratios[brain_slices].max(initial=0)),
          'brain_head_ratio_median': float(np.median(ratios[brain_slices])) if brain_slices.any() else 0.0}
    return brain, qc


def tissue_brightness(volume, fraction, floor):
    """A tissue's brightness above the noise floor: mean of its confident voxels (membership-weighted mean when it has
    fewer than MIN_CONFIDENT_VOXELS), with the floor removed in power."""
    confident = fraction > CONFIDENT_MEMBERSHIP
    if confident.sum() >= MIN_CONFIDENT_VOXELS:
        level = float(volume[confident].mean())
    else:
        level = float((fraction * volume).sum() / fraction.sum()) if fraction.sum() > 0 else 0.0
    return float(np.sqrt(max(level ** 2 - floor ** 2, 0.0)))


def quality_flags(qc, shares):
    """Reasons a volume's maps are not trusted; a volume with any is excluded: its maps are zeroed and option B drops
    it from the dataset (`excluded_volumes`), while option A keeps it."""
    flags = []
    if qc['strip_outside_head'] > STRIP_OUTSIDE_LIMIT:
        flags.append(f"{qc['strip_outside_head']:.0%} of the brain mask lies outside the head")
    if qc['brain_head_ratio_max'] > MAX_BRAIN_HEAD_RATIO:
        flags.append(f"a slice's brain fills {qc['brain_head_ratio_max']:.0%} of its head")
    if qc['slices_with_brain'] == 0:
        flags.append('no slice has a brain')
    for name, (low, high) in PLAUSIBLE_SHARES.items():
        if not low <= shares[name] <= high:
            flags.append(f'{name} share {shares[name]:.0%} outside {low:.0%}-{high:.0%}')
    return flags


def build_volume_maps(rss_volume, body, voxel_mm, contrast, workdir, fsl_dir):
    """(maps [S, 4, H, W] float in [0, 1] in TISSUES order: each tissue's share of the pixel's signal, brain mask
    [S, H, W] bool, each brain tissue's brightness above the noise floor and the floor itself, quality checks) of one RSS
    volume [S, H, W]; `body` is the trainer's metric-mask body region [S, H, W] (bool), which sets the noise floor."""
    import nibabel as nib

    if contrast not in FAST_CLASSES:
        raise ValueError(f"no FAST class order for contrast {contrast!r}; known: {sorted(FAST_CLASSES)}")
    classes = FAST_CLASSES[contrast]
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    volume = (rss_volume / rss_volume.max()).astype(np.float32)
    floor = noise_floor(volume, body)
    head = head_mask(volume, floor) | np.asarray(body, dtype=bool)
    affine = oriented_affine(voxel_mm)
    nib.save(nib.Nifti1Image(volume.transpose(1, 2, 0), affine), workdir / 'rss.nii.gz')
    brain, qc = skull_strip(volume, head, voxel_mm, workdir)
    nib.save(nib.Nifti1Image((volume * brain).transpose(1, 2, 0), affine), workdir / 'brain.nii.gz')
    _run_fsl(fsl_dir, Path(fsl_dir) / 'bin' / 'fast', '-t', FAST_IMAGE_TYPE[contrast], '-n', len(classes),
             '-H', FAST_SMOOTHNESS, '-o', workdir / 'seg', workdir / 'brain')
    load = lambda name: nib.load(workdir / name).get_fdata().transpose(2, 0, 1)  # noqa: E731
    pves = [load(f'seg_pve_{k}.nii.gz') * brain for k in range(len(classes))]
    levels = [float((pve * volume).sum() / pve.sum()) if pve.sum() > 0 else 0.0 for pve in pves]
    fractions = {name: np.zeros_like(volume, dtype=np.float64) for name in BRAIN_TISSUES}
    for name, k in zip(classes, np.argsort(levels)):
        fractions[name] = fractions[name] + pves[k]
    brightness = {name: tissue_brightness(volume, fraction, floor) for name, fraction in fractions.items()}
    shares = signal_shares(fractions, brightness, brain)
    brightness['noise_floor'] = floor
    extracerebral = (head & ~brain).astype(np.float64)
    maps = np.clip(np.stack([shares['WM'], shares['GM'], shares['CSF'], extracerebral], axis=1), 0, 1)
    share_summary = {name: float(maps[:, k][brain].sum() / max(brain.sum(), 1)) for k, name in enumerate(BRAIN_TISSUES)}
    flags = quality_flags(qc, share_summary)
    qc.update(shares=share_summary, flags=flags, excluded=bool(flags))
    if flags:
        maps[:, :3] = 0  # excluded: every slice reads the representative weights
    return maps, brain, brightness, qc


def save_volume_maps(path, slice_ids, maps, settings):
    """Write one volume's maps [S, 4, H, W] (float in [0, 1]) as uint8, atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
    np.savez_compressed(partial, maps=np.round(np.asarray(maps) * 255).astype(np.uint8),
                        slice_ids=np.asarray(slice_ids, dtype=np.int64), settings=json.dumps(settings))
    partial.replace(path)


def build_and_save(rss_volume, body, slice_ids, voxel_mm, contrast, fname, cache_dir, fsl_dir, keep_work=False):
    """Build one volume's maps and write them to the cache; returns the settings and quality checks."""
    workdir = Path(cache_dir) / 'work' / Path(fname).stem
    maps, brain, levels, qc = build_volume_maps(rss_volume, body, voxel_mm, contrast, workdir, fsl_dir)
    settings = {'cache_version': CACHE_VERSION, 'contrast': contrast, 'skull_strip': SYNTHSTRIP_IMAGE,
                'fast_classes': list(FAST_CLASSES[contrast]), 'fast_smoothness': FAST_SMOOTHNESS,
                'skull_margin_mm': SKULL_MARGIN_MM, 'voxel_mm': list(voxel_mm), 'mean_intensity': levels,
                'brain_shares': qc['shares'], 'brain_fraction': float(brain.mean()), 'tissues': list(TISSUES), 'qc': qc}
    save_volume_maps(volume_cache_path(cache_dir, fname, maps.shape[-2:]), slice_ids, maps, settings)
    if not keep_work:
        shutil.rmtree(workdir, ignore_errors=True)
    return settings


def excluded_volumes(cache_dir, image_shape, version=CACHE_VERSION):
    """File names (`<stem>.h5`) of the volumes cached on grid `image_shape` that failed the quality checks."""
    grid = volume_cache_path(cache_dir, 'grid.h5', image_shape, version).parent
    excluded = set()
    for path in sorted(grid.glob('*.npz')):
        with np.load(path) as stored:
            if json.loads(str(stored['settings']))['qc']['excluded']:
                excluded.add(f'{path.stem}.h5')
    return excluded


class TissueMapCache:
    """Reads cached tissue maps by (file name, slice index): the FSL brain maps here, or the knee fluid maps
    (activemri.physics.knee_tissue_maps) with that module's `version`, `builder` and `fallback`."""

    def __init__(self, cache_dir, version=CACHE_VERSION, builder='scripts/preprocess/build_brain_tissue_maps.py',
                 fallback='echo_train.brain_segmentation: intensity', max_volumes=64):
        self.cache_dir = Path(cache_dir)
        self.version = version
        self.builder = builder
        self.fallback = fallback
        self.max_volumes = max_volumes
        self._volumes = {}

    def maps(self, fname, slice_id, image_shape):
        """Tissue maps [T, H, W] float32 in [0, 1] of one slice on the training grid `image_shape`."""
        maps, slice_ids = self._volume(fname, tuple(image_shape))
        rows = np.nonzero(slice_ids == int(slice_id))[0]
        if not rows.size:
            raise KeyError(f"slice {int(slice_id)} of {fname} is not in the tissue map cache {self.cache_dir}")
        return maps[rows[0]].astype(np.float32) / 255

    def _volume(self, fname, image_shape):
        key = (Path(fname).stem, image_shape)
        if key not in self._volumes:
            path = volume_cache_path(self.cache_dir, fname, image_shape, self.version)
            if not path.exists():
                raise FileNotFoundError(
                    f"no tissue maps for {fname} at {image_shape[0]}x{image_shape[1]} ({path}); build them with "
                    f"{self.builder} and the training run's overrides, e.g. "
                    f"misc.resolution=[{image_shape[0]},{image_shape[1]}], or set {self.fallback}")
            with np.load(path) as stored:
                if len(self._volumes) >= self.max_volumes:
                    self._volumes.pop(next(iter(self._volumes)))
                self._volumes[key] = (stored['maps'], stored['slice_ids'])
        return self._volumes[key]
