"""Echo-train weighting of a variable-flip-angle 3D FSE (SPACE / CUBE) acquisition, simulated on fully sampled k-space.

A fastMRI slice stands in for one ky-kz plane: every k-space location is one readout, and the 2D sampling mask picks
which readouts are acquired. Each acquired location is read at one echo of a train, and its signal is weighted by the
EPG echo amplitude of that echo. With one representative tissue per contrast (design option A, see
docs/experiments/echo_train_sim/design.md) the weighting is one number per echo, so the acquisition becomes
`kspace * modulation`, normalised so the k-space centre keeps weight 1 (the image is the contrast at TE_eff).

Echo order rules, both of which rank the acquired locations and cut the ranks into ETL equal bins, so every bin holds
one sample per train whatever the mask's density:
- linear_ky (`linear_echo_index`, the pipeline default): ranked by ky, then kz, so echoes sweep ky from one edge to the
  other, as vendor SPACE orders them.
- centre_out (`echo_index`): ranked by normalised radius |k|, the bins take echoes centre-out from the centre echo
  (c, c+1, c-1, c+2, ...), so the k-space centre lands on the centre echo.

`EchoTrainSimulator` is what SequentialSampling runs: one designed train per contrast, one block of trains per step.

What the sampler and reconstructor see (`EchoTrainSimulator.observe`): the scan measures y = W * k + n. With
`dc: divide` the reconstructor knows W (its forward operator is M W F S) and is handed y / W, so its data consistency
compares its unweighted estimate against k + n / W; with `dc: blind` it gets y as if W were 1, a model-mismatch test.
Without noise, `divide` is exactly the unweighted acquisition: one known W > 0 per contrast loses no information.
`noise_scale` adds the noise that makes the weighting cost something: every sample is lifted to the thermal noise std
noise_scale * sigma0, where sigma0 is the source k-space's own per-coil noise (`kspace_noise_std`), so noise_scale 1
gives the scan the source's SNR at the k-space centre (W = 1). A sample weighted W > noise_scale already carries
W * sigma0, which added noise cannot remove, so it keeps that: the only departure from a constant-noise scanner, and
a conservative one (those samples look noisier than they would be). noise_scale = max(W) is the exact constant-noise
scanner, at max(W) times the source's noise everywhere.
"""
import functools
import json
import os
import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import torch

from activemri.physics.brain_tissue_maps import BRIGHTNESS_ORDER, TissueMapCache
from activemri.physics.brain_tissue_maps import TISSUES as BRAIN_MAP_TISSUES
from activemri.physics import knee_tissue_maps
from activemri.physics.epg import fse_echoes
from activemri.physics.tissue_segmentation import soft_tissue_maps
from activemri.physics.vfa_design import highest_feasible_plateau, plateau_target, prescribe_flips
from activemri.utils.image_processing import fft_2d_img, ifft_2d_img

DATA_DIR = Path(__file__).resolve().parent / 'data'
ORDERINGS = ('linear_ky', 'centre_out')
DC_MODES = ('divide', 'blind')
MAD_TO_STD = 1.4826  # std of a Gaussian over its median absolute deviation
NOISE_CORNER = 0.8  # k-space beyond this fraction of the acquired half-extent, in both directions, is mostly noise
DESIGN_VERSION = 1  # bump when vfa_design's prescription changes, so cached flips are redesigned
DESIGN_CACHE_DIR = Path(os.environ.get('SEQMRI_CACHE_DIR', Path.home() / '.cache' / 'seqmri')) / 'echo_trains'


@dataclass(frozen=True)
class Tissue:
    t1_s: float
    t2_s: float


# 3 T values from Stanisz et al., MRM 2005 (white matter, grey matter, knee cartilage, skeletal muscle).
WHITE_MATTER = Tissue(t1_s=1.084, t2_s=0.069)
GREY_MATTER = Tissue(t1_s=1.820, t2_s=0.099)
CARTILAGE = Tissue(t1_s=1.240, t2_s=0.037)
MUSCLE = Tissue(t1_s=1.412, t2_s=0.050)


@dataclass(frozen=True)
class EchoTrain:
    """A refocusing train and which of its echoes are read out (the first `skipped_echoes` stabilise the signal)."""
    refocusing_flip_deg: tuple
    echo_spacing_s: float
    skipped_echoes: int
    kept_echoes: int

    @classmethod
    def cube_knee_t2shuffling(cls):
        """The CUBE train of Tamir's T2 Shuffling knee scan: 83 pulses, ESP 6.168 ms, echoes 3-82 kept (README there)."""
        flips = tuple(float(x) for x in (DATA_DIR / 'cube_knee_t2shuffling_flipangles.txt').read_text().split())
        return cls(refocusing_flip_deg=flips, echo_spacing_s=6.168e-3, skipped_echoes=2, kept_echoes=80)

    @property
    def echo_times_s(self):
        """TE of each kept echo [ETL]."""
        first = self.skipped_echoes + 1
        return torch.arange(first, first + self.kept_echoes, dtype=torch.float64) * self.echo_spacing_s

    def nearest_echo(self, te_s):
        """Index of the kept echo whose TE is closest to `te_s`."""
        return int((self.echo_times_s - te_s).abs().argmin())

    def signal(self, tissue, b1=1.0, dtype=torch.float64):
        """Real CPMG echo amplitudes [ETL] of the kept echoes for `tissue`, starting from full Mz."""
        flips = torch.deg2rad(torch.tensor(self.refocusing_flip_deg, dtype=dtype))
        echoes = fse_echoes(flips, self.echo_spacing_s, tissue.t1_s, tissue.t2_s, b1=b1)
        return echoes.real[self.skipped_echoes:self.skipped_echoes + self.kept_echoes]


def centre_out_echo_order(num_echoes, centre_echo):
    """Echo indices [ETL] for radius bins 0..ETL-1: centre echo first, then alternating later/earlier echoes."""
    order, offset = [centre_echo], 1
    while len(order) < num_echoes:
        for candidate in (centre_echo + offset, centre_echo - offset):
            if 0 <= candidate < num_echoes:
                order.append(candidate)
        offset += 1
    return torch.tensor(order)


def normalised_radius(height, width, device=None):
    """|k| [H, W] of a centred grid (DC at (H//2, W//2)), each axis scaled by its own length, so an ellipse in index units."""
    rows = (torch.arange(height, device=device) - height // 2) / height
    columns = (torch.arange(width, device=device) - width // 2) / width
    return torch.sqrt(rows[:, None] ** 2 + columns[None, :] ** 2)


def rank_by(mask, key):
    """Fraction [B, 1, H, W] in [0, 1) of a slice's acquired samples whose `key` [H, W] is smaller.

    Ties in `key` break by raster order. Non-binary masks count as weights, which keeps it defined for relaxed masks;
    the rank is piecewise constant in the mask, so no gradient flows through it.
    """
    batch, _, height, width = mask.shape
    weights = mask.detach().reshape(batch, -1).to(torch.float64)
    order = torch.argsort(key.to(mask.device).flatten(), stable=True)
    sorted_weights = weights[:, order]
    weight_before = torch.cumsum(sorted_weights, dim=1) - sorted_weights
    rank = torch.empty_like(weights)
    rank[:, order] = weight_before / weights.sum(dim=1, keepdim=True).clamp(min=torch.finfo(torch.float64).tiny)
    return rank.reshape(batch, 1, height, width)


def radius_rank(mask):
    """Fraction [B, 1, H, W] of a slice's acquired samples that lie closer to the k-space centre."""
    return rank_by(mask, normalised_radius(*mask.shape[-2:]))


def echo_index(mask, num_echoes, centre_echo):
    """Centre-out echo [B, 1, H, W] (long) at which each location is read; meaningful only where `mask` is nonzero."""
    radius_bin = (radius_rank(mask) * num_echoes).floor().long().clamp(max=num_echoes - 1)
    return centre_out_echo_order(num_echoes, centre_echo).to(mask.device)[radius_bin]


def linear_echo_index(mask, num_echoes):
    """Linear echo [B, 1, H, W] (long): echoes sweep the columns (ky) from one edge to the other, rows (kz) across trains.

    Every echo holds an equal share of the samples, so the k-space centre lands near the middle echo (TE ~ ETL/2 * ESP).
    """
    height, width = mask.shape[-2:]
    rows = torch.arange(height, dtype=torch.float64)[:, None]
    columns = torch.arange(width, dtype=torch.float64)[None, :]
    column_bin = (rank_by(mask, columns * height + rows) * num_echoes).floor().long()
    return column_bin.clamp(max=num_echoes - 1)


def multi_tissue_kspace(tissue_coil_images, tissue_echo_signals, echoes):
    """Coil k-space [C, H, W] when each tissue is read with its own echo amplitudes (design option B).

    `tissue_coil_images` [T, C, H, W] complex: each tissue's proton-density coil images. `tissue_echo_signals` [T, ETL]:
    each tissue's echo amplitudes. `echoes` [H, W] long: the echo each location is read at.
    """
    tissue_kspace = fft_2d_img(tissue_coil_images)
    weights = tissue_echo_signals.to(tissue_kspace.real.dtype)[:, echoes]
    return (tissue_kspace * weights[:, None]).sum(dim=0)


def echo_modulation(mask, echo_signal, centre_echo):
    """Weight [B, 1, H, W] of each acquired location, echo_signal[echo] / echo_signal[centre_echo]; 1 where unacquired."""
    signal = echo_signal.to(mask.device)
    relative = (signal / signal[centre_echo])[echo_index(mask, signal.numel(), centre_echo)]
    return torch.where(mask > 0, relative.to(torch.float32), torch.ones((), device=mask.device))


def stepwise_echo_modulation(step_masks, echo_signal, centre_echo):
    """Weight [B, 1, H, W] when each step's disjoint mask in `step_masks` is its own block of trains.

    A train must have its echo order fixed when it is played, so each step ranks only its own samples: every step
    spans all echoes, centre echo on its innermost sample. One step reduces to `echo_modulation`.
    """
    modulation = torch.ones_like(step_masks[0])
    for step_mask in step_masks:
        modulation = torch.where(step_mask > 0, echo_modulation(step_mask, echo_signal, centre_echo), modulation)
    return modulation


@functools.lru_cache(maxsize=None)
def designed_flips_deg(echo_train_length, echo_spacing_s, reference, max_flip_deg):
    """Refocusing flips (degrees) holding `reference`'s echoes at the highest plateau they can reach (prescribed
    signal evolution, activemri.physics.vfa_design). The design takes about a minute for 128 echoes, so it is kept
    on disk under DESIGN_CACHE_DIR, keyed by its arguments."""
    key = (f'v{DESIGN_VERSION}_etl{echo_train_length}_esp{echo_spacing_s * 1e3:g}ms_ref{reference.t1_s * 1e3:g}-{reference.t2_s * 1e3:g}ms'
           f'_max{max_flip_deg:g}deg.json')
    cached = DESIGN_CACHE_DIR / key
    if cached.exists():
        return tuple(json.loads(cached.read_text()))
    plateau = highest_feasible_plateau(echo_train_length, echo_spacing_s, reference.t1_s, reference.t2_s, max_flip_deg)
    flips, _ = prescribe_flips(plateau_target(echo_train_length, plateau), echo_spacing_s, reference.t1_s,
                               reference.t2_s, max_flip_deg)
    flips = tuple(flips.tolist())
    DESIGN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    partial = cached.with_suffix(f'.{os.getpid()}.tmp')
    partial.write_text(json.dumps(flips))
    partial.replace(cached)
    return flips


def designed_train(echo_train_length, echo_spacing_s, reference, max_flip_deg=180.0):
    """A train of `designed_flips_deg`; every echo is read out."""
    flips = designed_flips_deg(echo_train_length, echo_spacing_s, reference, max_flip_deg)
    return EchoTrain(refocusing_flip_deg=flips, echo_spacing_s=echo_spacing_s, skipped_echoes=0,
                     kept_echoes=echo_train_length)


def slice_contrast(condition, fname):
    """The contrast a slice's echo train is looked up by: its knee condition (knee-PD, knee-PDFS), or for brain the
    acquisition in the fastMRI file name (file_brain_AXFLAIR_... -> FLAIR, AXT2 -> T2, AXT1 / AXT1PRE / AXT1POST -> T1)."""
    if condition != 'brain':
        return condition
    match = re.search(r'file_brain_AX([A-Z0-9]+?)(PRE|POST)?_', fname)
    if match is None:
        raise ValueError(f"no brain acquisition in the file name {fname!r}")
    return 'T1' if match.group(1).startswith('T1') else match.group(1)


def step_echo_index(block_mask, num_echoes, ordering, centre_echo):
    """Echo [B, 1, H, W] (long) each location is read at when the block of trains holding `block_mask`'s samples plays
    them in `ordering`. Locations outside the block get the echo their rank among its samples would give them."""
    if ordering == 'linear_ky':
        return linear_echo_index(block_mask, num_echoes)
    return echo_index(block_mask, num_echoes, centre_echo)


def kspace_noise_std(full_kspace):
    """Per-coil thermal-noise std [B, C, 1, 1, 1] (per real or imaginary part) of k-space [B, C, H, W, 2].

    Robust (median absolute deviation) over the acquired samples in the four corners beyond NOISE_CORNER of the
    acquired extent, where the signal is far below the noise. On fastMRI knee this matches the image-background
    estimate to within 4%; brain FLAIR's image background reads ~0.8x lower only because a third of its columns are
    zero-filled."""
    coils = full_kspace.detach()
    valid = coils.abs().sum(dim=(1, 4)) > 0  # [B, H, W]
    height, width = valid.shape[-2:]
    stds = []
    for slice_valid, slice_kspace in zip(valid, coils):
        rows = slice_valid.any(dim=1).nonzero().squeeze(1)
        cols = slice_valid.any(dim=0).nonzero().squeeze(1)
        row_distance = (torch.arange(height, device=coils.device) - height // 2).abs() / ((rows.max() - rows.min() + 1) / 2)
        col_distance = (torch.arange(width, device=coils.device) - width // 2).abs() / ((cols.max() - cols.min() + 1) / 2)
        corner = (row_distance[:, None] > NOISE_CORNER) & (col_distance[None, :] > NOISE_CORNER) & slice_valid
        values = slice_kspace[:, corner].reshape(slice_kspace.shape[0], -1)
        deviation = (values - values.median(dim=1, keepdim=True).values).abs().median(dim=1).values
        stds.append(MAD_TO_STD * deviation)
    return torch.stack(stds).view(*coils.shape[:2], 1, 1, 1)


def slice_noise_seed(fname, slice_id):
    """A stable seed for one slice's simulated thermal noise, so validation and evaluation draw the same noise for the
    same slice in any batch."""
    return zlib.crc32(f'{fname}:{int(slice_id)}'.encode())


@dataclass(frozen=True)
class ScanNoise:
    """One scan's thermal noise: a fixed standard-normal draw per sample, the source's own noise std and the std every
    sample of the simulated scan has (both [B, C, 1, 1, 1]). A location keeps its draw across steps. The draw is zero
    where the source acquired nothing (zero-filled partial-Fourier or extent columns), so those stay recognisably empty."""
    standard_normal: torch.Tensor  # [B, C, H, W, 2]
    source_std: torch.Tensor
    target_std: torch.Tensor

    def added(self, weights):
        """Noise [B, C, H, W, 2] that lifts samples weighted `weights` [B, 1, H, W, 1], which already carry
        weights * source_std of noise, to target_std; samples already above it get none."""
        extra_variance = (self.target_std ** 2 - (weights * self.source_std) ** 2).clamp(min=0)
        return extra_variance.sqrt() * self.standard_normal

    def __getitem__(self, rows):
        return ScanNoise(self.standard_normal[rows], self.source_std[rows], self.target_std[rows])


TISSUE_MODELS = ('representative', 'segmented')
BRAIN_SEGMENTATIONS = ('fsl', 'intensity')
KNEE_SEGMENTATIONS = ('fluid', 'intensity')


@dataclass(frozen=True)
class EchoAcquisition:
    """One forward's echo-train acquisition state: the echo every location is read at (`echoes` [B, 1, H, W] long;
    acquired locations keep theirs, the others hold the latest step's would-be echo), each slice's contrast, the scan's
    thermal noise (a `ScanNoise` or None) and, for the segmented tissue model, each tissue's k-space
    (`tissue_kspace` [B, T, C, H, W, 2], None otherwise). Slicing by rows selects slices."""
    echoes: torch.Tensor
    contrasts: tuple
    noise: object = None
    tissue_kspace: torch.Tensor = None

    def __getitem__(self, rows):
        index = torch.arange(self.echoes.shape[0])[rows].reshape(-1).tolist()
        return EchoAcquisition(self.echoes[index], tuple(self.contrasts[i] for i in index),
                               None if self.noise is None else self.noise[index],
                               None if self.tissue_kspace is None else self.tissue_kspace[index])

    def replace_echoes(self, echoes):
        return EchoAcquisition(echoes, self.contrasts, self.noise, self.tissue_kspace)


class EchoTrainSimulator:
    """Echo-train acquisition of a 2D mask read as one block of trains per sampling step, per slice contrast.

    The calibration centre is read before the first step at the centre echo, so it keeps weight 1 and the sampler's
    first input is the unweighted centre. Each step's new samples are then one block of trains: ranked among
    themselves by `ordering` and read at an echo each. A location keeps the echo of the step that acquired it; a
    location not acquired yet carries the echo the latest step's ranking would give it, which is what a straight-through
    mask gradient there sees. The state is an `EchoAcquisition` (`start`, `after_step`).

    Tissue models: `representative` (option A) weights the whole slice by its contrast's representative tissue,
    W_A = s_A[echo] / s_A[centre]. `segmented` (option B) splits the slice into soft tissue maps p_t and reads each
    tissue with its own echoes, W_t = s_t[echo] / s_t[centre]. Contrasts with a per-volume map cache (`map_caches`)
    take their maps from it: brain FSL maps (activemri.physics.brain_tissue_maps: WM, GM, CSF and the head outside the
    brain) and knee fluid maps (activemri.physics.knee_tissue_maps: fluid only; muscle, cartilage and fat share the
    representative curve); other slices take intensity classes (activemri.physics.tissue_segmentation). Then
    y = W_A k + sum_t (W_t - W_A) F[p_t x], so the unsegmented rest keeps W_A and every tissue keeps its fastMRI
    contrast at the centre echo. Each tissue normalised to its own centre echo also cancels its TR steady state and,
    for FLAIR, the inversion: the echoes are exactly linear in the starting Mz. The reconstructor knows the train but not
    the tissues, so `dc: divide` still divides by W_A, and option B loses information even without noise.

    `observe` turns an acquisition into the k-space the sampler and reconstructor get (module docstring: `dc`,
    `noise_scale`). With the segmented model the source noise is taken as scaled by W_A; the part of it inside the
    tissue terms is reweighted slightly differently, which the top-up ignores.
    """

    def __init__(self, ordering, relative_signals, dc='divide', noise_scale=None, tissue_signals=None,
                 map_caches=None):
        """`relative_signals`: {contrast: (representative echo amplitudes over the centre echo's [ETL], centre echo)}.
        `noise_scale` None (or 0) adds no noise; otherwise (>= 1) every sample's noise std is lifted to noise_scale
        times the source's. `tissue_signals` ({contrast: [T, ETL], each tissue over its own centre echo, darkest
        tissue first, or in its cache's tissue order for a contrast in `map_caches`}) switches on the segmented tissue
        model. `map_caches` ({contrast: `brain_tissue_maps.TissueMapCache`}) supplies those contrasts' maps; their
        slices then need their (file, slice) keys."""
        if ordering not in ORDERINGS:
            raise ValueError(f"echo ordering must be one of {ORDERINGS}, got {ordering!r}")
        if dc not in DC_MODES:
            raise ValueError(f"echo_train.dc must be one of {DC_MODES}, got {dc!r}")
        if noise_scale and noise_scale < 1:
            raise ValueError(f"noise_scale {noise_scale} < 1 would need less noise than the source's W * sigma0")
        if tissue_signals is not None and set(tissue_signals) != set(relative_signals):
            raise ValueError("the segmented tissue model needs tissues for every contrast, got "
                             f"{sorted(tissue_signals)} for {sorted(relative_signals)}")
        self.ordering = ordering
        self.relative_signals = relative_signals
        self.dc = dc
        self.noise_scale = noise_scale or None
        self.tissue_signals = tissue_signals
        self.map_caches = dict(map_caches or {})
        self.mapped_contrasts = set(self.map_caches)

    @classmethod
    def from_config(cls, config):
        """From the `echo_train` config block (configs/config.yaml): one designed train per contrast."""
        spacing_s = config['echo_spacing_ms'] * 1e-3
        reference = Tissue(*(value * 1e-3 for value in config['reference_tissue_ms']))
        tissue_model = config.get('tissue_model', 'representative')
        if tissue_model not in TISSUE_MODELS:
            raise ValueError(f"echo_train.tissue_model must be one of {TISSUE_MODELS}, got {tissue_model!r}")
        brain_segmentation = config.get('brain_segmentation', 'intensity')
        if brain_segmentation not in BRAIN_SEGMENTATIONS:
            raise ValueError(f"echo_train.brain_segmentation must be one of {BRAIN_SEGMENTATIONS}, "
                             f"got {brain_segmentation!r}")
        knee_segmentation = config.get('knee_segmentation', 'intensity')
        if knee_segmentation not in KNEE_SEGMENTATIONS:
            raise ValueError(f"echo_train.knee_segmentation must be one of {KNEE_SEGMENTATIONS}, "
                             f"got {knee_segmentation!r}")
        use_brain_maps = tissue_model == 'segmented' and brain_segmentation == 'fsl'
        use_knee_maps = tissue_model == 'segmented' and knee_segmentation == 'fluid'
        brain_cache = TissueMapCache(config['brain_tissue_cache']) if use_brain_maps else None
        knee_cache = TissueMapCache(config['knee_tissue_cache'], knee_tissue_maps.CACHE_VERSION, knee_tissue_maps.BUILDER,
                                    knee_tissue_maps.FALLBACK) if use_knee_maps else None
        map_caches = {}
        trains, relative_signals, tissue_signals = {}, {}, {}
        for contrast, protocol in config['contrasts'].items():
            length = int(protocol['echo_train_length'])
            if length not in trains:
                trains[length] = designed_train(length, spacing_s, reference, config['max_flip_deg'])
            centre = protocol.get('centre_echo')
            if centre is None:
                if config['ordering'] != 'linear_ky':
                    raise ValueError(f"contrast {contrast!r}: centre_out ordering needs an explicit centre_echo")
                centre = length // 2
            if not 0 <= centre < length:
                raise ValueError(f"contrast {contrast!r}: centre_echo {centre} outside a train of {length} echoes")

            def relative(tissue_ms):
                signal = trains[length].signal(Tissue(*(value * 1e-3 for value in tissue_ms)))
                return signal / signal[centre]

            relative_signals[contrast] = (relative(protocol['tissue_ms']), int(centre))
            if use_brain_maps and contrast in BRIGHTNESS_ORDER:
                brain_tissues = config['brain_tissues']
                tissue_signals[contrast] = torch.stack([
                    relative_signals[contrast][0] if brain_tissues[name][0] is None else relative(brain_tissues[name])
                    for name in BRAIN_MAP_TISSUES])
                map_caches[contrast] = brain_cache
            elif use_knee_maps and contrast in knee_tissue_maps.MAPPED_CONTRASTS:
                tissue_signals[contrast] = torch.stack([relative(config['knee_tissues'][name])
                                                        for name in knee_tissue_maps.TISSUES])
                map_caches[contrast] = knee_cache
            elif tissue_model == 'segmented':
                tissues = protocol.get('tissues')
                if not tissues:
                    raise ValueError(f"contrast {contrast!r}: the segmented tissue model needs its `tissues`")
                tissue_signals[contrast] = torch.stack([relative_signals[contrast][0] if t1 is None else relative((t1, t2))
                                                        for _, t1, t2 in tissues])
        return cls(config['ordering'], relative_signals, dc=config.get('dc', 'divide'),
                   noise_scale=config.get('noise_scale'), tissue_signals=tissue_signals or None, map_caches=map_caches)

    def scan_noise(self, full_kspace, seeds=None):
        """A `ScanNoise` for `full_kspace` [B, C, H, W, 2], or None without noise. `seeds` (an int per slice, e.g.
        `slice_noise_seed`) fix each slice's draw whatever batch it is in; None draws from the global generator."""
        if self.noise_scale is None:
            return None
        source_std = kspace_noise_std(full_kspace)
        acquired = (full_kspace.abs().sum(dim=(1, 4), keepdim=True) > 0).to(full_kspace.dtype)
        shape, device, dtype = full_kspace.shape, full_kspace.device, full_kspace.dtype
        if seeds is None:
            draw = torch.randn(shape, device=device, dtype=dtype)
        else:
            draw = torch.stack([torch.randn(shape[1:], generator=torch.Generator(device=device).manual_seed(int(seed)),
                                            device=device, dtype=dtype) for seed in seeds])
        return ScanNoise(acquired * draw, source_std, self.noise_scale * source_std)

    def tissue_maps(self, full_kspace, contrasts, slices=None):
        """Soft tissue maps [B, T, H, W] (T = the most tissues of any contrast; missing tissues are zero): cached
        maps for the contrasts in `map_caches` (looked up by `slices`, a (file name, slice index) per slice), intensity
        classes for the rest."""
        counts = [self.tissue_signals[name].shape[0] for name in contrasts]
        maps = torch.zeros(full_kspace.shape[0], max(counts), *full_kspace.shape[2:4], device=full_kspace.device)
        mapped = [i for i, name in enumerate(contrasts) if name in self.mapped_contrasts]
        if mapped:
            if slices is None:
                raise ValueError("cached tissue maps are looked up by slice: pass each slice's (file, slice index)")
            for i in mapped:
                cached = self.map_caches[contrasts[i]].maps(*slices[i], image_shape=tuple(maps.shape[-2:]))
                maps[i, :cached.shape[0]] = torch.from_numpy(cached).to(maps.device)
        rest = [i for i in range(len(contrasts)) if i not in mapped]
        if rest:
            anatomies = ['knee' if contrasts[i].startswith('knee') else 'brain' for i in rest]
            classes = soft_tissue_maps(full_kspace[rest], anatomies, [counts[i] for i in rest])
            maps[rest, :classes.shape[1]] = classes
        return maps

    def tissue_kspace(self, full_kspace, contrasts, slices=None, maps=None):
        """Each segmented tissue's coil k-space [B, T, C, H, W, 2], F[p_t x], from `maps` [B, T, H, W] when given
        (e.g. to compare candidate maps) or else `tissue_maps`; None for the representative model."""
        if self.tissue_signals is None:
            return None
        if maps is None:
            maps = self.tissue_maps(full_kspace, contrasts, slices)
        maps = maps.to(full_kspace.dtype)
        coil_images = ifft_2d_img(torch.view_as_complex(full_kspace.contiguous()))  # [B, C, H, W]
        return torch.view_as_real(fft_2d_img(maps[:, :, None] * coil_images[:, None]))

    def start(self, full_kspace, contrasts, noise_seeds=None, slices=None, maps=None):
        """The acquisition before the first step: every location at its contrast's centre echo (weight 1), the scan's
        noise (`scan_noise`) and the tissue k-spaces (`tissue_kspace`; `slices` for cached maps, or explicit `maps`)."""
        self._check_contrasts(contrasts)
        batch, height, width = full_kspace.shape[0], full_kspace.shape[2], full_kspace.shape[3]
        centres = torch.tensor([self.relative_signals[name][1] for name in contrasts], device=full_kspace.device)
        echoes = centres.view(-1, 1, 1, 1).expand(batch, 1, height, width).clone()
        return EchoAcquisition(echoes, tuple(contrasts), self.scan_noise(full_kspace, noise_seeds),
                               self.tissue_kspace(full_kspace, contrasts, slices, maps))

    def block_echoes(self, block_mask, contrasts):
        """Echo [B, 1, H, W] (long) of every location when `block_mask`'s samples are one block of trains."""
        self._check_contrasts(contrasts)
        echoes = torch.empty(block_mask.shape, device=block_mask.device, dtype=torch.long)
        for contrast in set(contrasts):
            rows = [i for i, name in enumerate(contrasts) if name == contrast]
            relative, centre = self.relative_signals[contrast]
            echoes[rows] = step_echo_index(block_mask[rows], relative.numel(), self.ordering, centre).to(block_mask.device)
        return echoes

    def block_weights(self, block_mask, contrasts):
        """Representative weight [B, 1, H, W] of every location when `block_mask`'s samples are one block of trains."""
        return self.weights(EchoAcquisition(self.block_echoes(block_mask, contrasts), tuple(contrasts)))

    def after_step(self, acquisition, acquired_before, acquired_after):
        """The acquisition once a step has acquired `acquired_after` - `acquired_before` (both detached, binary):
        earlier acquisitions keep their echoes, every other location is ranked within this step's block."""
        block = (acquired_after - acquired_before).clamp(min=0)
        echoes = torch.where(acquired_before > 0, acquisition.echoes,
                             self.block_echoes(block, acquisition.contrasts))
        return acquisition.replace_echoes(echoes)

    def at_calibration(self, acquisition):
        """The acquisition with every location at its contrast's centre echo: what the calibration (and the
        sensitivity estimate) reads, whatever the steps did since."""
        centres = torch.tensor([self.relative_signals[name][1] for name in acquisition.contrasts],
                               device=acquisition.echoes.device)
        return acquisition.replace_echoes(centres.view(-1, 1, 1, 1).expand_as(acquisition.echoes).clone())

    def weights(self, acquisition):
        """The representative tissue's weights W_A [B, 1, H, W] at the acquisition's echoes (what `dc: divide` divides by)."""
        weights = torch.empty(acquisition.echoes.shape, device=acquisition.echoes.device)
        for contrast in set(acquisition.contrasts):
            rows = [i for i, name in enumerate(acquisition.contrasts) if name == contrast]
            weights[rows] = self.relative_signals[contrast][0].to(weights)[acquisition.echoes[rows]]
        return weights

    def observe(self, full_kspace, acquisition):
        """The coil k-space [B, C, H, W, 2] the sampler and reconstructor get when the scan reads `full_kspace` as
        `acquisition` says: y = W_A k [+ sum_t (W_t - W_A) F[p_t x]] + n, divided by W_A when the reconstructor knows
        the train (`dc: divide`)."""
        weights = self.weights(acquisition).unsqueeze(-1).to(full_kspace.dtype)  # [B, 1, H, W, 1]
        measured = full_kspace * weights
        if self.tissue_signals is not None and acquisition.tissue_kspace is not None:
            measured = measured + (self._tissue_excess(acquisition, weights) * acquisition.tissue_kspace).sum(dim=1)
        if acquisition.noise is not None:
            measured = measured + acquisition.noise.added(weights)
        return measured / weights if self.dc == 'divide' else measured

    def _tissue_excess(self, acquisition, weights):
        """W_t - W_A [B, T, 1, H, W, 1] at the acquisition's echoes."""
        tissues = acquisition.tissue_kspace.shape[1]
        excess = torch.zeros(acquisition.echoes.shape[0], tissues, *acquisition.echoes.shape[1:],
                             device=weights.device, dtype=weights.dtype)
        for contrast in set(acquisition.contrasts):
            rows = [i for i, name in enumerate(acquisition.contrasts) if name == contrast]
            signals = self.tissue_signals[contrast].to(weights)  # [T_c, ETL]
            echoes = acquisition.echoes[rows, 0]  # [R, H, W]
            representative = weights[rows][:, 0, ..., 0]  # [R, H, W]
            excess[rows, :signals.shape[0], 0] = signals[:, echoes].transpose(0, 1) - representative[:, None]
        return excess.unsqueeze(-1)

    def _check_contrasts(self, contrasts):
        unknown = set(contrasts) - set(self.relative_signals)
        if unknown:
            raise KeyError(f"no echo train configured for contrast(s) {sorted(unknown)}; "
                           f"configured: {sorted(self.relative_signals)}")


def top_up_noise(modulated_kspace, modulation, noise_std, generator=None):
    """Add complex white noise so locations damped by `modulation` < 1 keep the source's noise level `noise_std`.

    The source k-space already holds noise of std `noise_std`; scaling by `modulation` scales that noise too, so
    sqrt(1 - modulation^2) * noise_std of fresh noise restores it. Locations amplified (modulation > 1) keep their
    amplified noise. `noise_std` is per real/imaginary part and broadcasts against the k-space.
    """
    extra_std = torch.sqrt((1 - modulation ** 2).clamp(min=0)) * noise_std
    shape, device = modulated_kspace.shape, modulated_kspace.device
    real = torch.randn(shape, generator=generator, device=device)
    imaginary = torch.randn(shape, generator=generator, device=device)
    return modulated_kspace + extra_std * torch.complex(real, imaginary).to(modulated_kspace.dtype)
