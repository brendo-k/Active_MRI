"""In-plane rotation of a multicoil slice by a small angle, without interpolating k-space.

The coil images are rotated about pixel N // 2 (the image origin of the centred FFT, so DC stays at index N // 2) with
the three-shear Fourier rotation on a zero-padded grid: each shear is a per-line Fourier phase ramp, exact for
band-limited data, and the padding (as wide as the largest shift) stops content from wrapping around. The result is
cropped back to the grid.

Two things would otherwise tell a sampler how the slice was turned:
- the image corners that the rotation brings in from outside the field of view are empty, while the rest of the field of
  view holds noise. They are filled with complex Gaussian noise drawn with the slice's own coil covariance, estimated
  from the outer part of its acquired k-space (`coil_noise_covariance`), from a fixed per-slice seed;
- the acquired rectangle, once rotated, has empty corners. After the FFT everything outside `fixed_region` is zeroed:
  the acquired rectangle intersected with its own rotations by every angle in [-max_deg, max_deg], which does not depend
  on the slice's angle, so the zero pattern and the sampling budget over the acquired region are the same at any angle.

Angle 0 skips the rotation and only applies the region. A positive angle turns the displayed image (row 0 at the top)
counter-clockwise, as `torch.rot90(x, 1, (-2, -1))` does.
"""
import functools
import zlib

import numpy as np
import torch

from activemri.utils.image_processing import fft_2d_img, ifft_2d_img

REGION_ANGLE_STEP_DEG = 0.25
NOISE_REGION_FRACTION = 0.75
PAD_MARGIN = 8


def slice_seed(file_name: str, slice_id: int) -> int:
    return zlib.crc32(f'{file_name}:{int(slice_id)}'.encode())


def slice_angle(file_name: str, slice_id: int, max_deg: float) -> float:
    """A fixed angle, uniform in [-max_deg, max_deg], for one slice: the same in every epoch, worker and process."""
    return float(np.random.default_rng(slice_seed(file_name, slice_id)).uniform(-max_deg, max_deg))


def acquired_box(kspace: torch.Tensor):
    """(first row, last row, first column, last column) of k-space holding data in any coil; kspace is complex [C, H, W]."""
    energy = kspace.abs().sum(0) > 0
    rows = torch.nonzero(energy.any(1)).squeeze(1)
    cols = torch.nonzero(energy.any(0)).squeeze(1)
    return int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])


def _centred_coordinates(height, width):
    rows = torch.arange(height, dtype=torch.float64)[:, None] - height // 2
    cols = torch.arange(width, dtype=torch.float64)[None, :] - width // 2
    return rows, cols


def _turned(rows, cols, angle_deg):
    """Grid coordinates (rows down, columns right) turned by angle_deg, counter-clockwise as displayed."""
    cos, sin = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    return cos * rows - sin * cols, sin * rows + cos * cols


@functools.lru_cache(maxsize=64)
def fixed_region(shape: tuple, box: tuple, max_deg: float) -> torch.Tensor:
    """Bool [H, W]: grid points whose position turned by every angle in [-max_deg, max_deg] stays inside `box`."""
    height, width = shape
    r0, r1, c0, c1 = box
    rows, cols = _centred_coordinates(height, width)
    lo_r, hi_r = r0 - height // 2 - 0.5, r1 - height // 2 + 0.5
    lo_c, hi_c = c0 - width // 2 - 0.5, c1 - width // 2 + 0.5
    region = torch.ones(shape, dtype=torch.bool)
    steps = max(1, int(np.ceil(2 * max_deg / REGION_ANGLE_STEP_DEG)))
    for angle in np.linspace(-max_deg, max_deg, steps + 1):
        turned_r, turned_c = _turned(rows, cols, angle)
        region &= (turned_r >= lo_r) & (turned_r <= hi_r) & (turned_c >= lo_c) & (turned_c <= hi_c)
    return region


@functools.lru_cache(maxsize=256)
def outside_field_of_view(size: int, angle_deg: float) -> torch.Tensor:
    """Bool [N, N]: pixels of the turned image whose source lies outside the original N x N field of view."""
    rows, cols = _centred_coordinates(size, size)
    source_r, source_c = _turned(rows, cols, -angle_deg)
    low, high = -(size // 2) - 0.5, size // 2 - 0.5
    return (source_r < low) | (source_r > high) | (source_c < low) | (source_c > high)


def _shear(image: torch.Tensor, amount: torch.Tensor, along: int) -> torch.Tensor:
    """Shift every line of `image` [..., M, M] along axis `along` by `amount` (one value per line, pixels)."""
    frequencies = torch.fft.fftfreq(image.shape[along], dtype=torch.float64)
    if along == -1:
        phase = amount[:, None] * frequencies[None, :]
    else:
        phase = frequencies[:, None] * amount[None, :]
    ramp = torch.polar(torch.ones_like(phase), -2 * np.pi * phase).to(image.dtype)
    return torch.fft.ifft(torch.fft.fft(image, dim=along) * ramp, dim=along)


def rotate_images(images: torch.Tensor, angle_deg: float) -> torch.Tensor:
    """Rotate complex images [..., N, N] about pixel N // 2 by `angle_deg` (counter-clockwise as displayed)."""
    size = images.shape[-1]
    if images.shape[-2] != size or size % 2:
        raise ValueError(f'rotate_images needs an even square grid, got {tuple(images.shape[-2:])}')
    theta = np.radians(angle_deg)
    alpha, beta = -np.tan(theta / 2), np.sin(theta)
    # how far content leaves the N x N box after each shear: |x1|, |y2| and the final |x3| over half the grid, minus 1
    excess = max(abs(alpha), abs(beta) * (1 + abs(alpha)), abs(np.cos(theta)) + abs(np.sin(theta)) - 1)
    pad = int(np.ceil(size / 2 * excess)) + PAD_MARGIN
    padded_size = size + 2 * pad
    padded = torch.zeros(*images.shape[:-2], padded_size, padded_size, dtype=images.dtype)
    padded[..., pad:pad + size, pad:pad + size] = images
    centre = pad + size // 2
    up = centre - torch.arange(padded_size, dtype=torch.float64)       # y of each row, y up
    right = torch.arange(padded_size, dtype=torch.float64) - centre    # x of each column
    padded = _shear(padded, alpha * up, along=-1)                      # x' = x + alpha y
    padded = _shear(padded, -beta * right, along=-2)                   # y' = y + beta x (rows run down)
    padded = _shear(padded, alpha * up, along=-1)
    return padded[..., pad:pad + size, pad:pad + size]


def coil_noise_covariance(kspace: torch.Tensor, box: tuple) -> torch.Tensor:
    """[C, C] coil covariance of the acquired k-space samples beyond NOISE_REGION_FRACTION of the box's half-width on
    either axis, where the signal is weak (an upper bound on the noise; the centred FFT is orthonormal, so image-domain
    noise has the same covariance)."""
    height, width = kspace.shape[-2:]
    r0, r1, c0, c1 = box
    rows, cols = _centred_coordinates(height, width)
    centre_r, centre_c = (r0 + r1) / 2 - height // 2, (c0 + c1) / 2 - width // 2
    half_r, half_c = (r1 - r0) / 2, (c1 - c0) / 2
    outer = ((rows - centre_r).abs() > NOISE_REGION_FRACTION * half_r) | ((cols - centre_c).abs() > NOISE_REGION_FRACTION * half_c)
    inside = (rows >= r0 - height // 2) & (rows <= r1 - height // 2) & (cols >= c0 - width // 2) & (cols <= c1 - width // 2)
    samples = kspace[:, outer & inside].to(torch.complex128)
    return samples @ samples.conj().T / samples.shape[1]


def correlated_noise(covariance: torch.Tensor, shape: tuple, seed: int, dtype) -> torch.Tensor:
    """Complex Gaussian noise [C, *shape] with coil covariance `covariance`, from `seed`."""
    coils = covariance.shape[0]
    generator = torch.Generator().manual_seed(int(seed))
    white = torch.randn(coils, int(np.prod(shape)), dtype=torch.complex128, generator=generator)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    colour = eigenvectors * eigenvalues.clamp(min=0).sqrt()
    return (colour.to(torch.complex128) @ white).reshape(coils, *shape).to(dtype)


def rotate_kspace(kspace: torch.Tensor, angle_deg: float, max_deg: float, seed: int = 0) -> torch.Tensor:
    """Complex centred k-space [C, H, W] of the slice rotated by `angle_deg`, the rotated-in image corners filled with
    the slice's noise (from `seed`), zero outside `fixed_region`."""
    box = acquired_box(kspace)
    region = fixed_region(tuple(kspace.shape[-2:]), box, float(max_deg))
    if angle_deg != 0:
        images = rotate_images(ifft_2d_img(kspace), angle_deg)
        corners = outside_field_of_view(images.shape[-1], float(angle_deg))
        noise = correlated_noise(coil_noise_covariance(kspace, box), (int(corners.sum()),), seed, images.dtype)
        images[:, corners] = noise
        kspace = fft_2d_img(images)
    return kspace * region.to(kspace.dtype)


def rotate_map(x: torch.Tensor, angle_deg: float, mode: str = 'bilinear', padding_mode: str = 'zeros') -> torch.Tensor:
    """A real map x [..., H, W] (a sampling density, a mask, draw thresholds) turned about (H // 2, W // 2) by
    `angle_deg`, counter-clockwise as displayed, by interpolation (`torch.nn.functional.grid_sample`).

    Rotating the coil images by an angle rotates their centred k-space by the same angle in the same sense, so this is
    the map-domain counterpart of `rotate_kspace` for anything defined on the k-space grid."""
    height, width = x.shape[-2:]
    rows, cols = _centred_coordinates(height, width)
    source_r, source_c = _turned(rows, cols, -angle_deg)
    grid = torch.stack([(source_c + width // 2) / (width - 1) * 2 - 1,
                        (source_r + height // 2) / (height - 1) * 2 - 1], dim=-1).to(x.device, torch.float32)
    flat = x.reshape(-1, 1, height, width).float()
    turned = torch.nn.functional.grid_sample(flat, grid.expand(flat.shape[0], -1, -1, -1), mode=mode,
                                             padding_mode=padding_mode, align_corners=True)
    return turned.reshape(x.shape).to(x.dtype)
