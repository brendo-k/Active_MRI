"""Mask draws whose spacing follows a per-slice kernel (sampler.selection=kernel_halftone).

A mask s is a halftone of a sampling density p: for a linear multicoil model its aliasing energy is (s - p)' W (s - p), W the
convolution with w(dk) = sum_cc' |FFT(S_c conj(S_c'))(dk)|^2 of the coil maps S, zeroed outside the object's support
(Levine & Hargreaves, IEEE TMI 2018, arXiv 1710.07837). `greedy_halftone` adds, one at a time, the free location where the
field w * (s - p) is lowest. The density stays the sampler's; the kernel only decides which nearby locations avoid each
other. Kernels are cropped to +-KERNEL_RADIUS px, scaled to w(0) = 1 and stored centred, [2R + 1, 2R + 1].
"""
from pathlib import Path

import numba
import numpy as np
import torch

KERNEL_RADIUS = 20
FIELD_JITTER = 0.1  # x w(0): uniform field noise, fresh per slice in training so draws differ, one fixed map in evaluation
EVAL_JITTER_SEED = 20261224


def spacing_kernel(maps):
    """[B, 2R + 1, 2R + 1] float32 spacing kernels of coil maps [B, C, H, W] (complex, already zeroed outside the support)."""
    batch, coils, height, width = maps.shape
    total = torch.zeros(batch, height, width, device=maps.device)
    for first in range(coils):
        power = torch.fft.fft2(maps[:, first:first + 1] * maps[:, first:].conj()).abs() ** 2
        weights = torch.full((coils - first,), 2.0, device=maps.device)
        weights[0] = 1
        total += (power * weights[None, :, None, None]).sum(1)
    offsets = torch.arange(-KERNEL_RADIUS, KERNEL_RADIUS + 1, device=maps.device)
    return (total / total[:, :1, :1])[:, (offsets % height)[:, None], (offsets % width)[None]].float()


def _initial_field(windows, probabilities):
    """-(w * p) on the torus, [B, H, W] float64: the field of a mask that so far agrees with p nowhere it is not p."""
    _, height, width = probabilities.shape
    offsets = torch.arange(-KERNEL_RADIUS, KERNEL_RADIUS + 1, device=probabilities.device)
    kernels = torch.zeros_like(probabilities)
    kernels[:, (offsets % height)[:, None], (offsets % width)[None]] = windows.to(probabilities.dtype)
    return -torch.fft.ifft2(torch.fft.fft2(probabilities) * torch.fft.fft2(kernels)).real


@numba.njit(cache=True)
def _row_minimum(field, blocked, row):
    lowest, column = np.inf, -1
    for x in range(field.shape[1]):
        if not blocked[row, x] and field[row, x] < lowest:
            lowest, column = field[row, x], x
    return lowest, column


@numba.njit(cache=True)
def _greedy(field, blocked, kernel, count):
    """`count` picks, each the unblocked location with the lowest field, whose kernel then raises the field around it."""
    height, width = field.shape
    side = kernel.shape[0]
    radius = side // 2
    taken = np.zeros((height, width), np.bool_)
    lowest, column = np.empty(height), np.empty(height, np.int64)
    for row in range(height):
        lowest[row], column[row] = _row_minimum(field, blocked, row)
    for _ in range(count):
        y = int(np.argmin(lowest))
        x = column[y]
        if x < 0:
            break
        taken[y, x] = blocked[y, x] = True
        for i in range(side):
            row = (y + i - radius) % height
            stale = False
            for j in range(side):
                col = (x + j - radius) % width
                field[row, col] += kernel[i, j]
                if col == column[row]:
                    stale = True
            if stale:
                lowest[row], column[row] = _row_minimum(field, blocked, row)
            else:
                for j in range(side):
                    col = (x + j - radius) % width
                    if not blocked[row, col] and field[row, col] < lowest[row]:
                        lowest[row], column[row] = field[row, col], col
    return taken


@numba.njit(parallel=True, cache=True)
def _greedy_batch(fields, blocked, kernels, counts):
    taken = np.empty(fields.shape, np.bool_)
    for i in numba.prange(len(fields)):
        taken[i] = _greedy(fields[i], blocked[i], kernels[i], counts[i])
    return taken


@torch.no_grad()
def greedy_halftone(windows, probabilities, available, counts, jitter):
    """[B, H, W] bool: exactly counts[b] new samples per slice, all where `available` and p > 0. `windows` [B, 2R + 1, 2R + 1],
    `probabilities` and `available` [B, H, W], `counts` [B] whole numbers, `jitter` [B or 1, H, W] added to the field."""
    if min(probabilities.shape[-2:]) < windows.shape[-1]:
        raise ValueError(f"a {tuple(probabilities.shape[-2:])} grid is smaller than the {windows.shape[-1]} px kernel")
    available = (available > 0) & (probabilities > 0)
    p = probabilities.double() * available
    field = _initial_field(windows.to(p.device), p) + jitter.to(p.device, p.dtype)
    counts = counts.long().cpu().numpy()
    room = available.flatten(1).sum(1).cpu().numpy()
    if (counts > room).any() or (counts < 0).any():
        raise ValueError(f"budgets {counts.tolist()} do not fit the free locations {room.tolist()}")
    taken = _greedy_batch(np.ascontiguousarray(field.cpu().numpy()), np.ascontiguousarray((~available).cpu().numpy()),
                          np.ascontiguousarray(windows.double().cpu().numpy()), counts)
    return torch.from_numpy(taken).to(probabilities.device)


def thresholds_given_draw(probabilities, taken, uniform):
    """Thresholds u with (p > u) == taken: u ~ U(0, p) where taken, U(p, 1) elsewhere, from `uniform` ~ U(0, 1). That is
    a coin flip's threshold given its outcome, so the straight-through gradient is formed as for the other draws."""
    p, uniform = probabilities.detach(), uniform.clamp(max=1 - 1e-6)
    return torch.where(taken, p * uniform, p + (1 - p) * uniform)


def evaluation_jitter(shape):
    """The one [1, H, W] jitter map every evaluation draw uses."""
    return FIELD_JITTER * torch.rand((1, *shape), generator=torch.Generator().manual_seed(EVAL_JITTER_SEED))


class SpacingKernels:
    """Each slice's kernel, read from one .npz: `keys` ('<file name>:<slice index>'), `rows` (each key's kernel) and
    `windows` [N, 2R + 1, 2R + 1] (scripts/data/build_spacing_kernels.py)."""

    def __init__(self, path):
        self.path = Path(path)
        with np.load(self.path) as stored:
            self.windows = torch.from_numpy(stored['windows'])
            self.rows = dict(zip(stored['keys'].tolist(), stored['rows'].tolist()))

    def batch(self, fnames, slice_ids):
        keys = [f'{Path(fname).name}:{int(slice_id)}' for fname, slice_id in zip(fnames, slice_ids)]
        missing = [key for key in keys if key not in self.rows]
        if missing:
            raise KeyError(f'{self.path} has no spacing kernel for {missing}')
        return self.windows[[self.rows[key] for key in keys]]
