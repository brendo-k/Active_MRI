"""Blue-noise threshold maps (Ulichney's void-and-cluster, 1993) for spaced mask draws.

`blue_noise_thresholds(shape)` ranks every location of a toroidal grid so that, for any level t, the locations ranked
below t * N are spread as evenly as possible. Thresholding a probability map p against it (p > T) therefore gives a
mask whose local density follows p, like a coin flip per location, but with neighbouring samples kept apart. Every
value of T occurs once, so a uniformly random shift of the map leaves each location's threshold U(0, 1).
"""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

BLUE_NOISE_SEED = 20261210
CLUSTER_SIGMA = 1.5  # px; Ulichney's filter width
INITIAL_DENSITY = 0.1
CACHE_DIR = Path(os.environ.get('SEQMRI_CACHE_DIR', Path.home() / '.cache' / 'seqmri'))


def _window(sigma):
    radius = int(np.ceil(3 * sigma))
    offsets = np.arange(-radius, radius + 1)
    dy, dx = np.meshgrid(offsets, offsets, indexing='ij')
    return dy.ravel(), dx.ravel(), np.exp(-(dy ** 2 + dx ** 2).ravel() / (2 * sigma ** 2))


class _Energy:
    """Toroidal Gaussian-filtered density of a binary pattern, updated one location at a time."""

    def __init__(self, shape, sigma):
        self.shape = shape
        self.dy, self.dx, self.weights = _window(sigma)
        self.values = np.zeros(shape)

    def add(self, index, sign):
        row, col = divmod(int(index), self.shape[1])
        self.values[(row + self.dy) % self.shape[0], (col + self.dx) % self.shape[1]] += sign * self.weights


def _tightest_cluster(energy, pattern):
    return int(np.argmax(np.where(pattern, energy.values, -np.inf)))


def _largest_void(energy, pattern):
    return int(np.argmin(np.where(pattern, np.inf, energy.values)))


@lru_cache(maxsize=8)
def _ranks(shape, seed, sigma):
    """The void-and-cluster rank of every location; about 30 s at 320 x 320, so ranks are cached on disk."""
    path = CACHE_DIR / f'blue_noise_{shape[0]}x{shape[1]}_seed{seed}_sigma{sigma:g}.npy'
    if path.exists():
        return np.load(path)
    ranks = _void_and_cluster(shape, seed, sigma)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f'.{os.getpid()}.npy')
        np.save(temporary, ranks)
        temporary.replace(path)
    except OSError:
        pass
    return ranks


def _void_and_cluster(shape, seed, sigma):
    height, width = shape
    total = height * width
    rng = np.random.default_rng(seed)
    pattern = np.zeros(shape, dtype=bool)
    initial = max(1, int(round(INITIAL_DENSITY * total)))
    pattern.flat[rng.choice(total, initial, replace=False)] = True
    energy = _Energy(shape, sigma)
    for index in np.flatnonzero(pattern):
        energy.add(index, +1)

    while True:
        cluster = _tightest_cluster(energy, pattern)
        pattern.flat[cluster] = False
        energy.add(cluster, -1)
        void = _largest_void(energy, pattern)
        pattern.flat[void] = True
        energy.add(void, +1)
        if void == cluster:
            break

    ranks = np.empty(total, dtype=np.int64)
    removing, removing_energy = pattern.copy(), _Energy(shape, sigma)
    removing_energy.values = energy.values.copy()
    for rank in range(initial - 1, -1, -1):
        cluster = _tightest_cluster(removing_energy, removing)
        removing.flat[cluster] = False
        removing_energy.add(cluster, -1)
        ranks[cluster] = rank
    for rank in range(initial, total):
        void = _largest_void(energy, pattern)
        pattern.flat[void] = True
        energy.add(void, +1)
        ranks[void] = rank
    return ranks.reshape(shape)


def blue_noise_thresholds(shape, seed=BLUE_NOISE_SEED, sigma=CLUSTER_SIGMA):
    """[H, W] float32 thresholds in (0, 1), each (rank + 0.5) / N of a void-and-cluster ordering, so a uniform shift
    keeps every location U(0, 1) (over the N values). Deterministic in (shape, seed, sigma); cached per process."""
    ranks = _ranks(tuple(int(s) for s in shape), seed, sigma)
    return torch.from_numpy((ranks + 0.5) / ranks.size).float()


def nested_step_threshold(base, consumed):
    """A later step's thresholds from one blue-noise map `base` [B, 1, H, W]: `consumed` is each location's cumulative
    probability of having been taken by the earlier steps, P_k = P_{k-1} + p_k (1 - P_{k-1}). A location still free has
    base >= consumed, so (base - consumed) / (1 - consumed) is U(0, 1) given that, and the step takes it with probability
    p_k exactly; the steps together threshold the same map, so each step fills the gaps the earlier ones left."""
    return ((base - consumed) / (1 - consumed).clamp(min=1e-6)).clamp(0, 1)


def shifted(thresholds, shifts):
    """[B, 1, H, W]: `thresholds` [H, W] rolled (with wrap) by each slice's (row, column) shift in `shifts` [B, 2]."""
    return torch.stack([torch.roll(thresholds, (int(dy), int(dx)), dims=(0, 1)) for dy, dx in shifts]).unsqueeze(1)
