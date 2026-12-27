"""Emulated single-coil knee for the SeqMRI paper replication.

Emulation (fastMRI's ESC, Tygert & Zbontar, arXiv 1811.08026): per slice, complex coil weights w fitted by least squares
so that sum_c w_c x_c matches the RSS image; the ESC k-space is the centred orthonormal FFT of that image.

Storage: per volume, `<root>/<split>/<file>.npy` with shape (slices, CROP, CROP) complex64: the centred CROP x CROP block
of the 640 x W ESC k-space (rows (640 - CROP) // 2, cols (W - CROP) // 2; every W is even). Its array centre is the full
array's centre, so scipy.ndimage.rotate (which turns about the array centre) acts on it as on the full array inside the
128 crop (`scripts/seqmri_paper/build_esc_knee.py check-rotation`: relative difference <= 5e-11).

Loading follows cf503ae activemri/data/real_knee_data.py: optional ndimage.rotate of (re, im) k-space (cubic spline,
reshape=False, mode='nearest'), centre crop to 128 x 128, ifftshift (DC to [0, 0]), target = ifftshift(ifft2(k)), both
divided by one constant. Angles: np.random.seed(42), uniform in ±15° over the dataset order, train/val/test alike.
"""
from pathlib import Path

import numpy as np
import scipy.ndimage as ndimage
import torch
from torch.utils.data import Dataset

CROP = 192
IMAGE = 128
SPLITS = Path(__file__).parent / 'splits'


def ifft2c(kspace):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace, axes=(-2, -1)), norm='ortho'), axes=(-2, -1))


def fft2c(image):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image, axes=(-2, -1)), norm='ortho'), axes=(-2, -1))


def esc_slice(coil_kspace):
    """coil_kspace (C, H, W) complex -> (ESC k-space (H, W) complex64, stats dict)."""
    images = ifft2c(coil_kspace.astype(np.complex128))
    rss = np.sqrt((np.abs(images) ** 2).sum(axis=0))
    design = images.reshape(images.shape[0], -1).T
    weights, *_ = np.linalg.lstsq(design, rss.ravel().astype(np.complex128), rcond=None)
    esc = (design @ weights).reshape(rss.shape)
    energy = (np.abs(esc) ** 2).sum()
    stats = {
        'imag_share': float((esc.imag ** 2).sum() / energy),
        'fit_rel_residual': float(np.linalg.norm(np.abs(esc) - rss) / np.linalg.norm(rss)),
    }
    kspace = fft2c(esc)
    stats['mean_abs_k'] = float(np.abs(kspace).mean())
    return kspace.astype(np.complex64), stats


def centre_block(kspace, size=CROP):
    h, w = kspace.shape[-2:]
    assert h % 2 == 0 and w % 2 == 0, (h, w)
    r, c = (h - size) // 2, (w - size) // 2
    return kspace[..., r:r + size, c:c + size]


def split_files(split, source_dir):
    if split == 'train':
        return sorted(p.name for p in Path(source_dir).glob('*.h5'))
    return sorted(line.strip() for line in (SPLITS / f'{split}.txt').read_text().splitlines() if line.strip())


def rotate_kspace(block, angle):
    stacked = np.stack([block.real, block.imag], axis=-1)
    turned = ndimage.rotate(stacked, angle, reshape=False, mode='nearest')
    return turned[..., 0] + 1j * turned[..., 1]


def paper_angles(n):
    np.random.seed(42)
    return np.random.random(n) * 30 - 15


class ESCKnee(Dataset):
    """Items: kspace (128, 128, 2) float32 with DC at [0, 0]; target |image| (1, 128, 128); index."""

    def __init__(self, root, split, norm, rotate=False, angles=None, volumes=None):
        self.root = Path(root) / split
        files = sorted(p.stem for p in self.root.glob('*.npy'))
        if volumes is not None:
            files = files[:volumes]
        self.examples = [(vi, s) for vi, f in enumerate(files) for s in range(self._volume(f).shape[0])]
        self.files = files
        self.norm = float(norm)
        if angles is not None:
            self.angles = np.broadcast_to(np.asarray(angles, dtype=np.float64), (len(self.examples),)).copy()
        elif rotate:
            self.angles = paper_angles(len(self.examples))
        else:
            self.angles = np.zeros(len(self.examples))

    def _volume(self, file):
        """Opened per read: holding all 973 memmaps exceeds a 1,024 open-file limit, and pickling them to spawned
        loader workers copies the whole set."""
        return np.load(self.root / f'{file}.npy', mmap_mode='r')

    def __len__(self):
        return len(self.examples)

    def meta(self, i):
        vi, s = self.examples[i]
        return self.files[vi], s, float(self.angles[i])

    def __getitem__(self, i):
        vi, s = self.examples[i]
        block = np.asarray(self._volume(self.files[vi])[s])
        if self.angles[i] != 0:
            block = rotate_kspace(block, self.angles[i])
        k = centre_block(block, IMAGE)
        k = np.fft.ifftshift(k) / self.norm
        target = np.abs(np.fft.ifftshift(np.fft.ifft2(k)))
        kspace = torch.from_numpy(np.stack([k.real, k.imag], axis=-1).astype(np.float32))
        return kspace, torch.from_numpy(target.astype(np.float32))[None], i
