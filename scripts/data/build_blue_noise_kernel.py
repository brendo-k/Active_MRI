"""A generic spacing kernel for sampler.selection=kernel_halftone: one Gaussian for every slice.

Cropped to +-KERNEL_RADIUS px with w(0) = 1, it knows nothing about coils or outlines. The default width is that of the
repo's threshold-map blue noise (sigma CLUSTER_SIGMA px), used by sense_mask__greedy_blue_noise_joint_r8;
sense_mask__sharp_greedy_draw_r8 uses sigma 0.87 px. Slices are those of an existing kernel file.

    python scripts/data/build_blue_noise_kernel.py --slices-of /export/scratch/bkadota/sense_mask__support_spacing_joint_r8/kernels/average.npz \
        --sigma 0.87 --out /export/scratch/bkadota/sense_mask__sharp_greedy_draw_r8/kernels/greedy_sharp.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from activemri.utils.blue_noise import CLUSTER_SIGMA  # noqa: E402
from activemri.utils.kernel_halftone import KERNEL_RADIUS  # noqa: E402


def blue_noise_kernel(sigma=CLUSTER_SIGMA):
    offsets = np.arange(-KERNEL_RADIUS, KERNEL_RADIUS + 1)
    return np.exp(-(offsets[:, None] ** 2 + offsets[None] ** 2) / (2 * sigma ** 2)).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--slices-of', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sigma', type=float, default=CLUSTER_SIGMA, help='width in px')
    args = parser.parse_args()
    with np.load(args.slices_of) as stored:
        keys = stored['keys']
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, windows=blue_noise_kernel(args.sigma)[None], keys=keys, rows=np.zeros(len(keys), int))
    print(f'one kernel of sigma {args.sigma} px for {len(keys)} slices written to {args.out}')


if __name__ == '__main__':
    main()
