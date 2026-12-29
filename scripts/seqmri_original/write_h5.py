"""Write the emulated single-coil knee set as the h5 files that the original SeqMRI loader (cf503ae
activemri/data/real_knee_data.py) reads.

    python scripts/seqmri_original/write_h5.py --esc-root <esc> --out <datasets/knee>

<out>/knee_singlecoil_train holds train, <out>/knee_singlecoil_val holds val and test (their split lists pick from it).
Each file has `kspace` (slices, 192, 192), whose centre crop is the 128 x 128 block both loaders use, multiplied by
THEIR_NORM / our norm so that their division by THEIR_NORM gives our normalised values, and a placeholder
`reconstruction_rss`, whose presence the loader checks. Existing files are skipped; each is written under a temporary name.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

THEIR_NORM = 7.072103529760345e-07
FOLDERS = {'train': 'knee_singlecoil_train', 'val': 'knee_singlecoil_val', 'test': 'knee_singlecoil_val'}


def write(job):
    source, target, scale = job
    if target.exists():
        return
    kspace = (np.load(source) * scale).astype(np.complex64)
    partial = target.with_suffix('.partial')
    with h5py.File(partial, 'w') as f:
        f.create_dataset('kspace', data=kspace, chunks=(1, *kspace.shape[1:]))
        f.create_dataset('reconstruction_rss', data=np.zeros(1, np.float32))
    partial.rename(target)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--esc-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args()
    scale = THEIR_NORM / json.loads((args.esc_root / 'summary.json').read_text())['norm']
    jobs = []
    for split, folder in FOLDERS.items():
        (args.out / folder).mkdir(parents=True, exist_ok=True)
        jobs += [(f, args.out / folder / f'{f.stem}.h5', scale) for f in sorted((args.esc_root / split).glob('*.npy'))]
    with Pool(args.workers) as pool:
        pool.map(write, jobs, chunksize=4)
    print({folder: len(list((args.out / folder).glob('*.h5'))) for folder in set(FOLDERS.values())}, 'scale', scale)


if __name__ == '__main__':
    main()
