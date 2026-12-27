"""Build the emulated single-coil knee set (see activemri/seqmri_paper/data.py) from fastMRI multicoil knee.

    python scripts/seqmri_paper/build_esc_knee.py build --source-root <fastmri knee data dir> --out <root> \
        --split train --workers 32
    python scripts/seqmri_paper/build_esc_knee.py summarise --out <root>
    python scripts/seqmri_paper/build_esc_knee.py check-rotation --source-root <dir> --split val --files 3

train reads <source-root>/multicoil_train; val and test read <source-root>/multicoil_val restricted to the paper's
split lists. Per volume: <out>/<split>/<file>.npy (slices, 192, 192) complex64 and <out>/<split>/<file>.json (per-slice
stats: imaginary energy share of the ESC image, relative misfit of |ESC| to RSS, mean |k| over the full 640 x W k-space).
summarise writes <out>/summary.json, including the normalisation constant = mean over train slices of mean |k|
(the paper's 7.072e-7 was "the mean of k-space in training data").
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from activemri.seqmri_paper.data import (CROP, IMAGE, centre_block, esc_slice, rotate_kspace,  # noqa: E402
                                         split_files)


def source_dir(source_root, split):
    return Path(source_root) / ('multicoil_train' if split == 'train' else 'multicoil_val')


def build_volume(args):
    path, out_dir = args
    npy, meta = out_dir / f'{path.stem}.npy', out_dir / f'{path.stem}.json'
    if npy.exists() and meta.exists():
        return path.stem, 'exists'
    with h5py.File(path, 'r') as f:
        if 'reconstruction_rss' not in f:
            return path.stem, 'no reconstruction_rss'
        kspace = f['kspace'][()]
    blocks, stats = [], []
    for s in range(kspace.shape[0]):
        esc, st = esc_slice(kspace[s])
        blocks.append(centre_block(esc, CROP))
        stats.append({'slice': s, 'width': int(esc.shape[-1]), **st})
    tmp = npy.with_suffix('.tmp.npy')
    np.save(tmp, np.stack(blocks).astype(np.complex64))
    tmp.rename(npy)
    meta.write_text(json.dumps(stats))
    return path.stem, 'built'


def build(args):
    src = source_dir(args.source_root, args.split)
    names = split_files(args.split, src)
    missing = [n for n in names if not (src / n).exists()]
    if missing:
        raise SystemExit(f'{len(missing)} split files missing in {src}: {missing[:5]}')
    out_dir = Path(args.out) / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(src / n, out_dir) for n in names[:args.limit]]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (stem, status) in enumerate(pool.map(build_volume, jobs), 1):
            print(f'{i}/{len(jobs)} {stem} {status}', flush=True)


def summarise(args):
    out = Path(args.out)
    summary = {}
    for split in ('train', 'val', 'test'):
        stats = [s for m in sorted((out / split).glob('*.json')) for s in json.loads(m.read_text())]
        if not stats:
            continue
        col = {k: np.array([s[k] for s in stats]) for k in ('imag_share', 'fit_rel_residual', 'mean_abs_k')}
        summary[split] = {
            'volumes': len(list((out / split).glob('*.npy'))),
            'slices': len(stats),
            **{f'{k}_{q}': float(np.percentile(v, p)) for k, v in col.items()
               for q, p in (('p5', 5), ('median', 50), ('p95', 95))},
            'mean_abs_k_mean': float(col['mean_abs_k'].mean()),
        }
    summary['norm'] = summary['train']['mean_abs_k_mean']
    summary['paper_norm'] = 7.072103529760345e-07
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def check_rotation(args):
    """Turn the full ESC k-space and the stored 192 block by 15 degrees; compare their 128 crops."""
    src = source_dir(args.source_root, args.split)
    worst = 0.0
    for name in [n for n in split_files(args.split, src) if (src / n).exists()][:args.files]:
        with h5py.File(src / name, 'r') as f:
            kspace = f['kspace'][f['kspace'].shape[0] // 2]
        esc, _ = esc_slice(kspace)
        for angle in (-15.0, 7.3, 15.0):
            full = centre_block(rotate_kspace(esc, angle), IMAGE)
            block = centre_block(rotate_kspace(centre_block(esc, CROP), angle), IMAGE)
            rel = float(np.linalg.norm(full - block) / np.linalg.norm(full))
            worst = max(worst, rel)
            print(f'{name} angle {angle:+.1f}: relative difference {rel:.2e}')
    print(f'worst {worst:.2e}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build')
    b.add_argument('--source-root', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--split', choices=['train', 'val', 'test'], required=True)
    b.add_argument('--workers', type=int, default=8)
    b.add_argument('--limit', type=int, default=None)
    s = sub.add_parser('summarise')
    s.add_argument('--out', required=True)
    c = sub.add_parser('check-rotation')
    c.add_argument('--source-root', required=True)
    c.add_argument('--split', default='val')
    c.add_argument('--files', type=int, default=3)
    args = parser.parse_args()
    {'build': build, 'summarise': summarise, 'check-rotation': check_rotation}[args.command](args)


if __name__ == '__main__':
    main()
