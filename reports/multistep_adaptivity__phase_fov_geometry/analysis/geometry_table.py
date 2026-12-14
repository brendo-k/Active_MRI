"""Per-volume k-space geometry of the FLAIR val split, from each file's ISMRMRD header and k-space.

Columns: val half (dev / holdout, the loader's `_val_half_rows`), scanner, coils, encoded FOV and matrix, the acquired
phase-encode and readout extents on the trainer's 320 x 320 grid, the two warps of a LOUPE map E1 scores, and the
stratum. Grid frame (`FastMRIDataset`): the readout is decimated by 2 (2x oversampling removed, FOV 220 mm), then both
axes are centre-cropped or zero-padded to 320, so k-space keeps its own step dk = 1 / FOV.

    physical warp: map coordinate = scan coordinate x (220 mm / the scan's FOV) on each axis, i.e. the same spatial
                   frequency in cycles / mm as on a standard 220 mm scan
    extent warp:   map coordinate = scan coordinate x (standard acquired half-extent / the scan's), i.e. the scan's
                   acquired edge lands on the standard scan's acquired edge (112 phase-encode, 160 readout lines)
"""
import argparse
import csv
import re
from pathlib import Path

import h5py
import numpy as np

from activemri.datasets.fastmri_data import _val_half_rows

STANDARD_FOV_MM = 220.0
STANDARD_HALF_PE = 112.0
STANDARD_HALF_RO = 160.0
GRID = 320
REDUCED_FOV_MM = 190.0


def header_numbers(header):
    fovs = re.findall(r'<fieldOfView_mm>\s*<x>([\d.]+)</x>\s*<y>([\d.]+)</y>', header)
    matrices = re.findall(r'<matrixSize>\s*<x>(\d+)</x>\s*<y>(\d+)</y>', header)
    (enc_fov_x, enc_fov_y), (recon_fov_x, recon_fov_y) = [tuple(map(float, f)) for f in fovs[:2]]
    (enc_x, enc_y), (recon_x, recon_y) = [tuple(map(int, m)) for m in matrices[:2]]
    return dict(enc_fov_x_mm=enc_fov_x, enc_fov_y_mm=enc_fov_y, recon_fov_x_mm=recon_fov_x, recon_fov_y_mm=recon_fov_y,
                enc_matrix_x=enc_x, enc_matrix_y=enc_y, recon_matrix_x=recon_x, recon_matrix_y=recon_y)


def acquired_extent(kspace):
    """(acquired phase-encode columns, readout points after decimation) of the middle slice, on the scan's own grid."""
    middle = np.abs(kspace[kspace.shape[0] // 2])
    columns = np.nonzero(middle.sum(axis=(0, 1)))[0]
    readout = kspace.shape[-2]
    return int(columns.max() - columns.min() + 1), min(readout // 2, GRID), int(kspace.shape[-1])


def stratum(row):
    if row['enc_fov_y_mm'] >= 215:
        return 'standard_fov'
    if row['enc_fov_y_mm'] < REDUCED_FOV_MM and row['coils'] > 6:
        return 'reduced_fov'
    if row['enc_fov_y_mm'] < REDUCED_FOV_MM:
        return 'reduced_fov_4ch'
    return 'mid_fov'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', type=Path, default=Path('configs/datasets/fastmri_local_v1/manifest.csv'))
    parser.add_argument('--root', default='/export/scratch/bkadota/fastmri_raw/{anatomy}')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = [r for r in csv.DictReader(open(args.manifest)) if r['cls'] == 'FLAIR' and r['split'] == 'val']
    for r in rows:
        r.setdefault('condition', r['cls'])
    halves = {r['file']: half for half in ('dev', 'holdout') for r in _val_half_rows(rows, half)}
    table = []
    for r in sorted(rows, key=lambda r: r['file']):
        path = Path(args.root.format(anatomy=r['anatomy'])) / r['hpc_relpath']
        with h5py.File(path, 'r') as h5:
            numbers = header_numbers(h5['ismrmrd_header'][()].decode())
            pe_lines, readout_points, pe_matrix = acquired_extent(h5['kspace'])
            coils = h5['kspace'].shape[1]
        row = dict(file=r['file'], val_half=halves[r['file']], model=r['model'], field=r['field'], coils=coils,
                   readout=2 * readout_points, pe_matrix=pe_matrix, pe_lines=pe_lines, **numbers)
        row['half_pe'] = pe_lines / 2
        row['half_ro'] = readout_points / 2
        row['phys_scale_pe'] = STANDARD_FOV_MM / row['enc_fov_y_mm']
        row['phys_scale_ro'] = STANDARD_FOV_MM / (row['enc_fov_x_mm'] / 2)
        row['extent_scale_pe'] = STANDARD_HALF_PE / row['half_pe']
        row['extent_scale_ro'] = STANDARD_HALF_RO / row['half_ro']
        row['stratum'] = stratum(row)
        table.append(row)
    with open(args.out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print(f"{row['file'][11:33]:22} {row['val_half']:7} {row['model']:12} {row['coils']:>2}ch ro{row['readout']} "
              f"pe {row['pe_lines']}/{row['pe_matrix']} fov {row['enc_fov_x_mm']:.0f}x{row['enc_fov_y_mm']:.1f} "
              f"phys {row['phys_scale_pe']:.3f}/{row['phys_scale_ro']:.3f} ext {row['extent_scale_pe']:.3f}/"
              f"{row['extent_scale_ro']:.3f} {row['stratum']}")


if __name__ == '__main__':
    main()
