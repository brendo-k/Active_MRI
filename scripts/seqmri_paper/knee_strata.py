"""Acquisition strata of the replication's knee volumes, read from the raw fastMRI multicoil headers.

    python scripts/seqmri_paper/knee_strata.py --knee-root <knee>/data --split test --out strata_test.csv

One row per volume: file, acquisition (CORPD_FBK = PD, CORPDFS_FBK = PDFS), field strength (T), scanner model,
coils, slices.
"""
import argparse
import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from activemri.seqmri_paper.data import split_files  # noqa: E402

NS = {'m': 'http://www.ismrm.org/ISMRMRD'}


def header_fields(h5):
    root = ET.fromstring(h5['ismrmrd_header'][()])
    system = root.find('m:acquisitionSystemInformation', NS)
    return {'field_t': float(system.find('m:systemFieldStrength_T', NS).text),
            'model': system.find('m:systemModel', NS).text}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--knee-root', type=Path, required=True, help='folder holding multicoil_val (and multicoil_train)')
    p.add_argument('--split', default='test')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    rows = []
    for name in split_files(args.split, args.knee_root / 'multicoil_train'):
        path = next(args.knee_root.glob(f'multicoil_*/{name}'))
        with h5py.File(path, 'r') as h5:
            rows.append({'file': name, 'acquisition': h5.attrs['acquisition'], **header_fields(h5),
                         'coils': h5['kspace'].shape[1], 'slices': h5['kspace'].shape[0]})
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} volumes -> {args.out}')


if __name__ == '__main__':
    main()
