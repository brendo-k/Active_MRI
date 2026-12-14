"""Row lists (file, hpc_relpath, coils, model) per T1 series from the T1 header census, for image.sbatch.

    python make_rows.py census_t1.json.gz OUT_DIR
"""
import gzip
import json
import pathlib
import sys

import pandas as pd

SERIES = {'AXT1': 'T1', 'AXT1PRE': 'T1PRE', 'AXT1POST': 'T1POST'}


def main(census_path, out_dir):
    opener = gzip.open if census_path.endswith('.gz') else open
    with opener(census_path, 'rt') as f:
        rows = pd.DataFrame(json.load(f)['rows'])
    rows['coils'] = rows.kspace_shape.str[1]
    rows['hpc_relpath'] = rows.dir.str.extract(r'(multicoil_\w+)$', expand=False) + '/' + rows.file
    for acquisition, cls in SERIES.items():
        chosen = rows[rows.acquisition == acquisition][['file', 'hpc_relpath', 'coils', 'model']]
        chosen.to_csv(pathlib.Path(out_dir) / f'rows_{cls}.csv', index=False)
        print(cls, len(chosen))


if __name__ == '__main__':
    main(*sys.argv[1:])
