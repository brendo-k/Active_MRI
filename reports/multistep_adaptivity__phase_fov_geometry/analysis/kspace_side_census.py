"""Post hoc: which side of k-space holds more coil energy, for every FLAIR file on local disk (train tier S, val, test),
grouped by scanner protocol. CPU only, raw h5.

Per file, the middle slice: coil-summed |k|^2 per phase-encode column, with the centre block (+-5 grid columns, +-10 raw
readout rows, i.e. +-5 rows after the loader halves the readout) removed; asymmetry = (E right of the centre column -
E left) / (E right + E left). The centre column is the raw grid's cols // 2, where the k-space peak sits on every val
file (checked in realness_probe.py, which measures the same quantity on the loader's grid). Protocol key: scanner model,
acquired phase-encode lines, readout points, field.

    python reports/multistep_adaptivity__phase_fov_geometry/analysis/kspace_side_census.py \
        --out reports/multistep_adaptivity__phase_fov_geometry/results/kspace_side_census
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

MANIFEST = Path('configs/datasets/fastmri_local_v1/manifest.csv')
ROOT = Path('/export/scratch/bkadota/fastmri_raw/brain')
CENTRE_HALF_COLUMNS, CENTRE_HALF_RAW_ROWS = 5, 10


def asymmetry(path):
    with h5py.File(path, 'r') as f:
        kspace = f['kspace']
        middle = kspace[kspace.shape[0] // 2]
    energy = (np.abs(middle) ** 2).sum(axis=0)
    rows, cols = energy.shape
    r0, c0 = rows // 2, cols // 2
    energy[r0 - CENTRE_HALF_RAW_ROWS:r0 + CENTRE_HALF_RAW_ROWS, c0 - CENTRE_HALF_COLUMNS:c0 + CENTRE_HALF_COLUMNS] = 0
    column = energy.sum(axis=0)
    right, left = column[c0 + 1:].sum(), column[:c0].sum()
    return float((right - left) / (right + left))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True, help='output stem: <out>.csv and <out>.json')
    args = parser.parse_args()
    rows = []
    for r in csv.DictReader(open(MANIFEST)):
        path = ROOT / r['hpc_relpath']
        if r['cls'] != 'FLAIR' or not path.exists():
            continue
        rows.append({'file': r['file'], 'split': r['split'], 'tier': r['tier'], 'model': r['model'], 'field': r['field'],
                     'acq_lines': r['acq_lines'], 'readout': r['readout'], 'coils': r['coils'],
                     'site': r['file'].split('_')[3], 'asymmetry': asymmetry(path)})
    with open(args.out.with_suffix('.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r['model'], r['acq_lines'], r['readout'], r['field'])].append(r)
    summary = []
    for (model, lines, readout, field), members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        values = np.array([m['asymmetry'] for m in members])
        summary.append({'model': model, 'acq_lines': lines, 'readout': readout, 'field': field,
                        'sites': sorted({m['site'] for m in members}),
                        'files_by_split': {s: sum(m['split'] == s for m in members) for s in ('train', 'val', 'test')},
                        'asymmetry_mean': float(values.mean()), 'asymmetry_min': float(values.min()),
                        'asymmetry_max': float(values.max()), 'right_heavy': int((values > 0).sum()),
                        'files': len(values)})
    args.out.with_suffix('.json').write_text(json.dumps({'files': len(rows), 'groups': summary}, indent=1) + '\n')
    print(f"{'model':13s} {'lines':>5s} {'ro':>4s} {'field':>5s} {'sites':18s} {'train/val/test':>14s} "
          f"{'right-heavy':>11s} {'asymmetry mean [min, max]':>28s}")
    for g in summary:
        split = '/'.join(str(g['files_by_split'][s]) for s in ('train', 'val', 'test'))
        print(f"{g['model']:13s} {g['acq_lines']:>5s} {g['readout']:>4s} {g['field']:>5s} {','.join(g['sites']):18s} "
              f"{split:>14s} {g['right_heavy']:>5d}/{g['files']:<5d} {g['asymmetry_mean']:+.3f} "
              f"[{g['asymmetry_min']:+.3f}, {g['asymmetry_max']:+.3f}]")


if __name__ == '__main__':
    main()
