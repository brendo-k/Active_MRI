"""Post hoc: F_white's side share per protocol group as scored (`none`, draw seeds 1-4) and under the two
`conj_flip_probe.py` transforms (draw seed 1): `conjflip` reverses the k-space energy sides and keeps the acquired
extent; `crop198` gives every scan the 198-line AXFLAIR_202 Aera support and keeps its energy sides. Side share = share
of a final mask's samples outside the 10 x 10 centre and inside the acquired region that lie right of column 160,
averaged per volume, then over the group's volumes (mean [min, max]).

    python reports/multistep_adaptivity__phase_fov_geometry/analysis/side_probe_summary.py \
        --scores <report>/scores --geometry <geometry.csv> --out <report>/results/side_probes
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARMS = {'as scored': 'F_white_s42__none', 'k-space conjugate flip': 'F_white_s42__conjflip',
        '198-line crop': 'F_white_s42__crop198'}


def volume_shares(scores, name):
    side = np.load(scores / f'{name}__side.npz', allow_pickle=True)
    shares = {}
    for v, right, left in zip(side['volume'], side['right'], side['left']):
        shares.setdefault(v, []).append(right / max(right + left, 1))
    return {v: float(np.mean(s)) for v, s in shares.items()}


def group_of(row):
    if '_AXFLAIR_202_' in row['file'] and row['pe_lines'] == '198':
        return 'AXFLAIR_202 Aera, 198 lines, 640 readout'
    lines, readout = int(row['pe_lines']), int(row['readout'])
    if lines < 198:
        return 'narrower than 198 lines (crop leaves them unchanged)'
    return f'{lines} lines, {readout} readout'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='output stem: <out>.json and <out>.md')
    args = parser.parse_args()
    geometry = list(csv.DictReader(open(args.geometry)))
    shares = {label: volume_shares(args.scores, name) for label, name in ARMS.items()}
    groups = {}
    for row in geometry:
        groups.setdefault(group_of(row), []).append(row['file'])
    result = {}
    for group, volumes in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        result[group] = {'volumes': len(volumes), 'models': sorted({r['model'] for r in geometry if r['file'] in volumes})}
        for label in ARMS:
            values = [shares[label][v] for v in volumes]
            result[group][label] = {'mean': float(np.mean(values)), 'min': float(np.min(values)), 'max': float(np.max(values))}
    args.out.with_suffix('.json').write_text(json.dumps(result, indent=1) + '\n')
    lines = ["F_white's right-of-centre share (mean [min, max] over volumes)", '',
             '| Group | Volumes | Scanners | ' + ' | '.join(ARMS) + ' |', '|---|---|---|' + '---|' * len(ARMS)]
    for group, entry in result.items():
        lines.append(f"| {group} | {entry['volumes']} | {', '.join(entry['models'])} | " + ' | '.join(
            f"{entry[label]['mean']:.3f} [{entry[label]['min']:.2f}, {entry[label]['max']:.2f}]" for label in ARMS) + ' |')
    args.out.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
