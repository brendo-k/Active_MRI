"""Route census: does the extent route (sampler.extent_routes = [[198, 320]]) pick out exactly the manifest's 198-line,
640-readout FLAIR files, and nothing else?

One slice per file (the middle one the loader keeps), read through the training loader, so the acquired region is the
one the model sees. Writes a per-file CSV and a summary JSON (counts per split and route, every mismatch).

    python reports/multistep_adaptivity__extent_routed_loupe/analysis/route_census.py --tier S \
        --out reports/multistep_adaptivity__extent_routed_loupe/results/route_census_local
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

from activemri.samplers.loupe import _acquired_span, extent_route  # noqa: E402
from activemri.training.builders import build_dataloaders  # noqa: E402

ROUTES = [(198, 320)]
ROUTE_PROTOCOL = ('198', '640')  # manifest (acq_lines, readout) of route 1


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--tier', default='S', help='train tier to census (S locally, F on CoreHPC)')
    parser.add_argument('--data-root', action='append', default=[], metavar='SOURCE=DIR',
                        help="manifest source root, e.g. hpc='~/scratch/data/fastmri/{anatomy}/data'")
    parser.add_argument('--out', type=Path, required=True, help='output prefix: <out>.csv and <out>.json')
    return parser.parse_args()


def loaders(tier, val_split, data_roots):
    overrides = ['datasets=fastmri_local_v1_flair', f'datasets.train_tier={tier}', 'datasets.num_workers=0',
                 'misc.resolution=[320,320]', f'datasets.val_split={val_split}']
    overrides += [f'datasets.roots.{spec.partition("=")[0]}={spec.partition("=")[2]}' for spec in data_roots]
    with initialize_config_dir(config_dir=str(REPO / 'configs'), version_base=None):
        cfg = compose('config', overrides=overrides)
    return build_dataloaders(cfg)


def middle_slices(datasets):
    """(dataset, index, slice count) of the middle kept slice of every file."""
    for dataset in datasets:
        by_file = collections.defaultdict(list)
        for index, (fname, _) in enumerate(dataset.examples):
            by_file[fname.name].append(index)
        for indices in by_file.values():
            yield dataset, indices[len(indices) // 2], len(indices)


def census_rows(split, datasets, manifest):
    rows = []
    for dataset, index, kept_slices in middle_slices(datasets):
        sample = dataset[index]
        valid = (torch.view_as_complex(sample['kspace'].contiguous()).abs().sum(dim=0) > 0).float()[None, None]
        acquired = valid[:, 0] > 0
        row = manifest[sample['fname']]
        expected = int((row['acq_lines'], row['readout']) == ROUTE_PROTOCOL)
        route = int(extent_route(valid, ROUTES)[0])
        rows.append({'file': sample['fname'], 'split': split, 'tier': row['tier'], 'model': row['model'],
                     'acq_lines': row['acq_lines'], 'readout': row['readout'],
                     'column_span': int(_acquired_span(acquired.any(dim=-2))[0]),
                     'row_span': int(_acquired_span(acquired.any(dim=-1))[0]),
                     'route': route, 'manifest_route': expected, 'match': route == expected,
                     'kept_slices': kept_slices})
    return rows


def main():
    args = parse_args()
    with open(REPO / 'configs' / 'datasets' / 'fastmri_local_v1' / 'manifest.csv') as f:
        manifest = {row['file']: row for row in csv.DictReader(f)}
    train, val = loaders(args.tier, 'val', args.data_root)
    _, test = loaders(args.tier, 'test', args.data_root)
    rows = []
    for split, loader in (('train', train), ('val', val), ('test', test)):
        rows += census_rows(split, loader.dataset.datasets, manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out.with_suffix('.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        'routes': [list(route) for route in ROUTES], 'route_protocol': list(ROUTE_PROTOCOL), 'train_tier': args.tier,
        'files': len(rows), 'mismatches': [row for row in rows if not row['match']],
        'by_split': {split: {
            f'route{route}': {'volumes': sum(1 for row in rows if row['split'] == split and row['route'] == route),
                              'kept_slices': sum(row['kept_slices'] for row in rows
                                                 if row['split'] == split and row['route'] == route)}
            for route in (0, 1)} for split in ('train', 'val', 'test')},
        'spans': collections.Counter(f"{row['model']} {row['acq_lines']}/{row['readout']} -> "
                                     f"{row['column_span']}x{row['row_span']} route {row['route']}" for row in rows),
    }
    args.out.with_suffix('.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({key: summary[key] for key in ('files', 'by_split', 'spans')}, indent=2))
    print(f"mismatches: {len(summary['mismatches'])}")


if __name__ == '__main__':
    main()
