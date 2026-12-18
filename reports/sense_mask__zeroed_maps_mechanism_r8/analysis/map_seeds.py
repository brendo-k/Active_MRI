"""Readout 2b: the seed floor of map agreement. Pairwise overlap |sum_c conj(S_c) T_c| of the raw (unzeroed) maps of
the six region-loss runs, target^2-weighted over the kept region interior and edge band (definitions as maps_probes.py):
null vs null and pre vs pre across seeds (the floor), pre vs null at the same seed and across seeds.

    python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/map_seeds.py --device cuda:0
"""
import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse
import itertools
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, SEEDS, arm, source_slices  # noqa: E402
from maps_probes import EDGE_PX, erode, overlap, support_at, weighted_mean  # noqa: E402

from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402
from score import load_model, val_loader_for  # noqa: E402


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    args = parser.parse_args()
    nets = {(m, s): load_model(arm(m, s), args.device)[0].sensetivity_net for m in ('null', 'pre') for s in SEEDS}
    conditions = source_slices('null', 42).condition
    pairs = list(itertools.combinations(nets, 2))
    rows = []
    for batch in val_loader_for(arm('null', 42), args.num_workers):
        full_kspace, target = batch['kspace'].to(args.device), batch['target'].to(args.device).unsqueeze(1)
        kspace = torch.view_as_complex(full_kspace.contiguous())
        support = support_at(kspace, 0.1)
        kept = metric_mask_from_real_kspace(full_kspace, list(batch['anatomy'])).bool() & support
        interior = kept & erode(support, EDGE_PX)
        weights = {'interior': target.pow(2) * interior, 'edge': target.pow(2) * (kept & ~interior)}
        maps = {key: net(kspace, mask_method=None)[0] for key, net in nets.items()}
        values = {}
        for first, second in pairs:
            o = overlap(maps[first], maps[second])
            for name, w in weights.items():
                values[(first, second, name)] = weighted_mean(o, w)
        for i in range(len(batch['fname'])):
            key = f'{batch["fname"][i]}:{int(batch["slice_id"][i])}'
            for (first, second, name), value in values.items():
                kind = ('same seed' if first[1] == second[1] else 'across seeds')
                rows.append({'key': key, 'condition': conditions[key], 'region': name,
                             'pair': f'{first[0]}_s{first[1]}-{second[0]}_s{second[1]}',
                             'kind': f'{first[0]} vs {second[0]}, {kind}', 'overlap': float(value[i])})
    frame = pd.DataFrame(rows)
    table = frame.groupby(['condition', 'region', 'kind']).overlap.agg(['mean', 'min', 'count']).reset_index()
    pair_means = frame.groupby(['condition', 'region', 'kind', 'pair']).overlap.mean().reset_index()
    (RESULTS / 'map_seeds.json').write_text(json.dumps({'table': table.to_dict('records'),
                                                        'pairs': pair_means.to_dict('records')}, indent=1) + '\n')
    pd.set_option('display.width', 200)
    print(pair_means.groupby(['condition', 'region', 'kind']).overlap.agg(['mean', 'min', 'max']).round(4).to_string())


if __name__ == '__main__':
    main()
