"""Post hoc: how much of a warped LOUPE arm's mask reads map columns that standard scans never acquire.

A warp reads the trained map at column 160 + (scan column - 160) x scale. On a 220 mm, 224-line scan the acquired span
is grid columns 48-271, so map columns outside it were trained only by wider-matrix scans (the 256-line Biograph) or by
none. For each L run and warp, on every non-standard-FOV val slice, the final masks of the scored draws (white: seeds
1-4, blue: seed 0) are redrawn exactly as `score_geometry.py` draws them, and the share of their samples outside the
10 x 10 centre whose source map column lies outside 48-271 is reported per stratum.

    CUDA_VISIBLE_DEVICES=0 python reports/multistep_adaptivity__phase_fov_geometry/analysis/warp_edge_share.py \
        --snapshot <phase_fov_geometry__run-3ed462c> --runs checkpoints --scores <scores> --geometry <geometry.csv> \
        --out <report>/results/warp_edge_share.json
"""
import argparse
import csv
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_geometry  # noqa: E402

STANDARD_SPAN = (48, 271)
RUNS = {'L_white_s42': [1, 2, 3, 4], 'L_blue_s42': [0]}
BATCH = 8


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    geometry = {r['file']: r for r in csv.DictReader(open(args.geometry))}
    z = np.load(args.scores / 'L_white_s42__none.npz', allow_pickle=True)
    chosen = [i for i, v in enumerate(z['volume']) if geometry[v]['stratum'] != 'standard_fov']
    indices = [int(z['dataset_index'][i]) for i in chosen]
    centre, half = score_geometry.GRID_CENTRE, score_geometry.CALIBRATION_HALF
    columns = torch.arange(320, dtype=torch.float32)

    result = {}
    for run, seeds in RUNS.items():
        for warp in ('phys', 'extent'):
            scorer = score_geometry.load_scorer(args.snapshot.resolve())
            datasets_config = scorer.datasets_config

            def local_datasets_config(run_dir, score_args, datasets_config=datasets_config):
                cfg = datasets_config(run_dir, score_args)
                cfg.datasets.roots.hpc = score_geometry.LOCAL_DATA_ROOT
                cfg.datasets.train_tier = 'S'
                return cfg

            scorer.datasets_config = local_datasets_config
            hooks = score_geometry.Hooks(warp, score_geometry.read_geometry(args.geometry))
            loader_args = types.SimpleNamespace(workers=2, val_half='all', data_root=[], chunk=1, device=args.device)
            dataset, collate = scorer.val_data(args.runs / run, loader_args)
            model, checkpoint = scorer.load_run(args.runs / run, 'last_model.pt', args.device)
            model = hooks.wrap_model(model)
            outside, total = {}, {}
            for start in range(0, len(indices), BATCH):
                batch_indices = indices[start:start + BATCH]
                batch = collate([dataset[i] for i in batch_indices])
                part = scorer.labelled(batch, checkpoint['options'], args.device)
                fnames = list(batch['fname'])
                hooks.batches[id(part['kspace'])] = (fnames, batch['slice_id'].tolist())
                for seed in seeds:
                    with torch.no_grad():
                        thresholds = scorer.selection_thresholds(model.sampler, seed, batch_indices, model.num_step,
                                                                 model.shape, args.device)
                        masks, _ = model.sample_trajectory(part['kspace'], part['labels'], thresholds)
                        _, valid = model._initial_masks(part['kspace'])
                    final = (masks[-1] * valid)[:, 0].cpu().clone()
                    final[:, centre - half:centre + half, centre - half:centre + half] = 0
                    for b, fname in enumerate(fnames):
                        scale = float(geometry[fname][f'{warp}_scale_pe'])
                        source = centre + (columns - centre) * scale
                        off_span = (source < STANDARD_SPAN[0]) | (source > STANDARD_SPAN[1])
                        stratum = geometry[fname]['stratum']
                        outside[stratum] = outside.get(stratum, 0.0) + float(final[b][:, off_span].sum())
                        total[stratum] = total.get(stratum, 0.0) + float(final[b].sum())
            result[f'{run}__{warp}'] = {s: outside[s] / total[s] for s in sorted(total)}
            print(run, warp, {s: round(v, 4) for s, v in result[f'{run}__{warp}'].items()}, flush=True)
    args.out.write_text(json.dumps({'standard_span_columns': STANDARD_SPAN,
                                    'share_of_non_centre_samples_from_off_span_map_columns': result}, indent=1) + '\n')


if __name__ == '__main__':
    main()
