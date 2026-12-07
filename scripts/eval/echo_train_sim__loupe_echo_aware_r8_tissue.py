"""Post-hoc readout of echo_train_sim__loupe_echo_aware_r8: does the per-slice gain E - U (echo world) follow how much
of the slice option B's tissue maps cover?

For every scored val slice: the share of the trainer's metric mask that each FSL tissue map (WM, GM, CSF; soft maps,
summed) covers, then the per-slice Delta = PSNR(E_s) - PSNR(U_s_echo) (mean over draws, then over seeds) binned by brain
share (WM + GM + CSF; slices without brain read option A's representative weights), plus Spearman rank correlations.

    python scripts/eval/echo_train_sim__loupe_echo_aware_r8_tissue.py \
        --runs /export/scratch/bkadota/echo_train_sim__loupe_echo_aware_r8/runs \
        --scores reports/echo_train_sim__loupe_echo_aware_r8/scores \
        --report reports/echo_train_sim__loupe_echo_aware_r8
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

import _path  # noqa: F401
import eval_multistep_adaptivity as scorer
from activemri.physics.brain_tissue_maps import TISSUES as BRAIN_MAP_TISSUES
from activemri.physics.echo_train import EchoTrainSimulator, slice_contrast
from activemri.utils.metric_mask import metric_mask_from_real_kspace

SEEDS = (42, 43, 44)
BRAIN_BINS = (0.0, 0.01, 0.2, 0.4, 0.6, 1.01)  # WM + GM + CSF share of the metric mask
EMPTY_MAPS_SHARE = 0.01
BRAIN = ('WM', 'GM', 'CSF')


def rank(values):
    return np.argsort(np.argsort(values)).astype(float)


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def per_slice_delta(scores):
    deltas, indices = [], None
    for seed in SEEDS:
        aware, unaware = np.load(scores / f'E_s{seed}.npz'), np.load(scores / f'U_s{seed}_echo.npz')
        indices = aware['dataset_index'] if indices is None else indices
        if not np.array_equal(indices, unaware['dataset_index']):
            raise SystemExit(f'seed {seed}: E and U scores cover different slices')
        deltas.append(aware['psnr'].mean(axis=1) - unaware['psnr'].mean(axis=1))
    return indices, np.array(deltas)  # [seeds, slices]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()

    aware_run = args.runs / f'E_s{SEEDS[0]}'
    simulator = EchoTrainSimulator.from_config(
        OmegaConf.to_container(OmegaConf.load(aware_run / '.hydra' / 'config.yaml').echo_train, resolve=True))
    dataset, collate = scorer.val_data(aware_run, SimpleNamespace(workers=0, val_half='all', data_root=[]))
    indices, delta_per_seed = per_slice_delta(args.scores)
    delta = delta_per_seed.mean(axis=0)

    shares, volumes = [], []
    with torch.no_grad():
        for index in indices:
            batch = collate([dataset[int(index)]])
            kspace = batch['kspace']
            contrasts = [slice_contrast(c, f) for c, f in zip(batch['condition'], batch['fname'])]
            slices = [(f, int(s)) for f, s in zip(batch['fname'], batch['slice_id'])]
            volumes.append(slices[0][0])
            maps = simulator.tissue_maps(kspace, contrasts, slices)[0].float()  # [T, H, W]
            region = metric_mask_from_real_kspace(kspace, batch['anatomy'])[0, 0].float() > 0
            shares.append((maps[:, region].sum(dim=1) / region.sum()).numpy())
    shares, volumes = np.array(shares), np.array(volumes)  # [slices, T], [slices]
    names = BRAIN_MAP_TISSUES[:shares.shape[1]]

    brain = shares[:, [names.index(name) for name in BRAIN]].sum(axis=1)
    bins = []
    for low, high in zip(BRAIN_BINS[:-1], BRAIN_BINS[1:]):
        inside = (brain >= low) & (brain < high)
        if inside.any():
            bins.append({'brain_share': f'[{low:.2f}, {high:.2f})', 'slices': int(inside.sum()),
                         'mean_delta_db': float(delta[inside].mean()),
                         'share_delta_above_1db': float((delta[inside] > 1).mean())})
    empty = brain < EMPTY_MAPS_SHARE
    summary = {
        'readout': 'per-slice Delta = PSNR(E) - PSNR(U echo world), mean over draws and the 3 seeds, dB; tissue share = '
                   'sum of the soft FSL map over the metric mask / metric-mask area',
        'post_hoc': True,
        'spearman_delta_vs_share': {name: spearman(delta, shares[:, t]) for t, name in enumerate(names)},
        'mean_share': {name: float(shares[:, t].mean()) for t, name in enumerate(names)},
        'delta_by_brain_share': bins,
        'maps_empty': {'definition': f'WM + GM + CSF cover < {EMPTY_MAPS_SHARE} of the metric mask (no brain: the slice reads option A weights)',
                       'slices': int(empty.sum()), 'volumes': int(len(set(volumes[empty]))),
                       'mean_delta_db': float(delta[empty].mean()) if empty.any() else None,
                       'per_seed_delta_db': {seed: float(row[empty].mean()) for seed, row in zip(SEEDS, delta_per_seed)}
                       if empty.any() else None,
                       'per_seed_delta_db_other_slices': {seed: float(row[~empty].mean())
                                                          for seed, row in zip(SEEDS, delta_per_seed)},
                       'mean_delta_db_other_slices': float(delta[~empty].mean())},
        'slices': int(len(indices)),
    }
    np.savez(args.report / 'tissue.npz', dataset_index=indices, volume=volumes, delta_db=delta, shares=shares,
             tissues=np.array(names))
    (args.report / 'tissue.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
