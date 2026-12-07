"""Build the FSL brain tissue maps echo-train option B reads (activemri.physics.brain_tissue_maps), once per volume.

Every brain volume of the configured dataset's train and val sets is stacked from all its slices on the training grid,
skull-stripped with SynthStrip (Docker image freesurfer/synthstrip:1.8), segmented with FAST, quality-checked and
cached; volumes already cached are skipped. CPU only: each worker
runs one thread (torch and FSL), so --workers is the number of cores it takes on a shared server.

    PYTHONPATH=<dir with nibabel> .venv/bin/python scripts/preprocess/build_brain_tissue_maps.py \\
        [--workers 8] [--limit N] [hydra overrides: the training run's, e.g. datasets=fastmri_local_v1_flair_knee
        misc.resolution=[320,320]; the maps are cached per training grid]
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import torch

import _path  # noqa: E402,F401
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from activemri.datasets.fastmri_data import FastMRIDataset  # noqa: E402
from activemri.physics.brain_tissue_maps import (BRIGHTNESS_ORDER, build_and_save, volume_cache_path,  # noqa: E402
                                                 voxel_size_mm)
from activemri.physics.echo_train import slice_contrast  # noqa: E402
from activemri.training.builders import build_dataloaders  # noqa: E402
from activemri.utils.image_processing import ifft_2d_img  # noqa: E402
from activemri.utils.metric_mask import metric_support_mask  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_FSL = Path('/export/scratch/bkadota/envs/fsl')


def brain_datasets(dataset):
    """Every brain FastMRIDataset inside a (Concat/Subset-wrapped) dataset."""
    if isinstance(dataset, FastMRIDataset):
        return [dataset] if dataset.anatomy == 'brain' else []
    children = getattr(dataset, 'datasets', None) or [getattr(dataset, 'dataset', None)]
    return [found for child in children if child is not None for found in brain_datasets(child)]


def rss_volume(dataset, fname):
    """(RSS volume [S, H, W] of every slice of `fname` on the training grid, head mask [S, H, W] (the trainer's
    metric-mask body region), slice ids, voxel size mm)."""
    with h5py.File(fname, 'r') as data:
        num_slices = data['kspace'].shape[0]
        header = data['ismrmrd_header'][()].decode()
    images, heads = [], []
    for slice_id in range(num_slices):
        kspace, _, _ = dataset.slice_kspace(fname, slice_id)
        images.append(ifft_2d_img(kspace).abs().pow(2).sum(dim=0).sqrt().numpy())
        heads.append(metric_support_mask(kspace[None], [dataset.anatomy])[0, 0].numpy() > 0.5)
    return np.stack(images), np.stack(heads), list(range(num_slices)), voxel_size_mm(header, dataset.image_shape)


def single_threaded():
    torch.set_num_threads(1)


def build_one(dataset, fname, cache_dir, fsl_dir):
    contrast = slice_contrast('brain', Path(fname).name)
    volume, head, slice_ids, voxel = rss_volume(dataset, fname)
    return Path(fname).name, build_and_save(volume, head, slice_ids, voxel, contrast, fname, cache_dir, fsl_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--limit', type=int, default=None, help='build at most this many volumes (a quick check)')
    parser.add_argument('--fsl-dir', type=Path, default=DEFAULT_FSL)
    parser.add_argument('--cache-dir', type=Path, default=None, help='default: echo_train.brain_tissue_cache')
    args, overrides = parser.parse_known_args()
    with initialize_config_dir(config_dir=str(REPO / 'configs'), version_base=None):
        cfg = compose(config_name='config', overrides=[*overrides, 'datasets.num_workers=0', 'echo_train.enabled=false'])  # lists QC-excluded volumes too
    cache_dir = args.cache_dir or Path(OmegaConf.to_container(cfg.echo_train)['brain_tissue_cache'])
    train_loader, val_loader = build_dataloaders(cfg)
    volumes = {}
    for dataset in brain_datasets(train_loader.dataset) + brain_datasets(val_loader.dataset):
        for fname, _ in dataset.examples:
            volumes.setdefault(str(fname), dataset)
    supported = {f: d for f, d in volumes.items() if slice_contrast('brain', Path(f).name) in BRIGHTNESS_ORDER}
    shape = tuple(cfg.misc.resolution)
    pending = [f for f in sorted(supported) if not volume_cache_path(cache_dir, f, shape).exists()][:args.limit]
    print(f'{len(volumes)} brain volumes, {len(supported)} with a known FAST class order, {len(pending)} to build '
          f'into {cache_dir} at {shape[0]}x{shape[1]}', flush=True)
    start, summaries = time.time(), {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=single_threaded) as pool:
        futures = {pool.submit(build_one, supported[f], f, cache_dir, args.fsl_dir): f for f in pending}
        for done, future in enumerate(as_completed(futures), 1):
            try:
                name, settings = future.result()
            except Exception as err:  # noqa: BLE001 - report every failed volume, keep building the rest
                print(f'FAILED {Path(futures[future]).name}: {err}', flush=True)
                continue
            summaries[name] = settings
            shares = ', '.join(f'{k} {v:.0%}' for k, v in settings['brain_shares'].items())
            qc = settings['qc']
            flags = f" FLAGS: {'; '.join(qc['flags'])}" if qc['flags'] else ''
            print(f'[{done}/{len(pending)}] {name}: brain on {qc["slices_with_brain"]}/{qc["head_slices"]} slices '
                  f'({qc["slices_dropped_small"]} small dropped); {shares}{flags} ({time.time() - start:.0f} s)', flush=True)
    excluded = sorted(name for name, settings in summaries.items() if settings['qc']['excluded'])
    print(f'{len(excluded)} of {len(summaries)} volumes excluded (dropped from option B datasets): {excluded}', flush=True)
    if summaries:
        log = Path(cache_dir) / f'build_{time.strftime("%Y%m%d_%H%M%S")}.json'
        log.write_text(json.dumps(summaries, indent=1))
        print('summary written to', log)


if __name__ == '__main__':
    main()
