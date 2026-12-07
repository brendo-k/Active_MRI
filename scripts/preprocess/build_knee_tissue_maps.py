"""Build the knee fluid maps for echo-train option B (activemri.physics.knee_tissue_maps), in two stages.

  prepare: every knee volume of the datasets the overrides select (train and val; test is never loaded): coil-RSS
           volume, body mask, N4-corrected volume, and for PDFS the FAST fluid fraction, into <cache>/prepared/.
           Inputs and labels for scripts/preprocess/train_knee_fluid_net.py.
  stream:  `prepare` for the PD/PDFS pair volumes that are not on this machine (train tier L): each is copied from
           --remote (CoreHPC's fastMRI tree, manifest hpc_relpath), prepared, and its raw file deleted, with at most
           --max-staged raw files on disk at once.
  maps:    fluid signal-share maps into the cache the simulator reads: PDFS from its FAST fraction, PD from the fluid
           network (--net, every PD volume, paired or not). Volumes failing the quality checks are written with
           zeroed maps and qc.excluded.

OMP_NUM_THREADS=1 PYTHONPATH=<dir with nibabel> .venv/bin/python scripts/preprocess/build_knee_tissue_maps.py prepare \
    --workers 12 datasets=fastmri_local_v1_flair_knee misc.resolution=[320,320] \
    datasets.roots.local_batch2=/export/scratch/bkadota/fastmri_raw/knee
... stream --remote x:scratch/data/fastmri/knee/data --ssh 'ssh -o ControlPath=<socket>' <same overrides>
"""
import argparse
import csv
import json
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from pathlib import Path

import numpy as np
import torch

import _path  # noqa: E402,F401
from build_brain_tissue_maps import DEFAULT_FSL, REPO, rss_volume, single_threaded  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from activemri.datasets.fastmri_data import FastMRIDataset  # noqa: E402
from activemri.physics import knee_tissue_maps as knee  # noqa: E402
from activemri.training.builders import build_dataloaders  # noqa: E402


def knee_datasets(dataset):
    """Every knee FastMRIDataset inside a (Concat/Subset-wrapped) dataset."""
    if isinstance(dataset, FastMRIDataset):
        return [dataset] if dataset.anatomy == 'knee' else []
    children = getattr(dataset, 'datasets', None) or [getattr(dataset, 'dataset', None)]
    return [found for child in children if child is not None for found in knee_datasets(child)]


def prepared_path(cache_dir, fname, image_shape):
    return Path(cache_dir) / 'prepared' / f'{image_shape[0]}x{image_shape[1]}' / f'{Path(fname).stem}.npz'


def prepare_one(dataset, fname, cache_dir, fsl_dir):
    contrast = dataset_contrast(fname)
    volume, metric_body, slice_ids, voxel = rss_volume(dataset, fname)
    volume = (volume / volume.max()).astype(np.float32)
    body = knee.knee_body(volume, metric_body)
    corrected = knee.n4_corrected(volume, body, voxel)
    arrays = dict(volume=volume, body=body, n4=corrected, slice_ids=np.asarray(slice_ids), voxel_mm=np.asarray(voxel))
    settings = {'contrast': contrast, 'n4_shrink': list(knee.N4_SHRINK), 'n4_iterations': list(knee.N4_ITERATIONS)}
    if contrast == 'knee-PDFS':
        workdir = Path(cache_dir) / 'work' / Path(fname).stem
        fraction, levels = knee.fast_fluid_fraction(corrected, voxel, workdir, fsl_dir)
        arrays['fraction'] = fraction * body
        settings.update(fast_classes=knee.FAST_CLASSES, fast_smoothness=knee.FAST_SMOOTHNESS, class_means=levels,
                        fluid_fraction=float(fraction[body].mean()))
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)
    knee.save_prepared(prepared_path(cache_dir, fname, volume.shape[-2:]), settings, **arrays)
    return Path(fname).name, settings


def dataset_contrast(fname):
    """knee-PD or knee-PDFS from the file's acquisition attribute."""
    import h5py
    from activemri.datasets.fastmri_data import condition_name
    with h5py.File(fname, 'r') as data:
        return condition_name('knee', dict(data.attrs))


def build_maps(cache_dir, image_shape, net_path, names=None):
    """Write the simulator's fluid maps for every prepared volume (or `names`); returns {name: settings}."""
    net = None
    if net_path is not None:
        net = knee.FluidNet(**json.loads(Path(net_path).with_suffix('.json').read_text())['net'])
        net.load_state_dict(torch.load(net_path, map_location='cpu'))
    summaries = {}
    for path in sorted((Path(cache_dir) / 'prepared' / f'{image_shape[0]}x{image_shape[1]}').glob('*.npz')):
        if names is not None and f'{path.stem}.h5' not in names:
            continue
        with np.load(path) as stored:
            prepared = {k: stored[k] for k in stored.files}
        settings = json.loads(str(prepared['settings']))
        body = prepared['body'].astype(bool)
        corrected = prepared['n4'].astype(np.float32)
        if settings['contrast'] == 'knee-PDFS':
            fraction = knee.without_skin_connected(prepared['fraction'].astype(np.float32), body, prepared['voxel_mm'])
            source = 'FAST on N4-corrected PDFS, skin-connected regions removed'
        elif net is None:
            raise SystemExit(f'{path.stem} is PD: pass --net (scripts/preprocess/train_knee_fluid_net.py)')
        else:
            fraction, source = net.fraction(corrected, body), f'FluidNet {Path(net_path).name}'
        share, brightness = knee.fluid_signal_share(fraction, prepared['volume'].astype(np.float32), corrected, body)
        flags = knee.quality_flags(fraction, body)
        if flags:
            share = np.zeros_like(share)
        qc = {'flags': flags, 'excluded': bool(flags), 'fluid_fraction': float(fraction[body].mean()),
              'fluid_share': float(share[body].mean())}
        summaries[f'{path.stem}.h5'] = {**settings, 'source': source, 'fluid_brightness': brightness, 'qc': qc}
        knee.save_knee_maps(cache_dir, f'{path.stem}.h5', prepared['slice_ids'], share, summaries[f'{path.stem}.h5'])
    return summaries


def unprepared_pair_rows(manifest, cache_dir, image_shape):
    """Manifest rows of the PD/PDFS pair volumes (train_knee_fluid_net.manifest_pairs) with no prepared file yet."""
    from train_knee_fluid_net import manifest_pairs
    rows = {row['file']: row for row in csv.DictReader(open(manifest))}
    names = sorted({name for pairs in manifest_pairs(manifest).values() for pair in pairs for name in pair})
    return [rows[name] for name in names if not prepared_path(cache_dir, name, image_shape).exists()]


def stream_prepare(rows, template, cache_dir, fsl_dir, workers, staging, remote, ssh, max_staged):
    """Copy each row's raw volume from `remote` into `staging`, prepare it with `template`'s slice loading (any knee
    FastMRIDataset: slice_kspace reads the file it is given), delete the raw file; yields (name, settings)."""
    staging = Path(staging)
    staging.mkdir(parents=True, exist_ok=True)
    running = {}

    def finished(done):
        for future in done:
            local = running.pop(future)
            local.unlink(missing_ok=True)
            yield future.result()

    with ProcessPoolExecutor(max_workers=workers, initializer=single_threaded) as pool:
        for row in rows:
            while len(running) >= max_staged:
                yield from finished(wait(running, return_when=FIRST_COMPLETED).done)
            local = staging / row['file']
            subprocess.run(['rsync', '-a', '-e', ssh, f"{remote}/{row['hpc_relpath']}", str(local)], check=True)
            running[pool.submit(prepare_one, template, str(local), cache_dir, fsl_dir)] = local
        while running:
            yield from finished(wait(running, return_when=FIRST_COMPLETED).done)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('stage', choices=('prepare', 'stream', 'maps'))
    parser.add_argument('--remote', default=None, help='stream: rsync source of the fastMRI tree, e.g. host:path/knee/data')
    parser.add_argument('--ssh', default='ssh', help='stream: rsync -e command, e.g. an ssh with a ControlPath')
    parser.add_argument('--staging', type=Path, default=Path('/export/scratch/bkadota/fastmri_raw/knee_stream'))
    parser.add_argument('--max-staged', type=int, default=16, help='stream: raw volumes on disk at once (~1.1 GB each)')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--limit', type=int, default=None, help='prepare at most this many volumes (a quick check)')
    parser.add_argument('--fsl-dir', type=Path, default=DEFAULT_FSL)
    parser.add_argument('--cache-dir', type=Path, default=None, help='default: echo_train.knee_tissue_cache')
    parser.add_argument('--net', type=Path, default=None, help='maps: the fluid network checkpoint for PD')
    args, overrides = parser.parse_known_args()
    with initialize_config_dir(config_dir=str(REPO / 'configs'), version_base=None):
        cfg = compose(config_name='config', overrides=[*overrides, 'datasets.num_workers=0', 'echo_train.enabled=false'])
    cache_dir = args.cache_dir or Path(OmegaConf.to_container(cfg.echo_train)['knee_tissue_cache'])
    shape = tuple(cfg.misc.resolution)
    if args.stage == 'maps':
        summaries = build_maps(cache_dir, shape, args.net)
    elif args.stage == 'stream':
        if args.remote is None:
            raise SystemExit('stream needs --remote')
        rows = unprepared_pair_rows(REPO / cfg.datasets.manifest, cache_dir, shape)[:args.limit]
        template = knee_datasets(build_dataloaders(cfg)[0].dataset)[0]
        print(f'{len(rows)} pair volumes to stream from {args.remote} into {cache_dir} at {shape[0]}x{shape[1]}', flush=True)
        start, summaries = time.time(), {}
        for done, (name, settings) in enumerate(stream_prepare(rows, template, cache_dir, args.fsl_dir, args.workers,
                                                               args.staging, args.remote, args.ssh, args.max_staged), 1):
            summaries[name] = settings
            fluid = f", fluid fraction {settings['fluid_fraction']:.1%}" if 'fluid_fraction' in settings else ''
            print(f'[{done}/{len(rows)}] {name} {settings["contrast"]}{fluid} ({time.time() - start:.0f} s)', flush=True)
    else:
        train_loader, val_loader = build_dataloaders(cfg)
        volumes = {}
        for dataset in knee_datasets(train_loader.dataset) + knee_datasets(val_loader.dataset):
            for fname, _ in dataset.examples:
                volumes.setdefault(str(fname), dataset)
        pending = [f for f in sorted(volumes) if not prepared_path(cache_dir, f, shape).exists()][:args.limit]
        print(f'{len(volumes)} knee volumes, {len(pending)} to prepare into {cache_dir} at {shape[0]}x{shape[1]}', flush=True)
        start, summaries = time.time(), {}
        with ProcessPoolExecutor(max_workers=args.workers, initializer=single_threaded) as pool:
            futures = [pool.submit(prepare_one, volumes[f], f, cache_dir, args.fsl_dir) for f in pending]
            for done, future in enumerate(as_completed(futures), 1):
                name, settings = future.result()
                summaries[name] = settings
                fluid = f", fluid fraction {settings['fluid_fraction']:.1%}" if 'fluid_fraction' in settings else ''
                print(f'[{done}/{len(pending)}] {name} {settings["contrast"]}{fluid} ({time.time() - start:.0f} s)', flush=True)
    if summaries:
        log = Path(cache_dir) / f'{args.stage}_{time.strftime("%Y%m%d_%H%M%S")}.json'
        log.write_text(json.dumps(summaries, indent=1))
        print('summary written to', log)
        excluded = sorted(n for n, s in summaries.items() if s.get('qc', {}).get('excluded'))
        if args.stage == 'maps':
            print(f'{len(excluded)} of {len(summaries)} volumes excluded: {excluded}')


if __name__ == '__main__':
    main()
