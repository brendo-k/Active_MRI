"""Checks on a CoreHPC CPU node before any training (check.sbatch). Exits non-zero unless every one passes; writes preflight.json.

  settings  each arm's resolved settings differ from those stored with greedy_blue of the same seed (trained on Yippee) only in
            the kernel file, the data folders and the names
  slices    the loaders find the volumes and slices that greedy_blue logged, and the val slices are those of its stored scores
  kernels   both files have a Gaussian of the named width for every train and val slice; the 1.5 px one is greedy_blue's
  scorer    one val batch of greedy_blue_s42, scored here on the CPU without compilation, against its stored scores

`--reference` holds greedy_blue_s42 / s43 / s44 (.hydra/config.yaml each, last_model.pt of s42) and greedy_blue.npz.

    python reports/loupe_training__spacing_width_r8/analysis/preflight.py --exp-dir <folder> --reference <folder>
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ['TORCHDYNAMO_DISABLE'] = '1'

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import score  # noqa: E402
from tests.test_multistep_launch import composed  # noqa: E402
from tests.test_seqmri_lr_bias_launch import leaves  # noqa: E402
from tests.test_spacing_width_launch import arguments  # noqa: E402

SEEDS = (42, 43, 44)
MAY_DIFFER = {'sampler.spacing_kernels', 'datasets.roots.hpc', 'datasets.roots.local_batch2', 'output.run_name', 'output.out_dir'}
TRAIN_SLICES, VAL_SLICES = 772, 1938  # greedy_blue's log and stored scores
STORED_SCORES = REPO / 'reports' / 'sense_mask__greedy_blue_noise_joint_r8' / 'results' / 'greedy_blue_s42_scores.csv.gz'
SCORER_TOLERANCE_DB = 0.01  # mean over the batch; the CPU runs in full precision, the GPU scores in bf16


def flat(cfg):
    return leaves(OmegaConf.to_container(cfg, resolve=True))


def check_settings(exp_dir, reference):
    differing = {}
    for width in score.WIDTHS:
        for seed in SEEDS:
            arm = f'width_{width}_s{seed}'
            new = flat(composed(arguments('hpc/loupe_training__spacing_width_r8', arm, exp_dir, os.environ['HOME'])))
            old = flat(OmegaConf.load(reference / f'greedy_blue_s{seed}' / '.hydra' / 'config.yaml'))
            differing[arm] = sorted(key for key in new.keys() | old.keys() if new.get(key) != old.get(key))
    return {'differing': differing}, all(set(keys) == MAY_DIFFER for keys in differing.values())


def slice_keys(loader):
    return {f'{Path(fname).name}:{int(slice_id)}' for dataset in loader.dataset.datasets for fname, slice_id in dataset.examples}


def check_slices_and_kernels(exp_dir, reference):
    cfg = composed(arguments('hpc/loupe_training__spacing_width_r8', 'width_1.0px_s42', exp_dir, os.environ['HOME']))
    cfg.datasets.val_limit_volumes = 1.0
    train, val = (slice_keys(loader) for loader in score.parent.build_dataloaders(cfg))
    stored = set(pd.read_csv(STORED_SCORES, usecols=['key']).key)
    files = score.load_kernels(exp_dir / 'kernels')
    centre = score.parent.KERNEL_RADIUS
    neighbour = {width: float(file.windows[0, centre, centre + 1]) for width, file in files.items()}
    expected = {width: float(np.exp(-1 / (2 * float(width.removesuffix('px')) ** 2))) for width in files}
    greedy_blue = score.parent.SpacingKernels(reference / 'greedy_blue.npz')
    slices = {'train': len(train), 'val': len(val), 'val_as_stored': val == stored}
    kernels = {'weight_one_pixel_away': neighbour, 'missing': {width: len((train | val) - file.rows.keys()) for width, file in files.items()},
               'one_kernel_each': all(len(file.windows) == 1 for file in files.values()),
               'width_1.5px_is_greedy_blue': bool(np.array_equal(files['1.5px'].windows, greedy_blue.windows))}
    passed = (slices == {'train': TRAIN_SLICES, 'val': VAL_SLICES, 'val_as_stored': True} and kernels['width_1.5px_is_greedy_blue']
              and kernels['one_kernel_each'] and not any(kernels['missing'].values())
              and all(np.isclose(neighbour[width], expected[width]) for width in files))
    return {'slices': slices, 'kernels': kernels}, passed


def check_scorer(exp_dir, reference):
    cfg = composed(arguments('hpc/loupe_training__spacing_width_r8', 'width_1.5px_s42', exp_dir, os.environ['HOME']))
    cfg.datasets.val_limit_volumes = 1.0
    batch = next(iter(score.parent.build_dataloaders(cfg)[1]))
    model = score.parent.load_networks(reference / 'greedy_blue_s42', 'cpu')[0]
    kernels = {'1.5px': score.load_kernels(exp_dir / 'kernels')['1.5px']}
    new = pd.DataFrame(score.score_batch('greedy_blue_s42', model, kernels, batch, 'cpu')).set_index('key')
    stored = pd.read_csv(STORED_SCORES)
    stored = stored[stored.spacing == 'trained'].set_index('key').loc[new.index]
    difference = new.psnr - stored.psnr
    result = {'slices': len(new), 'mean_difference_db': float(difference.mean()), 'largest_difference_db': float(difference.abs().max()),
              'same_sample_counts': bool((new.samples == stored.samples).all())}
    return result, abs(result['mean_difference_db']) <= SCORER_TOLERANCE_DB and result['same_sample_counts']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--exp-dir', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    args = parser.parse_args()
    results, passed = {}, {}
    for name, check in (('settings', check_settings), ('slices_and_kernels', check_slices_and_kernels), ('scorer', check_scorer)):
        results[name], passed[name] = check(args.exp_dir, args.reference)
        print(name, 'passed' if passed[name] else 'FAILED', json.dumps(results[name]), flush=True)
    (args.exp_dir / 'preflight.json').write_text(json.dumps({'passed': passed, **results}, indent=1) + '\n')
    sys.exit(0 if all(passed.values()) else 1)


if __name__ == '__main__':
    main()
