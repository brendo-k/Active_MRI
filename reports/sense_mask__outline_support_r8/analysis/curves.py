"""Training curves and run checks of the nine runs.

The outline arms are read from wandb (project SeqMRI) with the same readouts as reports/sense_mask__loss_region_r8
analysis/curves.py: per epoch, mean training loss (L1 inside the metric mask), validation PSNR / SSIM in the metric mask
on the trainer's val subset (every 5 epochs), median gradient norms before clipping and the share of clipped steps; per
run, the flat-mask warm-up batches (train/flat_mask_batch = 1) and the last epoch (1-based) holding one (must be <= 12),
and the wall-clock training time (wandb _runtime, minutes). The reused arms' rows are copied from that report's
results/curves.csv and run_checks.json (fetched there by the same code), so all nine sit in results/curves.csv.

    python reports/sense_mask__outline_support_r8/analysis/curves.py   # delete results/curves.csv to fetch again
"""
import json

import numpy as np
import pandas as pd

from common import CONTROL_RESULTS, NEW_ARMS, RESULTS, wandb_id

STEP_KEYS = ['train/loss', 'grad/total_norm', 'grad/clipped', 'grad/sampler_clipped', 'grad/reconstructor_norm',
             'grad/sensetivity_net_norm', 'grad/sampler_norm', '_step']
VAL_KEYS = ['epoch', 'val/PSNR_Masked', 'val/SSIM_Masked', 'val/brain/PSNR', 'val/knee/PSNR']
NORMS = ('grad/total_norm', 'grad/reconstructor_norm', 'grad/sensetivity_net_norm', 'grad/sampler_norm')
CONTROL_ARMS = tuple(f'{method}_region_s{seed}' for method in ('null', 'pre') for seed in (42, 43, 44))


def fetch(api, name):
    run = api.run(f'{api.default_entity}/SeqMRI/{wandb_id(name)}')
    steps = pd.DataFrame(run.scan_history(keys=STEP_KEYS)).dropna().sort_values('_step')
    ends = pd.DataFrame(run.scan_history(keys=['epoch', '_step'])).dropna().sort_values('_step')
    steps['epoch'] = ends.epoch.values[np.minimum(np.searchsorted(ends._step.values, steps._step.values), len(ends) - 1)]
    per_epoch = steps.groupby('epoch').agg(
        train_loss=('train/loss', 'mean'), clipped_share=('grad/clipped', 'mean'),
        sampler_clipped_share=('grad/sampler_clipped', 'mean'),
        **{f'{key.split("/")[1]}_median': (key, 'median') for key in NORMS}).reset_index()
    val = pd.DataFrame(run.scan_history(keys=VAL_KEYS)).dropna()
    merged = per_epoch.merge(val, on='epoch', how='left')
    merged.insert(0, 'arm', name)
    flat = pd.DataFrame(run.scan_history(keys=['train/flat_mask_batch', '_step'])).dropna().sort_values('_step')
    flat['epoch'] = ends.epoch.values[np.minimum(np.searchsorted(ends._step.values, flat._step.values), len(ends) - 1)]
    flat_epochs = flat.epoch[flat['train/flat_mask_batch'] > 0]
    checks = {'wandb_id': wandb_id(name), 'logged_batches': len(flat), 'flat_batches': int(len(flat_epochs)),
              'last_flat_epoch_1based': int(flat_epochs.max()) + 1 if len(flat_epochs) else None,
              'runtime_min': float(run.summary.get('_runtime', float('nan'))) / 60,
              'steps': len(steps), 'clipped_share': float(steps['grad/clipped'].mean())}
    return merged, checks


def main():
    cache = RESULTS / 'curves.csv'
    if cache.exists():
        print(f'{cache} exists; delete it to fetch again')
        return
    import wandb
    api = wandb.Api(timeout=60)
    frames, checks = [], {}
    for name in NEW_ARMS:
        frame, checks[name] = fetch(api, name)
        frames.append(frame)
        print(name, checks[name], flush=True)
    control = pd.read_csv(CONTROL_RESULTS / 'curves.csv', keep_default_na=False, na_values=[''])
    control = control[control.arm.isin(CONTROL_ARMS)]
    assert set(control.arm) == set(CONTROL_ARMS), sorted(set(control.arm))
    control_checks = json.loads((CONTROL_RESULTS / 'run_checks.json').read_text())
    for name in CONTROL_ARMS:
        checks[name] = {**control_checks[name], 'wandb_id': wandb_id(name), 'source': 'sense_mask__loss_region_r8'}
    pd.concat([control, *frames]).to_csv(cache, index=False)
    (RESULTS / 'run_checks.json').write_text(json.dumps(checks, indent=1) + '\n')


if __name__ == '__main__':
    main()
