"""Training curves and run checks of the twelve runs.

The six new runs are read from wandb (project SeqMRI) with the readouts of reports/sense_mask__outline_support_r8
analysis/curves.py: per epoch, mean training loss, validation PSNR / SSIM in the metric mask on the trainer's val subset
(every 5 epochs), median gradient norms before clipping and the share of clipped steps; per run, the flat-mask warm-up
batches and the last epoch (1-based) holding one (must be <= 12), and the wall-clock training time (wandb _runtime,
minutes). For the new runs, train_loss is the total loss (output L1 + mean cascade L1); final_loss is the output's L1
alone, comparable with the controls' train_loss, and cascade_loss_c1..c5 are the L1 of each cascade's decode (all L1
inside the metric mask). The reused arms' rows (null_region, outline_region) are copied from
reports/sense_mask__outline_support_r8/results/curves.csv and run_checks.json, fetched there by the same code.

    python reports/sense_mask__cascade_supervision_r8/analysis/curves.py   # delete results/curves.csv to fetch again
"""
import json

import numpy as np
import pandas as pd

from common import ARMS, NEW_ARMS, REPO, RESULTS, wandb_id

CONTROL_RESULTS = REPO / 'reports' / 'sense_mask__outline_support_r8' / 'results'
CASCADE_KEYS = [f'train/cascade_loss/c{index}' for index in range(1, 6)]
STEP_KEYS = ['train/loss', 'train/final_loss', *CASCADE_KEYS, 'grad/total_norm', 'grad/clipped', 'grad/sampler_clipped',
             'grad/reconstructor_norm', 'grad/sensetivity_net_norm', 'grad/sampler_norm', '_step']
VAL_KEYS = ['epoch', 'val/PSNR_Masked', 'val/SSIM_Masked', 'val/brain/PSNR', 'val/knee/PSNR']
NORMS = ('grad/total_norm', 'grad/reconstructor_norm', 'grad/sensetivity_net_norm', 'grad/sampler_norm')


def epoch_of(steps, ends):
    return ends.epoch.values[np.minimum(np.searchsorted(ends._step.values, steps._step.values), len(ends) - 1)]


def fetch(api, name):
    run = api.run(f'{api.default_entity}/SeqMRI/{wandb_id(name)}')
    steps = pd.DataFrame(run.scan_history(keys=STEP_KEYS)).dropna().sort_values('_step')
    ends = pd.DataFrame(run.scan_history(keys=['epoch', '_step'])).dropna().sort_values('_step')
    steps['epoch'] = epoch_of(steps, ends)
    per_epoch = steps.groupby('epoch').agg(
        train_loss=('train/loss', 'mean'), final_loss=('train/final_loss', 'mean'),
        **{f'cascade_loss_c{index}': (key, 'mean') for index, key in enumerate(CASCADE_KEYS, start=1)},
        clipped_share=('grad/clipped', 'mean'), sampler_clipped_share=('grad/sampler_clipped', 'mean'),
        **{f'{key.split("/")[1]}_median': (key, 'median') for key in NORMS}).reset_index()
    val = pd.DataFrame(run.scan_history(keys=VAL_KEYS)).dropna()
    merged = per_epoch.merge(val, on='epoch', how='left')
    merged.insert(0, 'arm', name)
    flat = pd.DataFrame(run.scan_history(keys=['train/flat_mask_batch', '_step'])).dropna().sort_values('_step')
    flat['epoch'] = epoch_of(flat, ends)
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
    reused = tuple(name for name in ARMS if name not in NEW_ARMS)
    control = pd.read_csv(CONTROL_RESULTS / 'curves.csv', keep_default_na=False, na_values=[''])
    control = control[control.arm.isin(reused)].assign(final_loss=lambda frame: frame.train_loss)
    assert set(control.arm) == set(reused), sorted(set(control.arm))
    control_checks = json.loads((CONTROL_RESULTS / 'run_checks.json').read_text())
    for name in reused:
        assert control_checks[name]['wandb_id'] == wandb_id(name), name
        checks[name] = {**control_checks[name], 'source': control_checks[name].get('source', 'sense_mask__outline_support_r8')}
    pd.concat([control, *frames]).to_csv(cache, index=False)
    (RESULTS / 'run_checks.json').write_text(json.dumps(checks, indent=1) + '\n')


if __name__ == '__main__':
    main()
