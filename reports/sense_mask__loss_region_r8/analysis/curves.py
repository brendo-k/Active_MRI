"""Training curves and gradient statistics of all 12 runs, from wandb (project SeqMRI).

Per arm and epoch (results/curves.csv): mean training loss (whole arms: L1 over the image; region arms: L1 inside the
metric mask, so the two are not on one scale), validation PSNR / SSIM in the metric mask on the trainer's val subset
(every 5 epochs), median gradient norms (total, reconstructor, sensitivity net, sampler; before clipping) and the share
of steps whose non-sampler gradient norm exceeded the clip (grad_clip_norm = 1.0, so it was clipped).
Per arm (results/grad_stats.json): the same gradient readouts over all steps.
Per arm (results/run_checks.json): validity readouts as in the parked report: the number of flat-mask warm-up batches
(train/flat_mask_batch = 1) and the last epoch (1-based) holding one, which must be <= 12; and the wall-clock training
time (wandb _runtime, minutes).

A mean taken inside the mask scales each pixel's gradient by about 1 / (mask share of the image) against the
whole-image mean, so the region arms are expected to show larger gradient norms; this checks whether clipping then
fires often enough to change the training.

    python reports/sense_mask__loss_region_r8/analysis/curves.py   # delete results/curves.csv to fetch again
"""
import json

import numpy as np
import pandas as pd

from common import ARMS, RESULTS, wandb_id

STEP_KEYS = ['train/loss', 'grad/total_norm', 'grad/clipped', 'grad/sampler_clipped', 'grad/reconstructor_norm',
             'grad/sensetivity_net_norm', 'grad/sampler_norm', '_step']
VAL_KEYS = ['epoch', 'val/PSNR_Masked', 'val/SSIM_Masked', 'val/brain/PSNR', 'val/knee/PSNR']
NORMS = ('grad/total_norm', 'grad/reconstructor_norm', 'grad/sensetivity_net_norm', 'grad/sampler_norm')


def fetch(api, arm):
    run = api.run(f'{api.default_entity}/SeqMRI/{wandb_id(arm)}')
    steps = pd.DataFrame(run.scan_history(keys=STEP_KEYS)).dropna().sort_values('_step')
    ends = pd.DataFrame(run.scan_history(keys=['epoch', '_step'])).dropna().sort_values('_step')
    steps['epoch'] = ends.epoch.values[np.minimum(np.searchsorted(ends._step.values, steps._step.values), len(ends) - 1)]
    per_epoch = steps.groupby('epoch').agg(
        train_loss=('train/loss', 'mean'), clipped_share=('grad/clipped', 'mean'),
        sampler_clipped_share=('grad/sampler_clipped', 'mean'),
        **{f'{name.split("/")[1]}_median': (name, 'median') for name in NORMS}).reset_index()
    val = pd.DataFrame(run.scan_history(keys=VAL_KEYS)).dropna()
    merged = per_epoch.merge(val, on='epoch', how='left')
    merged.insert(0, 'arm', arm)
    flat = pd.DataFrame(run.scan_history(keys=['train/flat_mask_batch', '_step'])).dropna().sort_values('_step')
    flat['epoch'] = ends.epoch.values[np.minimum(np.searchsorted(ends._step.values, flat._step.values), len(ends) - 1)]
    flat_epochs = flat.epoch[flat['train/flat_mask_batch'] > 0]
    checks = {'logged_batches': len(flat), 'flat_batches': int(len(flat_epochs)),
              'last_flat_epoch_1based': int(flat_epochs.max()) + 1 if len(flat_epochs) else None,
              'runtime_min': float(run.summary.get('_runtime', float('nan'))) / 60}
    summary = {'steps': len(steps), 'clipped_share': float(steps['grad/clipped'].mean()),
               'sampler_clipped_share': float(steps['grad/sampler_clipped'].mean()),
               **{f'{name.split("/")[1]}_median': float(steps[name].median()) for name in NORMS},
               **{f'{name.split("/")[1]}_p95': float(steps[name].quantile(0.95)) for name in NORMS}}
    return merged, summary, checks


def main():
    cache = RESULTS / 'curves.csv'
    if cache.exists():
        print(f'{cache} exists; delete it to fetch again')
        return
    import wandb
    api = wandb.Api(timeout=60)
    frames, summaries, checks = [], {}, {}
    for arm in ARMS:
        frame, summaries[arm], checks[arm] = fetch(api, arm)
        frames.append(frame)
        print(arm, json.dumps({key: round(value, 4) for key, value in summaries[arm].items()}), checks[arm], flush=True)
    pd.concat(frames).to_csv(cache, index=False)
    (RESULTS / 'grad_stats.json').write_text(json.dumps(summaries, indent=1) + '\n')
    (RESULTS / 'run_checks.json').write_text(json.dumps(checks, indent=1) + '\n')


if __name__ == '__main__':
    main()
