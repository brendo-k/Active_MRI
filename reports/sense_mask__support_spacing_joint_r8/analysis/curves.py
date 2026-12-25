"""Training curves and run checks: the nine new runs from wandb (project SeqMRI), null_region's rows from
reports/sense_mask__outline_support_r8/results (fetched there by the same readouts).

Per epoch: mean training loss (L1 in the metric mask), validation PSNR / SSIM in the metric mask on the trainer's val subset
(every 5 epochs). Per run: flat-mask warm-up batches, the last epoch (1-based) holding one (must be <= 12), logged steps,
and wall-clock training time (minutes).

    python reports/sense_mask__support_spacing_joint_r8/analysis/curves.py   # delete results/curves.csv to fetch again
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPORT = Path(__file__).resolve().parents[1]
RESULTS = REPORT / 'results'
BASELINE = REPORT.parent / 'sense_mask__outline_support_r8' / 'results'
RUNS = Path('/export/scratch/bkadota/sense_mask__support_spacing_joint_r8/runs')
NEW = [f'{arm}_s{seed}' for seed in (42, 43, 44) for arm in ('own', 'average', 'other')]
REUSED = [f'null_region_s{seed}' for seed in (42, 43, 44)]
VAL_KEYS = ['epoch', 'val/PSNR_Masked', 'val/SSIM_Masked']
COLUMNS = ['arm', 'epoch', 'train_loss', *VAL_KEYS[1:]]


def wandb_id(name):
    folders = sorted((RUNS / name / 'wandb').glob('run-*-*'))
    if len(folders) != 1:
        raise RuntimeError(f'{name}: expected one wandb run folder, found {[folder.name for folder in folders]}')
    return folders[0].name.rsplit('-', 1)[1]


def epoch_of(steps, ends):
    return ends.epoch.values[np.minimum(np.searchsorted(ends._step.values, steps._step.values), len(ends) - 1)]


def fetch(api, name):
    run = api.run(f'{api.default_entity}/SeqMRI/{wandb_id(name)}')
    history = lambda keys: pd.DataFrame(run.scan_history(keys=keys)).dropna()
    ends = history(['epoch', '_step']).sort_values('_step')
    steps = history(['train/loss', 'train/flat_mask_batch', '_step']).sort_values('_step')
    steps['epoch'] = epoch_of(steps, ends)
    curve = steps.groupby('epoch')['train/loss'].mean().rename('train_loss').reset_index()
    curve = curve.merge(history(VAL_KEYS), on='epoch', how='left')
    curve.insert(0, 'arm', name)
    flat = steps.epoch[steps['train/flat_mask_batch'] > 0]
    return curve[COLUMNS], {'wandb_id': wandb_id(name), 'steps': len(steps), 'flat_batches': len(flat),
                            'last_flat_epoch_1based': int(flat.max()) + 1, 'runtime_min': float(run.summary['_runtime']) / 60}


def main():
    cache = RESULTS / 'curves.csv'
    if cache.exists():
        print(f'{cache} exists; delete it to fetch again')
        return
    import wandb
    api = wandb.Api(timeout=60)
    baseline = pd.read_csv(BASELINE / 'curves.csv', keep_default_na=False, na_values=[''])
    baseline_checks = json.loads((BASELINE / 'run_checks.json').read_text())
    frames = [baseline.loc[baseline.arm.isin(REUSED), COLUMNS]]
    assert set(frames[0].arm) == set(REUSED)
    checks = {name: baseline_checks[name] for name in REUSED}
    for name in NEW:
        curve, checks[name] = fetch(api, name)
        frames.append(curve)
        print(name, checks[name], flush=True)
    pd.concat(frames).to_csv(cache, index=False)
    (RESULTS / 'run_checks.json').write_text(json.dumps(checks, indent=1) + '\n')


if __name__ == '__main__':
    main()
