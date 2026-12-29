"""How steady the versions' differences are over the ten fine-tuning epochs (added after the first scores were read).

From the training logs: the trainer's validation PSNR (dev half, pooled over its batches, logged to 0.01 dB, so not the
per-slice mean of contrasts_dev.md) after every epoch, and its difference from the control of the same repeat. The interval
of contrasts_dev.md resamples volumes; it does not contain this epoch-to-epoch noise.

    .venv/bin/python reports/multistep_adaptivity__fixed_learned_map_r8/analysis/epochs.py \
        --runs /export/scratch/bkadota/multistep_adaptivity__fixed_learned_map_r8/runs \
        --out reports/multistep_adaptivity__fixed_learned_map_r8/epochs
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

STARTS = Path('/export/scratch/bkadota/sdd_sync/runs')
REPEATS = {'L': ('s42', 's43', 's44'), 'F': ('r1', 'r2')}
SAMPLER = {'L': 'LOUPE', 'F': 'SeqMRI'}
VERSIONS = ('shifted', 'fixed', 'learned')
FULL_RATE_EPOCHS = 8
VALIDATION_PSNR = re.compile(r'\[brain\][^\n]*? PSNR=([\d.]+)')


def curve(run):
    log = run / 'train_sequential.log'
    return np.array([float(value) for value in VALIDATION_PSNR.findall(log.read_text(errors='replace'))]) if log.exists() else np.array([])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='output stem: <out>.json and <out>.md')
    args = parser.parse_args()
    curves = {f'{group}_{version}_{repeat}': curve(args.runs / f'{group}_{version}_{repeat}')
              for group, repeats in REPEATS.items() for version in VERSIONS for repeat in repeats}
    curves = {run: values for run, values in curves.items() if len(values) == 10}
    starts = {name: curve(STARTS / name)[-10:] for name in ('L_blue_s42', 'L_blue_s43', 'L_blue_s44', 'F_blue_s42')}
    result = {'psnr_db': {run: values.tolist() for run, values in curves.items()},
              'scatter_db': {run: float(values[:FULL_RATE_EPOCHS].std(ddof=1)) for run, values in curves.items()},
              'start_last_10_epochs_db': {run: [float(values.mean()), float(values.std(ddof=1))] for run, values in starts.items()},
              'difference_db': {}}
    lines = ['Validation PSNR in the training loop minus the control\'s of the same repeat (dB), after each epoch.', '',
             '| Sampler | Version | Repeat | Epochs 1 to 10 | Mean | SD over epochs | Last |', '|---|---|---|---|---|---|---|']
    for group, repeats in REPEATS.items():
        for version in VERSIONS[1:]:
            for repeat in repeats:
                run, control = f'{group}_{version}_{repeat}', f'{group}_shifted_{repeat}'
                if run not in curves or control not in curves:
                    continue
                difference = curves[run] - curves[control]
                result['difference_db'][f'{run} - {control}'] = {'epochs': difference.round(4).tolist(), 'mean': float(difference.mean()),
                                                                'sd': float(difference.std(ddof=1)), 'last': float(difference[-1])}
                lines.append(f"| {SAMPLER[group]} | {version} | {repeat} | {' '.join(f'{d:+.2f}' for d in difference)} | "
                             f'{difference.mean():+.3f} | {difference.std(ddof=1):.3f} | {difference[-1]:+.2f} |')
    lines += ['', 'Scatter of one run: SD of its validation PSNR over the eight epochs at full rates (dB).', '', '| Run | Scatter (dB) |', '|---|---|',
              *(f'| {run} | {value:.3f} |' for run, value in result['scatter_db'].items()),
              *(f'| {run}, its own last 10 epochs | {sd:.3f} |' for run, (_, sd) in result['start_last_10_epochs_db'].items())]
    args.out.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
    args.out.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
