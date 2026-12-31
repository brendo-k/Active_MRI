"""Training curves of the five new runs and their controls, parsed from the trainers' logs into results/curves.csv: per epoch the training
loss, the validation loss and the trainer's own PSNR and SSIM on the FLAIR dev half (each sampler's fixed test draw).

    python reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/curves.py
"""
import re

import pandas as pd

from common import CONTROLS, PAIRS, RESULTS, run_dir

EPOCH = re.compile(r'Epoch = \[\s*(\d+)/\s*(\d+)\] TrainLoss = (\S+) ValLoss = (\S+) .*?TrainTime = ([\d.]+)s')
METRICS = re.compile(r'\[brain\] .*?PSNR=(\S+) SSIM=(\S+)')


def curves(name):
    rows, latest = [], None
    for line in (run_dir(name) / 'train_sequential.log').read_text().splitlines():
        if found := METRICS.search(line):
            latest = tuple(map(float, found.groups()))
        elif found := EPOCH.search(line):
            epoch, epochs, train, val, seconds = found.groups()
            rows.append({'run': name, 'epoch': int(epoch), 'epochs': int(epochs), 'train_loss': float(train), 'val_loss': float(val),
                         'val_psnr': latest[0], 'val_ssim': latest[1], 'train_seconds': float(seconds)})
    return rows


def main():
    table = pd.DataFrame([row for name in (*PAIRS, *CONTROLS) for row in curves(name)])
    table.to_csv(RESULTS / 'curves.csv', index=False)
    last = table[table.epoch == table.epochs].set_index('run')
    print(last[['train_loss', 'val_loss', 'val_psnr', 'val_ssim']].to_string())
    print('minutes of training per run:', (table.groupby('run').train_seconds.sum() / 60).round(1).to_dict())


if __name__ == '__main__':
    main()
