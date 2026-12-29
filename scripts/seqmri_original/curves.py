"""Read the original trainer's tensorboardX event file into one JSON row per epoch (run with the torch 1.7.1 env).

    python3.8 scripts/seqmri_original/curves.py --run <exp dir> --out <curves.json>

train_loss is the mean of the per-step Train_Loss, val_loss their Dev_Loss (mean over batches), as the port logs them.
"""
import argparse
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
from tensorboardX.proto import event_pb2


def scalars(path):
    out = defaultdict(list)
    data = path.read_bytes()
    pos = 0
    while pos < len(data):
        length = struct.unpack('<Q', data[pos:pos + 8])[0]
        event = event_pb2.Event.FromString(data[pos + 12:pos + 12 + length])
        pos += 12 + length + 4
        for value in event.summary.value:
            out[value.tag].append((event.step, value.simple_value))
    return {tag: np.array([v for _, v in sorted(rows)]) for tag, rows in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    files = list((args.run / 'summary').glob('events.*'))
    assert len(files) == 1, files
    s = scalars(files[0])
    epochs = len(s['Dev_Loss'])
    steps = s['Train_Loss'].reshape(epochs, -1)
    rows = [{'epoch': e + 1, 'train_loss': float(steps[e].mean()), 'val_loss': float(s['Dev_Loss'][e]),
             'val_ssim': float(s['Dev_SSIM'][e]), 'val_psnr': float(s['Dev_PSNR'][e]),
             'train_ssim': float(s['Train_SSIM'][e]), 'train_psnr': float(s['Train_PSNR'][e])} for e in range(epochs)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'run': args.run.name, 'steps_per_epoch': steps.shape[1], 'epochs': rows}, indent=1))
    print(epochs, 'epochs of', steps.shape[1], 'steps; last', rows[-1])


if __name__ == '__main__':
    main()
