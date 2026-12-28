"""Copy the original trainer's per-epoch curves to wandb, under the names the port logs (train_loss, val_loss, val_ssim).

    python scripts/seqmri_original/log_wandb.py --curves <curves.json> --project seqmri_paper_replication --dir <scratch>
"""
import argparse
import json
from pathlib import Path

import wandb


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--curves', type=Path, required=True)
    p.add_argument('--project', required=True)
    p.add_argument('--dir', required=True)
    args = p.parse_args()
    curves = json.loads(args.curves.read_text())
    run = wandb.init(project=args.project, name=curves['run'], dir=args.dir,
                     notes="the authors' original code (cf503ae, torch 1.7.1), LOUPE 2D 8x, upright, seed 42; copied "
                           'from its tensorboardX log', config={'arm': 'L', 'seed': 42, 'rotate': False,
                                                                'code': 'original cf503ae', 'copied_from': 'tensorboardX'})
    for row in curves['epochs']:
        run.log(row)
    run.finish()


if __name__ == '__main__':
    main()
