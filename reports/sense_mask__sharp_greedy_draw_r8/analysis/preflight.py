"""Compares the short runs of scripts/launch/local/sense_mask__sharp_greedy_draw_r8/preflight.sh.

Pass = this code's short average_s42 run equals the one stored by its own experiment's identity check bitwise, in every weight and in
the validation loss (so the reused average and null_region runs are this code's and environment's), and greedy_sharp_s42 differs
from it and from the wide-kernel arm's stored short run (the kernel file changes training).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # checkpoints pickle activemri's TrainConfig

RUNS = Path('/export/scratch/bkadota/sense_mask__sharp_greedy_draw_r8/preflight')
PARENT = Path('/export/scratch/bkadota/sense_mask__support_spacing_joint_r8/identity/new_average')
WIDE = Path('/export/scratch/bkadota/sense_mask__greedy_blue_noise_joint_r8/preflight/greedy_blue_s42')
OUT = Path(__file__).resolve().parents[1] / 'results' / 'preflight.json'


def load(folder):
    return torch.load(folder / 'last_model.pt', map_location='cpu', weights_only=False)


def compare(first, second):
    a, b = first['model'], second['model']
    assert a.keys() == b.keys()
    return {'tensors': len(a), 'tensors_differing': sum(not torch.equal(a[name], b[name]) for name in a),
            'val_loss': [float(first['best_val_loss']), float(second['best_val_loss'])]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, default=RUNS)
    args = parser.parse_args()
    parent, wide, average, sharp = load(PARENT), load(WIDE), load(args.runs / 'average_s42'), load(args.runs / 'greedy_sharp_s42')
    pairs = {'parent_average_vs_average_now': compare(parent, average), 'average_now_vs_greedy_sharp': compare(average, sharp),
             'greedy_blue_vs_greedy_sharp': compare(wide, sharp)}
    same = {name: pair['tensors_differing'] == 0 and pair['val_loss'][0] == pair['val_loss'][1] for name, pair in pairs.items()}
    verdict = {'average_reproduced_bit_for_bit': same['parent_average_vs_average_now'],
               'greedy_sharp_trains_differently': not same['average_now_vs_greedy_sharp'] and not same['greedy_blue_vs_greedy_sharp']}
    verdict['passed'] = all(verdict.values())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({'pairs': pairs, 'verdict': verdict}, indent=2) + '\n')
    print(json.dumps({'pairs': pairs, 'verdict': verdict}, indent=2))


if __name__ == '__main__':
    main()
