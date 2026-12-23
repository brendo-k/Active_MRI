"""Compares the short identity-check runs (scripts/launch/local/sense_mask__cascade_supervision_r8/identity_check.sh).

Pass = new_null equals old_null (0270e32) and new_outline equals old_outline (6c09905) bitwise in every weight and in
the validation loss, so the reused final-loss arms train identically at this run state, while each *_cascade run differs
from its final-loss twin (loss.cascade_weight=1 does change training).

    python reports/sense_mask__cascade_supervision_r8/analysis/identity.py
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # checkpoints pickle activemri's TrainConfig

EXP_DIR = Path('/export/scratch/bkadota/sense_mask__cascade_supervision_r8')
OUT = Path(__file__).resolve().parents[1] / 'results' / 'identity.json'
PAIRS = [('old_null', 'new_null'), ('old_outline', 'new_outline'),
         ('new_null', 'new_null_cascade'), ('new_outline', 'new_outline_cascade')]


def load(label):
    return torch.load(EXP_DIR / 'identity' / label / 'last_model.pt', map_location='cpu', weights_only=False)


def compare(first, second):
    a, b = first['model'], second['model']
    assert a.keys() == b.keys()
    differing = [name for name in a if not torch.equal(a[name], b[name])]
    max_abs = max(((a[name].float() - b[name].float()).abs().max().item() for name in differing), default=0.0)
    return {'tensors': len(a), 'tensors_differing': len(differing), 'max_abs_weight_diff': max_abs,
            'first_differing': differing[:5],
            'val_loss': [float(first['best_val_loss']), float(second['best_val_loss'])],
            'val_loss_equal': float(first['best_val_loss']) == float(second['best_val_loss'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    runs = {label: load(label) for label in {name for pair in PAIRS for name in pair}}
    results = {f'{first}_vs_{second}': compare(runs[first], runs[second]) for first, second in PAIRS}
    bitwise = lambda key: results[key]['tensors_differing'] == 0 and results[key]['val_loss_equal']  # noqa: E731
    verdict = {
        'null_region_bit_identical_to_old_code': bitwise('old_null_vs_new_null'),
        'outline_region_bit_identical_to_old_code': bitwise('old_outline_vs_new_outline'),
        'cascade_loss_changes_null_training': results['new_null_vs_new_null_cascade']['tensors_differing'] > 0,
        'cascade_loss_changes_outline_training': results['new_outline_vs_new_outline_cascade']['tensors_differing'] > 0,
    }
    verdict['reuse_condition_met'] = all(verdict.values())
    payload = {'epochs': {label: int(run['epoch']) + 1 for label, run in runs.items()},
               'cascade_loss_weight': {label: float(getattr(run['options'], 'cascade_loss_weight', 0.0))
                                       for label, run in runs.items()},
               'pairs': results, 'verdict': verdict}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(verdict, indent=2))


if __name__ == '__main__':
    main()
