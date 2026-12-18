"""Compares the short identity-check runs (scripts/launch/local/sense_mask__loss_region_r8/identity_check.sh).

Pass = old_a and old_b are bitwise equal (the short run is reproducible) and new_whole equals them bitwise in every
weight and in the validation loss, while new_region differs (the option does change training).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # checkpoints pickle activemri's TrainConfig

EXP_DIR = Path('/export/scratch/bkadota/sense_mask__loss_region_r8')
OUT = Path(__file__).resolve().parents[1] / 'results' / 'identity.json'
PAIRS = [('old_a', 'old_b'), ('old_a', 'new_whole'), ('old_b', 'new_whole'), ('old_a', 'new_region')]


def load(label):
    checkpoint = torch.load(EXP_DIR / 'identity' / label / 'last_model.pt', map_location='cpu', weights_only=False)
    return checkpoint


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
    steps = {label: int(run['epoch']) + 1 for label, run in runs.items()}
    results = {f'{first}_vs_{second}': compare(runs[first], runs[second]) for first, second in PAIRS}
    bitwise = lambda key: results[key]['tensors_differing'] == 0 and results[key]['val_loss_equal']
    verdict = {
        'old_code_reproducible': bitwise('old_a_vs_old_b'),
        'whole_loss_bit_identical_to_old_code': bitwise('old_a_vs_new_whole') and bitwise('old_b_vs_new_whole'),
        'region_loss_changes_training': results['old_a_vs_new_region']['tensors_differing'] > 0,
    }
    verdict['reuse_condition_met'] = all(verdict.values())
    payload = {'epochs': steps, 'pairs': results, 'verdict': verdict}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(verdict, indent=2))


if __name__ == '__main__':
    main()
