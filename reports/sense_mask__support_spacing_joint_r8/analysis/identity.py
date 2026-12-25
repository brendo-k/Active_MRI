"""Compares the short runs of scripts/launch/local/sense_mask__support_spacing_joint_r8/identity_check.sh.

Pass = old_a and old_b are bitwise equal (the short run is reproducible), new_control equals them bitwise in every weight and
in the validation loss (the reused null_region runs are this code's baseline), and the three new arms differ from it and
from each other (the option changes training).
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # checkpoints pickle activemri's TrainConfig

RUNS = Path('/export/scratch/bkadota/sense_mask__support_spacing_joint_r8/identity')
OUT = Path(__file__).resolve().parents[1] / 'results' / 'identity.json'
NEW_ARMS = ('new_own', 'new_average', 'new_other')


def compare(first, second):
    a, b = first['model'], second['model']
    assert a.keys() == b.keys()
    differing = [name for name in a if not torch.equal(a[name], b[name])]
    return {'tensors': len(a), 'tensors_differing': len(differing),
            'max_abs_weight_diff': max(((a[n].float() - b[n].float()).abs().max().item() for n in differing), default=0.0),
            'val_loss': [float(first['best_val_loss']), float(second['best_val_loss'])]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, default=RUNS)
    args = parser.parse_args()
    runs = {label: torch.load(args.runs / label / 'last_model.pt', map_location='cpu', weights_only=False)
            for label in ('old_a', 'old_b', 'new_control', *NEW_ARMS)}
    pairs = [('old_a', 'old_b'), ('old_a', 'new_control'), *(('new_control', arm) for arm in NEW_ARMS),
             *itertools.combinations(NEW_ARMS, 2)]
    results = {f'{a}_vs_{b}': compare(runs[a], runs[b]) for a, b in pairs}
    same = {name: r['tensors_differing'] == 0 and r['val_loss'][0] == r['val_loss'][1] for name, r in results.items()}
    verdict = {'old_code_reproducible': same['old_a_vs_old_b'],
               'baseline_bit_identical_to_0270e32': same['old_a_vs_new_control'],
               'every_new_arm_trains_differently': not any(same[f'{a}_vs_{b}'] for a, b in pairs[2:])}
    verdict['reuse_condition_met'] = all(verdict.values())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({'pairs': results, 'verdict': verdict}, indent=2) + '\n')
    print(json.dumps(verdict, indent=2))


if __name__ == '__main__':
    main()
