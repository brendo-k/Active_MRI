"""Cross-decode readout of echo_train_sim__loupe_echo_aware_r8 (proposal secondary 4): how much of E - U is the
mask and how much the VarNet.

Reads `scripts/launch/local/echo_train_sim__loupe_echo_aware_r8.sh cross` (every pair decoded in E_s<seed>'s echo
world, same draws as the scores). PSNR[m, d] = mask of run m decoded by run d's sensitivity net + VarNet, mean over
slices and draws, dB. Per seed:
  total      = PSNR[E, E] - PSNR[U, U]                    (the frozen Delta, reproduced)
  VarNet     = PSNR[m, E] - PSNR[m, U], on either mask m  (swap the decoder, keep the mask)
  mask       = PSNR[E, d] - PSNR[U, d], with either decoder d (swap the mask, keep the decoder)
  interaction = PSNR[E, E] - PSNR[E, U] - PSNR[U, E] + PSNR[U, U]  (co-adaptation: each decoder suits its own mask)
total = VarNet on U's mask + mask with E's VarNet = mask with U's VarNet + VarNet on E's mask.

    python scripts/eval/echo_train_sim__loupe_echo_aware_r8_cross_summary.py \
        --cross reports/echo_train_sim__loupe_echo_aware_r8/cross --report reports/echo_train_sim__loupe_echo_aware_r8
"""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS = (42, 43, 44)
ARMS = ('E', 'U')


def run_name(arm, seed):
    return f'E_s{seed}' if arm == 'E' else f'U_s{seed}_echo'


def psnr(cross, mask, decoder):
    arrays = np.load(cross / f'{mask}__via__{decoder}.npz')
    return arrays['psnr'].mean(axis=1), arrays['dataset_index']


def mean_sd(values):
    values = np.asarray(values, dtype=float)
    return {'mean': float(values.mean()), 'sd': float(values.std(ddof=1)), 'values': [float(v) for v in values]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cross', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()

    per_seed, diagonals = {}, {}
    for seed in SEEDS:
        table, slices = {}, None
        for mask in ARMS:
            for decoder in ARMS:
                values, indices = psnr(args.cross, run_name(mask, seed), run_name(decoder, seed))
                if slices is not None and not np.array_equal(indices, slices):
                    raise SystemExit(f'seed {seed}: the pairs cover different slices')
                slices = indices
                table[mask, decoder] = values
        mean = {pair: float(values.mean()) for pair, values in table.items()}
        per_seed[seed] = {
            'psnr_db': {f'mask {m} / VarNet {d}': mean[m, d] for m in ARMS for d in ARMS},
            'total_db': mean['E', 'E'] - mean['U', 'U'],
            'varnet_on_U_mask_db': mean['U', 'E'] - mean['U', 'U'],
            'varnet_on_E_mask_db': mean['E', 'E'] - mean['E', 'U'],
            'mask_with_E_varnet_db': mean['E', 'E'] - mean['U', 'E'],
            'mask_with_U_varnet_db': mean['E', 'U'] - mean['U', 'U'],
            'interaction_db': mean['E', 'E'] - mean['E', 'U'] - mean['U', 'E'] + mean['U', 'U'],
            'slices_varnet_on_U_mask_positive': float((table['U', 'E'] > table['U', 'U']).mean()),
            'slices': int(len(slices)),
        }
        summary = json.loads((args.cross / f'etla_cross_s{seed}_summary.json').read_text())
        diagonals[seed] = summary['diagonal']
    keys = [k for k in per_seed[SEEDS[0]] if k.endswith('_db') and k != 'psnr_db']
    result = {
        'readout': __doc__.split('\n\n')[1],
        'per_seed': per_seed,
        'across_seeds': {key: mean_sd([per_seed[s][key] for s in SEEDS]) for key in keys},
        'psnr_db_across_seeds': {pair: mean_sd([per_seed[s]['psnr_db'][pair] for s in SEEDS])
                                 for pair in per_seed[SEEDS[0]]['psnr_db']},
        'diagonal_checks': diagonals,
    }
    (args.report / 'cross.json').write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps({'across_seeds': result['across_seeds'], 'psnr_db_across_seeds': result['psnr_db_across_seeds'],
                      'diagonal_checks': diagonals}, indent=1))


if __name__ == '__main__':
    main()
