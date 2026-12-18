"""Readout 4b: the learned data-consistency weight of every VarNet cascade (the scalar lambda of k - lambda M (k - y)),
null_region vs pre_region, seeds 42-44, read from last_model.pt.

    python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/dc_weights.py
"""
import json
import sys

import torch

from common import REPO, RESULTS, SEEDS, run_dir

sys.path.insert(0, str(REPO))  # checkpoints pickle activemri's TrainConfig


def main():
    rows = []
    for seed in SEEDS:
        for method in ('null', 'pre'):
            state = torch.load(run_dir(method, seed) / 'last_model.pt', map_location='cpu', weights_only=False)['model']
            weights = [float(state[key].reshape(-1)[0]) for key in sorted(
                (k for k in state if k.startswith('reconstructor.cascades.') and k.endswith('.dc_weight')),
                key=lambda k: int(k.split('.')[2]))]
            rows.append({'seed': seed, 'method': method, 'dc_weights': weights})
            print(seed, method, ' '.join(f'{w:.3f}' for w in weights))
    (RESULTS / 'dc_weights.json').write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
