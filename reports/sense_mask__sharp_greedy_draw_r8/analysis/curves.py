"""Training curves and run checks: greedy_sharp from wandb (project SeqMRI), read as the earlier reports read their runs; the
reused arms' rows are copied from sense_mask__greedy_blue_noise_joint_r8/results.

    python reports/sense_mask__sharp_greedy_draw_r8/analysis/curves.py   # delete results/curves.csv to fetch again
"""
import json

import pandas as pd

from common import EXP_DIR, RESULTS, SEEDS, WIDE, load_spacing_script


def main():
    cache = RESULTS / 'curves.csv'
    if cache.exists():
        print(f'{cache} exists; delete it to fetch again')
        return
    import wandb
    api = wandb.Api(timeout=60)
    reader = load_spacing_script('curves')
    reader.RUNS = EXP_DIR / 'runs'
    frames = [pd.read_csv(WIDE / 'results' / 'curves.csv', keep_default_na=False, na_values=[''])]
    checks = json.loads((WIDE / 'results' / 'run_checks.json').read_text())
    for seed in SEEDS:
        name = f'greedy_sharp_s{seed}'
        curve, checks[name] = reader.fetch(api, name)
        frames.append(curve)
        print(name, checks[name], flush=True)
    pd.concat(frames).to_csv(cache, index=False)
    (RESULTS / 'run_checks.json').write_text(json.dumps(checks, indent=1) + '\n')


if __name__ == '__main__':
    main()
