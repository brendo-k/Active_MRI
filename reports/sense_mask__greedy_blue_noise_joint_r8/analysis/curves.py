"""Training curves and run checks: greedy_blue from wandb (project SeqMRI), read as the parent read its runs; the other two
arms' rows are copied from the parent's results/curves.csv and run_checks.json.

    python reports/sense_mask__greedy_blue_noise_joint_r8/analysis/curves.py   # delete results/curves.csv to fetch again
"""
import json

import pandas as pd

from common import EXP_DIR, PARENT, RESULTS, SEEDS, load_parent


def main():
    cache = RESULTS / 'curves.csv'
    if cache.exists():
        print(f'{cache} exists; delete it to fetch again')
        return
    import wandb
    api = wandb.Api(timeout=60)
    reader = load_parent('curves')
    reader.RUNS = EXP_DIR / 'runs'
    reused = [f'{arm}_s{seed}' for arm in ('null_region', 'average') for seed in SEEDS]
    old = pd.read_csv(PARENT / 'results' / 'curves.csv', keep_default_na=False, na_values=[''])
    frames = [old[old.arm.isin(reused)]]
    assert set(frames[0].arm) == set(reused)
    old_checks = json.loads((PARENT / 'results' / 'run_checks.json').read_text())
    checks = {name: old_checks[name] for name in reused}
    for seed in SEEDS:
        name = f'greedy_blue_s{seed}'
        curve, checks[name] = reader.fetch(api, name)
        frames.append(curve)
        print(name, checks[name], flush=True)
    pd.concat(frames).to_csv(cache, index=False)
    (RESULTS / 'run_checks.json').write_text(json.dumps(checks, indent=1) + '\n')


if __name__ == '__main__':
    main()
