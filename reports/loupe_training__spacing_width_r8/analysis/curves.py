"""Training curves and run checks of the six new runs from wandb (project SeqMRI), read as the earlier reports read theirs; the
reused arms' rows are copied from reports/sense_mask__greedy_blue_noise_joint_r8/results.

    python reports/loupe_training__spacing_width_r8/analysis/curves.py   # delete results/curves.csv to fetch again
"""
import json

import pandas as pd

from common import EXP_DIR, GREEDY, RESULTS, SEEDS, SPACING, WIDTHS, load_script


def offline_wandb_id(name):
    folder, = (EXP_DIR / 'runs' / name / 'wandb').glob('offline-run-*')
    return folder.name.rsplit('-', 1)[1]


def main():
    cache = RESULTS / 'curves.csv'
    if cache.exists():
        print(f'{cache} exists; delete it to fetch again')
        return
    import wandb
    api = wandb.Api(timeout=60)
    reader = load_script(SPACING / 'analysis' / 'curves.py')
    reader.wandb_id = offline_wandb_id
    frames = [pd.read_csv(GREEDY / 'results' / 'curves.csv', keep_default_na=False, na_values=[''])]
    checks = json.loads((GREEDY / 'results' / 'run_checks.json').read_text())
    for name in (f'width_{width}_s{seed}' for width in WIDTHS for seed in SEEDS):
        curve, checks[name] = reader.fetch(api, name)
        frames.append(curve)
        print(name, checks[name], flush=True)
    pd.concat(frames).to_csv(cache, index=False)
    (RESULTS / 'run_checks.json').write_text(json.dumps(checks, indent=1) + '\n')


if __name__ == '__main__':
    main()
