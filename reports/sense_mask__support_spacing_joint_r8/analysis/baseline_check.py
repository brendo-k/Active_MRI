"""Does score.py reproduce the published scores of the reused null_region networks, slice by slice?

Published: reports/sense_mask__loss_region_r8/results/null_region_s*_slices.json (trainer_psnr in dB, trainer_ssim). Writes
results/baseline_check.json.

    python reports/sense_mask__support_spacing_joint_r8/analysis/baseline_check.py
"""
import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / 'results'
PUBLISHED = Path(__file__).resolve().parents[2] / 'sense_mask__loss_region_r8' / 'results'
SEEDS = (42, 43, 44)
MEAN_TOLERANCE_DB = 0.005


def compare(seed):
    ours = pd.read_csv(RESULTS / f'null_region_s{seed}_scores.csv.gz')
    ours = ours[ours.spacing == 'trained'].set_index('key')
    published = pd.DataFrame(json.loads((PUBLISHED / f'null_region_s{seed}_slices.json').read_text()))
    published.index = published.fname + ':' + published.slice_id.astype(str)
    assert set(ours.index) == set(published.index)
    published = published.loc[ours.index]
    psnr, ssim = ours.psnr - published.trainer_psnr, ours.ssim - published.trainer_ssim
    return {'slices': len(ours), 'published_mean_db': float(published.trainer_psnr.mean()), 'rescored_mean_db': float(ours.psnr.mean()),
            'mean_difference_db': float(psnr.mean()), 'largest_slice_difference_db': float(psnr.abs().max()),
            'largest_slice_difference_ssim': float(ssim.abs().max())}


def main():
    result = {f'null_region_s{seed}': compare(seed) for seed in SEEDS}
    result['reproduced'] = all(abs(entry['mean_difference_db']) < MEAN_TOLERANCE_DB for entry in result.values())
    (RESULTS / 'baseline_check.json').write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
