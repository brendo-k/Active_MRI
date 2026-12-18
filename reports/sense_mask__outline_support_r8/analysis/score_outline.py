"""Score the outline arms with the parked scorer, unchanged, and check that it reproduces a reused control's scores.

Runs score() of reports/sense_mask__support_maps_loupe_r8/analysis/score.py (its definitions: per-slice PSNR and SSIM in
the trainer metric mask, kept = metric mask inside the pre_network 0.1 support, cut = metric mask outside it,
background) at this branch's code on the outline runs (OUTLINE_EXP_DIR/runs/<arm>), writing <arm>_slices.json and
<arm>_summary.json into results/ and the val images into OUTLINE_EXP_DIR/scores.

--check-control <arm> rescores a reused control instead, through a folder of links (OUTLINE_EXP_DIR/control_check), so
the control's own scores and images are not overwritten, and writes results/control_check.json: the largest per-slice
difference against the stored scores of sense_mask__loss_region_r8.

    python reports/sense_mask__outline_support_r8/analysis/score_outline.py --device cuda:0 --arms outline_region_s42
    python reports/sense_mask__outline_support_r8/analysis/score_outline.py --device cuda:0 --check-control pre_region_s42
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

from common import NEW_ARMS, OUTLINE_EXP_DIR, PARKED_ANALYSIS, REPO, RESULTS, run_dir, slices

sys.path.insert(0, str(PARKED_ANALYSIS))
import score as parked_score  # noqa: E402

CHECK_DIR = OUTLINE_EXP_DIR / 'control_check'
CHECK_COLUMNS = ('trainer_psnr', 'kept_psnr', 'cut_psnr', 'trainer_ssim', 'kept_ssim', 'trainer_sse', 'cut_count', 'peak')


def run_scorer(exp_dir, out, arm, device, num_workers):
    parked_score.EXP_DIR, parked_score.OUT = exp_dir, out
    (exp_dir / 'scores').mkdir(parents=True, exist_ok=True)
    parked_score.score(arm, device, num_workers)


def check_control(arm, device, num_workers):
    (CHECK_DIR / 'runs').mkdir(parents=True, exist_ok=True)
    link = CHECK_DIR / 'runs' / arm
    if not link.exists():
        link.symlink_to(run_dir(arm))
    run_scorer(CHECK_DIR, CHECK_DIR / 'results', arm, device, num_workers)
    stored = slices(arm)
    fresh = pd.DataFrame(json.loads((CHECK_DIR / 'results' / f'{arm}_slices.json').read_text()))
    fresh = fresh.set_index(fresh.fname + ':' + fresh.slice_id.astype(str))
    assert fresh.index.equals(stored.index), 'slice order differs'
    finite = lambda frame, column: frame[column].replace([np.inf, -np.inf], np.nan)  # noqa: E731
    differences = {column: float(np.nanmax(np.abs(finite(fresh, column) - finite(stored, column))))
                   for column in CHECK_COLUMNS}
    out = {'arm': arm, 'slices': len(fresh), 'max_abs_difference': differences,
           'mean_trainer_psnr': {'stored': float(stored.trainer_psnr.mean()), 'rescored': float(fresh.trainer_psnr.mean())}}
    (RESULTS / 'control_check.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--arms', nargs='+', default=list(NEW_ARMS), choices=NEW_ARMS)
    parser.add_argument('--check-control', metavar='ARM')
    args = parser.parse_args()
    if not str(sys.modules['activemri'].__file__).startswith(str(REPO)):
        raise SystemExit(f'activemri comes from {sys.modules["activemri"].__file__}, not this checkout {REPO}')
    parked_score.torch.backends.cudnn.benchmark = False
    RESULTS.mkdir(exist_ok=True)
    if args.check_control:
        check_control(args.check_control, args.device, args.num_workers)
        return
    for arm in args.arms:
        run_scorer(OUTLINE_EXP_DIR, RESULTS, arm, args.device, args.num_workers)


if __name__ == '__main__':
    main()
