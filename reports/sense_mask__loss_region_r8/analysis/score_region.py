"""Score the metric-region arms with the parked experiment's scorer and leak readouts, unchanged.

Runs score.py and leakage.py of reports/sense_mask__support_maps_loupe_r8/analysis on this experiment's runs
(EXP_DIR/runs/<arm>) and writes into this report's results/ (and images into EXP_DIR/scores). Their definitions are in
those files: per-slice PSNR and SSIM in the trainer region, kept (trainer region inside the pre_network support), cut
and background; coil-image energy beyond the acquired extent, background fill. The whole-loss arms were scored by the
same code into that report's results/ and are not rescored. score.py's val_loss is the whole-image L1 for every arm.

    python reports/sense_mask__loss_region_r8/analysis/score_region.py --device cuda:0 --arms null_region_s42
"""
import argparse
import sys

from common import EXP_DIR, PARKED, REGION_ARMS, RESULTS

sys.path.insert(0, str(PARKED / 'analysis'))
import leakage as parked_leakage  # noqa: E402
import score as parked_score  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--arms', nargs='+', default=list(REGION_ARMS), choices=REGION_ARMS)
    args = parser.parse_args()
    if parked_score.EXP_DIR != EXP_DIR:
        raise SystemExit(f'the parked scorer reads {parked_score.EXP_DIR}, not {EXP_DIR}: import common first')
    parked_score.OUT = parked_leakage.OUT = RESULTS
    RESULTS.mkdir(exist_ok=True)
    (EXP_DIR / 'scores').mkdir(parents=True, exist_ok=True)
    parked_score.torch.backends.cudnn.benchmark = False
    for arm in args.arms:
        parked_score.score(arm, args.device, args.num_workers)
        parked_leakage.leakage(arm, args.device, args.num_workers, with_perfect=False)


if __name__ == '__main__':
    main()
