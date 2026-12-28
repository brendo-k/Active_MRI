"""The gain of each draw when it is used only at inference and when it is also used in training (added after the frozen comparison).

  results/inference_only.csv  PSNR (dB) minus the same-seed null_region with its own draw, per kernel, use, protocol and seed:
                                inference   the draw on the finished null_region networks
                                training    networks trained and scored with the draw
                                undone      networks trained with the draw, scored with the blue-noise threshold map
  results/swapped_masks.csv   mask readouts of score.py for each draw on the maps of the null_region networks
A network scored again with its own draw (score_draws.py) has to repeat its stored score on every slice.

    python reports/loupe_training__spacing_width_r8/analysis/inference_only.py
"""
import pandas as pd

from common import RESULTS, SEEDS, SPACING, THRESHOLD_MAP, WIDTHS, read_sharp

VAL_SLICES = 1938
SAME_SCORE_DB = 0.001


def psnr(frame, column, draw):
    scores = frame[frame[column] == draw].set_index('key').psnr
    if len(scores) != VAL_SLICES or not scores.index.is_unique:
        raise SystemExit(f'{draw}: {len(scores)} slices')
    return scores


def swapped(arm, seed):
    return pd.read_csv(RESULTS / f'swapped_{arm}_s{seed}.csv.gz')


def scores_of(seed):
    """{(kernel, use): PSNR by slice} of one seed, the stored baseline under (None, 'baseline')."""
    stored = {arm: pd.read_csv(SPACING / 'results' / f'{arm}_s{seed}_scores.csv.gz') for arm in ('null_region', 'average')}
    stored_sharp = psnr(read_sharp(f'greedy_sharp_s{seed}_scores.csv.gz'), 'spacing', 'trained')
    baseline, sharp = swapped('null_region', seed), swapped('greedy_sharp', seed)
    scores = {(None, 'baseline'): psnr(stored['null_region'], 'spacing', 'trained'),
              ('0.87 px', 'inference'): psnr(baseline, 'draw', '0.87px'), ('0.87 px', 'training'): stored_sharp,
              ('0.87 px', 'undone'): psnr(sharp, 'draw', THRESHOLD_MAP), ('1.0 px', 'inference'): psnr(baseline, 'draw', '1.0px'),
              ('1.5 px', 'inference'): psnr(stored['null_region'], 'spacing', 'blue'),
              ('coil-and-outline', 'inference'): psnr(stored['null_region'], 'spacing', 'average'),
              ('coil-and-outline', 'training'): psnr(stored['average'], 'spacing', 'trained')}
    for width in WIDTHS:
        trained = pd.read_csv(RESULTS / f'width_{width}_s{seed}_scores.csv.gz')
        scores[width.replace('px', ' px'), 'training'] = psnr(trained, 'width', width)
    for again, before in ((psnr(baseline, 'draw', THRESHOLD_MAP), scores[None, 'baseline']), (psnr(sharp, 'draw', '0.87px'), stored_sharp)):
        largest = (again - before).abs().max()
        print(f's{seed}: a network with its own draw repeats its stored score within {largest:.6f} dB on every slice')
        if largest > SAME_SCORE_DB:
            raise SystemExit('the networks scored here are not the stored ones')
    return scores


def main():
    protocols = swapped('null_region', SEEDS[0]).drop_duplicates('key').set_index('key').protocol
    gains = []
    for seed in SEEDS:
        scores = scores_of(seed)
        baseline = scores.pop((None, 'baseline'))
        for (kernel, use), values in scores.items():
            gain = values - baseline
            by_protocol = gain.groupby(protocols).mean()
            gains += [{'kernel': kernel, 'use': use, 'slices': name, 'seed': f's{seed}', 'gain': value}
                      for name, value in (('all', gain.mean()), *by_protocol.items())]
    table = pd.DataFrame(gains).pivot(index=['kernel', 'use', 'slices'], columns='seed', values='gain')
    table['mean'] = table.mean(axis=1)
    table.to_csv(RESULTS / 'inference_only.csv', float_format='%.6f')
    print(table.round(3).to_string())
    masks = pd.concat([swapped('null_region', seed) for seed in SEEDS]).groupby('draw')[['touching', 'low_density', 'follow']].mean()
    masks.to_csv(RESULTS / 'swapped_masks.csv', float_format='%.4f')
    print(masks.round(3).to_string())


if __name__ == '__main__':
    main()
