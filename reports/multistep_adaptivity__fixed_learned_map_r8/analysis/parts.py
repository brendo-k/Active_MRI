"""Where a version's gain comes from, and the free alternative (dev half, PSNR in dB, averaged over the repeats, with a 95%
interval from resampling volumes).

Per version, from the cross-decoded scores (`eval_multistep_adaptivity.py cross`):
  masks      its masks minus the control's, both decoded by the control's VarNet
  VarNet     its VarNet minus the control's, both decoding the control's masks
Better draw: the control network with the pilot's best test-time draw (better_draw.py) minus the control as it is, and minus
the trained learned map.
Repeat noise: the SD of one SeqMRI fine-tuning run's mean PSNR, pooled over the two repeats of each version, and the paired
repeats it takes to see BAR_DB with 80% power at the two-sided 5% level.

    .venv/bin/python reports/multistep_adaptivity__fixed_learned_map_r8/analysis/parts.py \
        --scores /export/scratch/bkadota/multistep_adaptivity__fixed_learned_map_r8/scores \
        --out reports/multistep_adaptivity__fixed_learned_map_r8/parts
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from activemri.utils.multistep import cluster_bootstrap  # noqa: E402

REPEATS = {'LOUPE': [f'L_{{}}_{seed}' for seed in ('s42', 's43', 's44')], 'SeqMRI': [f'F_{{}}_{repeat}' for repeat in ('r1', 'r2')]}
BOOTSTRAP_DRAWS = 10_000
BAR_DB = 0.05
NORMAL_80_POWER = 1.960 + 0.842


def psnr(path):
    """Per-slice PSNR and the slices it was scored on, or None if the file is not there yet."""
    if not path.exists():
        return None
    data = np.load(path)
    return data['psnr'].reshape(len(data['volume']), -1)[:, 0], list(zip(data['volume'].tolist(), data['slice_id'].tolist()))


def contrast(pairs, condition):
    """Mean over the repeats of first minus second, for the repeats that have both."""
    present = [(first, second) for first, second in pairs if first is not None and second is not None]
    if not present:
        return None
    slices = present[0][0][1]
    if any(scores[1] != slices for pair in present for scores in pair):
        raise SystemExit('the score files hold different slices')
    difference = np.mean([first[0] - second[0] for first, second in present], axis=0)
    volumes = np.array([volume for volume, _ in slices])
    stats = cluster_bootstrap(difference, volumes, condition, draws=BOOTSTRAP_DRAWS)
    return {'mean': stats['mean'], 'ci95': stats['ci95'], 'repeats': [float((first[0] - second[0]).mean()) for first, second in present],
            'volumes_above_0': int(sum(difference[volumes == v].mean() > 0 for v in np.unique(volumes)))}


def repeat_noise(scores):
    gaps = [np.subtract(*(psnr(scores / f'F_{version}_{repeat}.npz')[0].mean() for repeat in ('r1', 'r2')))
            for version in ('shifted', 'fixed', 'learned')]
    sd = float(np.sqrt(np.mean(np.square(gaps)) / 2))
    return {'gaps_db': [float(abs(gap)) for gap in gaps], 'sd_of_one_run_db': sd,
            'repeats_to_see_the_bar': int(np.ceil((NORMAL_80_POWER * np.sqrt(2) * sd / BAR_DB) ** 2))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='output stem: <out>.json and <out>.md')
    args = parser.parse_args()
    condition = np.load(args.scores / 'L_shifted_s42.npz')['condition']

    def crossed(masks, decoder):
        return psnr(args.scores / 'cross' / f'{masks}__via__{decoder}.npz')

    result = {}
    for sampler, templates in REPEATS.items():
        controls = [template.format('shifted') for template in templates]
        for version in ('fixed', 'learned'):
            runs = [template.format(version) for template in templates]
            result[f'{sampler} {version}: masks'] = contrast([(crossed(r, c), crossed(c, c)) for r, c in zip(runs, controls)], condition)
            result[f'{sampler} {version}: VarNet'] = contrast([(crossed(c, r), crossed(c, c)) for r, c in zip(runs, controls)], condition)
        drawn = [psnr(args.scores / 'better_draw' / f'{control}.npz') for control in controls]
        for name, others in (('control', controls), ('learned map', [template.format('learned') for template in templates])):
            result[f'{sampler} control with the better draw - {name}'] = contrast(
                [(better, psnr(args.scores / f'{other}.npz')) for better, other in zip(drawn, others)], condition)
    result = {name: entry for name, entry in result.items() if entry is not None}
    lines = ['| Contrast | PSNR (dB) | Each repeat (dB) | Volumes above 0 |', '|---|---|---|---|']
    lines += [f"| {name} | {e['mean']:+.3f} [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}] | {', '.join(f'{r:+.3f}' for r in e['repeats'])} | "
              f"{e['volumes_above_0']}/20 |" for name, e in result.items()]
    noise = repeat_noise(args.scores)
    lines += ['', f"SeqMRI repeat noise: the two repeats differ by {', '.join(f'{gap:.3f}' for gap in noise['gaps_db'])} dB (shifted, fixed, learned), an SD "
                  f"of {noise['sd_of_one_run_db']:.3f} dB per run; {noise['repeats_to_see_the_bar']} paired repeats would be needed to see {BAR_DB} dB."]
    args.out.with_suffix('.json').write_text(json.dumps({'contrasts': result, 'seqmri_repeat_noise': noise}, indent=2) + '\n')
    args.out.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
