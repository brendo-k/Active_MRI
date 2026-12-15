"""E1 readouts, the four frozen criteria and the implementation checks, from `score_geometry.py`'s outputs.

A readout is one score file `<scores>/<run>__<map>.npz`: per slice, the mean over its draw seeds (white: 1-4, blue: the
fixed mask, seed 0). Contrasts are paired per slice on the same draw seeds. Every mean is slice-weighted with a 95%
volume bootstrap CI (10,000 resamples). The side share of a final mask is right / (right + left) of its samples outside
the 10 x 10 centre and inside the acquired region, right = column > 160; per slice averaged over draws.

    python reports/multistep_adaptivity__phase_fov_geometry/analysis/analyze_geometry.py \
        --scores reports/multistep_adaptivity__phase_fov_geometry/scores \
        --geometry reports/multistep_adaptivity__phase_fov_geometry/analysis/geometry.csv \
        --stage1 <spaced_deterministic_draw report>/stage1/scores --out reports/multistep_adaptivity__phase_fov_geometry/results
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from activemri.utils.multistep import cluster_bootstrap  # noqa: E402

BOOTSTRAP_DRAWS = 10_000
METRICS = ('psnr', 'ssim', 'nmse')
L_RUNS = ('L_white_s42', 'L_blue_s42')
F_RUNS = ('F_white_s42', 'F_blue_s42')
WARPS = ('phys', 'extent', 'mirror')
STRATA = ('reduced_fov', 'reduced_fov_4ch', 'mid_fov', 'standard_fov')
STAGE1_REFERENCE = {'L_white_s42': ('L_white_s42__draws', [1, 2, 3, 4]), 'L_blue_s42': ('L_blue_s42', [0]),
                    'F_white_s42': ('F_white_s42__draws', [1, 2, 3, 4]), 'F_blue_s42': ('F_blue_s42', [0])}
FRACTION_TARGET, FRACTION_TOLERANCE = 0.125, 0.002
PLATFORM_TOLERANCE_DB = 0.02
IDENTITY_TOLERANCE_DB = 1e-6
SSIM_FLOOR = 0.80
CRITERION_1 = {'pass_db': 0.30, 'fail_db': 0.10, 'volumes_positive': 3}
CRITERION_2 = {'share': 0.35, 'above_standard': 0.15}
CRITERION_34 = {'pass_db': 0.20, 'fail_db': 0.05}


def load_arm(scores, name):
    z = np.load(scores / f'{name}.npz', allow_pickle=True)
    side = np.load(scores / f'{name}__side.npz', allow_pickle=True)
    hooks = json.loads((scores / f'{name}__hooks.json').read_text())
    key = [(v, int(s)) for v, s in zip(z['volume'], z['slice_id'])]
    order = np.lexsort((z['slice_id'], z['volume']))
    shares = {}
    for v, s, right, left in zip(side['volume'], side['slice_id'], side['right'], side['left']):
        shares.setdefault((v, int(s)), []).append(right / max(right + left, 1))
    return {'key': [key[i] for i in order], 'volume': z['volume'][order], 'condition': z['condition'][order],
            'draw_seeds': z['draw_seeds'].tolist(), **{m: z[m][order] for m in (*METRICS, 'realised_fraction')},
            'side_share': np.array([np.mean(shares[key[i]]) for i in order]), 'hooks': hooks}


def boot(values, data, select):
    s = cluster_bootstrap(values[select], data['volume'][select], data['condition'][select], draws=BOOTSTRAP_DRAWS)
    return {'mean': s['mean'], 'ci95': s['ci95'], 'n_volumes': s['n_volumes'], 'n_slices': s['n_slices']}


def per_volume(values, data, select):
    return {v: float(values[select & (data['volume'] == v)].mean()) for v in np.unique(data['volume'][select])}


def verdict_1(entry):
    positive = sum(d > 0 for d in entry['per_volume'].values())
    if entry['mean'] >= CRITERION_1['pass_db'] and positive >= CRITERION_1['volumes_positive']:
        return 'PASS'
    return 'FAIL' if entry['mean'] < CRITERION_1['fail_db'] else 'INCONCLUSIVE'


def verdict_34(entries):
    means = [e['mean'] for e in entries]
    if all(e['mean'] >= CRITERION_34['pass_db'] and e['ci95'][0] > 0 for e in entries):
        return 'PASS'
    if all(m < CRITERION_34['fail_db'] for m in means):
        return 'FAIL (lower bound)'
    return 'INCONCLUSIVE'


def platform_check(arm, data, stage1):
    reference_name, seeds = STAGE1_REFERENCE[arm]
    ref = np.load(stage1 / f'{reference_name}.npz', allow_pickle=True)
    rows = {k: i for i, k in enumerate(data['key'])}
    picked = np.array([rows[(v, int(s))] for v, s in zip(ref['volume'], ref['slice_id'])])
    mine = data['psnr'][picked][:, [data['draw_seeds'].index(s) for s in seeds]].mean()
    theirs = ref['psnr'][:, [ref['draw_seeds'].tolist().index(s) for s in seeds]].mean()
    return {'local_db': float(mine), 'corehpc_db': float(theirs), 'diff_db': float(mine - theirs),
            'ok': bool(abs(mine - theirs) < PLATFORM_TOLERANCE_DB)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--stage1', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    geometry = {r['file']: r for r in csv.DictReader(open(args.geometry))}
    names = [f'{run}__none' for run in (*L_RUNS, *F_RUNS)] + [f'{run}__{w}' for run in L_RUNS for w in WARPS]
    arms = {name: load_arm(args.scores, name) for name in names}
    base = arms['L_white_s42__none']
    for name, data in arms.items():
        if data['key'] != base['key']:
            raise SystemExit(f'{name} was scored on different slices')
    stratum = np.array([geometry[v]['stratum'] for v in base['volume']])
    half = np.array([geometry[v]['val_half'] for v in base['volume']])
    everywhere = np.ones(len(stratum), bool)
    selections = {'all': everywhere, **{s: stratum == s for s in STRATA},
                  **{f'{s}, {h}': (stratum == s) & (half == h) for s in STRATA for h in ('dev', 'holdout')}}

    checks = {'realised_fraction': {}, 'ssim_pooled': {}, 'extent_mismatches': {}, 'identity_warp_max_abs_db': {},
              'platform': {}}
    for name, data in arms.items():
        checks['realised_fraction'][name] = float(data['realised_fraction'].mean())
        checks['ssim_pooled'][name] = float(data['ssim'].mean())
        checks['extent_mismatches'][name] = data['hooks']['extent_mismatches']
    for run in L_RUNS:
        for warp, key in (('phys', 'phys'), ('extent', 'extent')):
            identity = np.array([float(geometry[v][f'{key}_scale_pe']) == 1 and float(geometry[v][f'{key}_scale_ro']) == 1
                                 for v in base['volume']])
            diff = arms[f'{run}__{warp}']['psnr'] - arms[f'{run}__none']['psnr']
            checks['identity_warp_max_abs_db'][f'{run}__{warp}'] = (float(np.abs(diff[identity]).max())
                                                                     if identity.any() else None)
    dev = half == 'dev'
    for run in (*L_RUNS, *F_RUNS):
        data = arms[f'{run}__none']
        dev_data = {**data, 'key': [k for k, d in zip(data['key'], dev) if d], 'psnr': data['psnr'][dev]}
        checks['platform'][run] = platform_check(run, dev_data, args.stage1)
    checks['all_ok'] = bool(
        all(abs(f - FRACTION_TARGET) <= FRACTION_TOLERANCE for f in checks['realised_fraction'].values())
        and all(s >= SSIM_FLOOR for s in checks['ssim_pooled'].values())
        and not any(checks['extent_mismatches'].values())
        and all(d is None or d < IDENTITY_TOLERANCE_DB for d in checks['identity_warp_max_abs_db'].values())
        and all(p['ok'] for p in checks['platform'].values()))

    readouts = {name: {sel: {m: boot(data[m].mean(1), data, mask) for m in METRICS}
                       | {'side_share': boot(data['side_share'], data, mask)}
                       for sel, mask in selections.items() if mask.any()}
                for name, data in arms.items()}

    def diff_of(a, b):
        return arms[a]['psnr'].mean(1) - arms[b]['psnr'].mean(1)

    contrasts = {}
    pairs = [('F_white_s42__none', 'L_white_s42__none'), ('F_blue_s42__none', 'L_blue_s42__none'),
             ('L_blue_s42__none', 'L_white_s42__none'), ('F_blue_s42__none', 'F_white_s42__none')]
    pairs += [(f'{run}__{w}', f'{run}__none') for run in L_RUNS for w in WARPS]
    for a, b in pairs:
        diff = diff_of(a, b)
        contrasts[f'{a} - {b}'] = {sel: boot(diff, base, mask) | {'per_volume': per_volume(diff, base, mask)}
                                   for sel, mask in selections.items() if mask.any()}

    c1 = contrasts['F_white_s42__none - L_white_s42__none']['reduced_fov, holdout']
    standard_share = readouts['F_white_s42__none']['standard_fov']['side_share']['mean']
    reduced_share = readouts['F_white_s42__none']['reduced_fov']['side_share']['mean']
    criteria = {
        '1': {'readout': c1, 'volumes_positive': sum(d > 0 for d in c1['per_volume'].values()), 'verdict': verdict_1(c1)},
        '2': {'reduced_fov_share': reduced_share, 'standard_fov_share': standard_share,
              'verdict': 'PASS' if (reduced_share >= CRITERION_2['share']
                                    and reduced_share - standard_share >= CRITERION_2['above_standard']) else 'FAIL'},
        **{f'3 {w}': {'verdict': verdict_34([contrasts[f'{run}__{w} - {run}__none']['reduced_fov'] for run in L_RUNS])}
           for w in ('phys', 'extent')},
        '4': {'verdict': verdict_34([contrasts[f'{run}__mirror - {run}__none']['reduced_fov'] for run in L_RUNS])},
    }
    (args.out / 'geometry_results.json').write_text(json.dumps(
        {'checks': checks, 'criteria': criteria, 'contrasts': contrasts, 'readouts': readouts}, indent=2,
        default=float) + '\n')

    def cell(e, digits=3):
        return f"{e['mean']:+.{digits}f} [{e['ci95'][0]:+.{digits}f}, {e['ci95'][1]:+.{digits}f}] ({e['n_volumes']})"

    lines = ['# E1 results (generated by analyze_geometry.py)', '',
             'PSNR in dB; contrasts are paired per-slice differences, slice-weighted mean [95% volume bootstrap CI] '
             '(volumes). Side share: fraction of a final mask\'s samples outside the 10 x 10 centre and inside the '
             'acquired region that lie right of the centre phase-encode column.', '',
             f"Implementation checks all pass: **{checks['all_ok']}**", '',
             '## Criteria', '', '| # | Readout | Value | Verdict |', '|---|---|---|---|',
             f"| 1 | F_white − L_white, holdout reduced_fov | {cell(c1)}; > 0 in {criteria['1']['volumes_positive']} of "
             f"{len(c1['per_volume'])} volumes | {criteria['1']['verdict']} |",
             f"| 2 | F_white side share, reduced_fov vs standard_fov | {reduced_share:.3f} vs {standard_share:.3f} | "
             f"{criteria['2']['verdict']} |"]
    for w in ('phys', 'extent'):
        values = '; '.join(f"{run}: {cell(contrasts[f'{run}__{w} - {run}__none']['reduced_fov'])}" for run in L_RUNS)
        lines.append(f"| 3 | {w} − none, reduced_fov | {values} | {criteria[f'3 {w}']['verdict']} |")
    values = '; '.join(f"{run}: {cell(contrasts[f'{run}__mirror - {run}__none']['reduced_fov'])}" for run in L_RUNS)
    lines += [f"| 4 | mirror − none, reduced_fov | {values} | {criteria['4']['verdict']} |", '']

    columns = ['all', *STRATA, 'reduced_fov, dev', 'reduced_fov, holdout', 'standard_fov, holdout']
    lines += ['## Contrasts by stratum', '', '| Contrast | ' + ' | '.join(columns) + ' |', '|---|' + '---|' * len(columns)]
    for name, entry in contrasts.items():
        lines.append(f'| {name} | ' + ' | '.join(cell(entry[c]) if c in entry else '–' for c in columns) + ' |')
    lines += ['', '## Readouts by stratum (PSNR dB / SSIM / side share)', '',
              '| Arm | ' + ' | '.join(['all', *STRATA]) + ' |', '|---|' + '---|' * (len(STRATA) + 1)]
    for name, entry in readouts.items():
        lines.append(f'| {name} | ' + ' | '.join(
            f"{entry[c]['psnr']['mean']:.3f} / {entry[c]['ssim']['mean']:.4f} / {entry[c]['side_share']['mean']:.3f}"
            if c in entry else '–' for c in ['all', *STRATA]) + ' |')
    special = sorted(v for v in np.unique(base['volume']) if geometry[v]['stratum'] != 'standard_fov')
    lines += ['', '## Non-standard phase-FOV volumes, one by one (dB)', '',
              '| Contrast | ' + ' | '.join(f"{v.removeprefix('file_brain_AXFLAIR_').removesuffix('.h5')} "
                                         f"({geometry[v]['model']}, {float(geometry[v]['enc_fov_y_mm']):.0f} mm, "
                                         f"{geometry[v]['val_half']})" for v in special) + ' |',
              '|---|' + '---|' * len(special)]
    for name, entry in contrasts.items():
        lines.append(f'| {name} | ' + ' | '.join(f"{entry['all']['per_volume'][v]:+.2f}" for v in special) + ' |')
    lines += ['', '## Implementation checks', '', '```', json.dumps(checks, indent=2), '```']
    (args.out / 'geometry_results.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:20]))


if __name__ == '__main__':
    main()
