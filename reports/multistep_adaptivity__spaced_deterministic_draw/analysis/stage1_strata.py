"""Stage 1 contrasts by acquisition stratum (the user's 2026-12-10 rule: report per scanner / field / coil / grid stratum
beside the pooled number).

Per volume, from its own ISMRMRD header and k-space: scanner model, field, coil count and encoded phase-encode FOV. The
phase-FOV class is `reduced` (< 190 mm, more than 6 coils), `reduced_4ch` (< 190 mm, 4 coils), `mid` (190-215 mm) or
`standard` (>= 215 mm); the loader zero-pads a narrow phase axis onto the 320 grid, so these scans keep their own
dk = 1 / FOV. Readouts and contrasts are `selection_contrasts.py`'s (same score files, same draws, same paired per-slice
differences); each stratum gets the slice-weighted mean, a 95% volume bootstrap CI and its volume count, and the
reduced-FOV volumes are also listed one by one.

With `--seeds 42 43 44` the LOUPE readouts are taken per seed (L_white_s<seed>__draws, L_blue_s<seed>:fixed) and the
blue - white contrast is also given as the mean over seeds of the per-slice differences.

    python reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage1_strata.py \
        --scores reports/multistep_adaptivity__spaced_deterministic_draw/stage1/scores --seeds 42 \
        --out reports/multistep_adaptivity__spaced_deterministic_draw/stage1/strata
"""
import argparse
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np

sys.dont_write_bytecode = True  # no __pycache__ in the report folder, whose files the manifest hashes
sys.path.insert(0, str(Path(__file__).resolve().parent))
from selection_contrasts import BOOTSTRAP_DRAWS, cluster_bootstrap, load  # noqa: E402

RAW = Path('/export/scratch/bkadota/fastmri_raw/brain/multicoil_val')
REDUCED_FOV_MM, STANDARD_FOV_MM = 190.0, 215.0
FACTORS = ('phase_fov', 'scanner', 'field', 'coils')


def volume_strata(volume):
    with h5py.File(RAW / volume, 'r') as h5:
        header = h5['ismrmrd_header'][()].decode()
        coils = h5['kspace'].shape[1]
    fov_y = float(re.findall(r'<fieldOfView_mm>\s*<x>[\d.]+</x>\s*<y>([\d.]+)</y>', header)[0])
    model = re.search(r'<systemModel>([^<]+)</systemModel>', header).group(1)
    field = float(re.search(r'<systemFieldStrength_T>([\d.]+)</systemFieldStrength_T>', header).group(1))
    if fov_y >= STANDARD_FOV_MM:
        phase_fov = 'standard'
    elif fov_y >= REDUCED_FOV_MM:
        phase_fov = 'mid'
    else:
        phase_fov = 'reduced' if coils > 6 else 'reduced_4ch'
    group = '4' if coils <= 6 else '12-16' if coils <= 16 else '18-20'
    return {'phase_fov': phase_fov, 'scanner': model, 'field': '3T' if field > 2.5 else '1.5T', 'coils': group,
            'fov_y_mm': round(fov_y, 1)}


def contrasts_for(seeds):
    readouts = {}
    pairs = []
    for seed in seeds:
        readouts[f'L_white_s{seed}'] = f'L_white_s{seed}__draws'
        readouts[f'L_blue_s{seed}'] = f'L_blue_s{seed}:fixed'
        pairs.append((f'L_blue_s{seed} - L_white_s{seed}', f'L_blue_s{seed}', f'L_white_s{seed}'))
    if 42 in seeds:
        readouts.update({'F_white_s42': 'F_white_s42__draws', 'F_blue_s42': 'F_blue_s42:fixed',
                         'L_capped_s42': 'L_capped_s42:fixed', 'L_capped_random_s42': 'L_capped_s42__draws',
                         'L_pair_random_s42': 'L_pair_s42__draws'})
        pairs += [('F_blue_s42 - F_white_s42', 'F_blue_s42', 'F_white_s42'),
                  ('F_white_s42 - L_white_s42', 'F_white_s42', 'L_white_s42'),
                  ('F_blue_s42 - L_blue_s42', 'F_blue_s42', 'L_blue_s42'),
                  ('L_capped_s42 (top-k) - L_white_s42', 'L_capped_s42', 'L_white_s42'),
                  ('L_capped_s42 random - L_white_s42', 'L_capped_random_s42', 'L_white_s42'),
                  ('L_pair_s42 random - L_white_s42', 'L_pair_random_s42', 'L_white_s42')]
    return readouts, pairs


def summarise(diff, volume, condition, select):
    stats = cluster_bootstrap(diff[select], volume[select], condition[select], draws=BOOTSTRAP_DRAWS)
    return {'mean': stats['mean'], 'ci95': stats['ci95'], 'n_volumes': stats['n_volumes']}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--out', type=Path, required=True, help='output stem: <out>.json and <out>.md')
    args = parser.parse_args()

    readouts, pairs = contrasts_for(args.seeds)
    data = {label: load(args.scores, spec) for label, spec in readouts.items()}
    reference = data[f'L_white_s{args.seeds[0]}']
    for label, d in data.items():
        if not np.array_equal(d['index'], reference['index']):
            raise SystemExit(f'{label} was scored on different slices')
    volume, condition = reference['volume'], reference['condition']
    strata = {v: volume_strata(v) for v in np.unique(volume)}
    diffs = {name: data[a]['psnr'].mean(1) - data[b]['psnr'].mean(1) for name, a, b in pairs}
    if len(args.seeds) > 1:
        diffs['L_blue - L_white, mean over seeds'] = np.mean(
            [diffs[f'L_blue_s{s} - L_white_s{s}'] for s in args.seeds], axis=0)

    result = {'seeds': args.seeds, 'metric': 'psnr_db', 'strata': strata, 'contrasts': {}}
    for name, diff in diffs.items():
        entry = {'pooled': summarise(diff, volume, condition, np.ones(len(diff), bool))}
        for factor in FACTORS:
            labels = np.array([strata[v][factor] for v in volume])
            entry[factor] = {level: summarise(diff, volume, condition, labels == level)
                             for level in sorted(set(labels))}
        entry['per_volume'] = {v: float(diff[volume == v].mean()) for v in np.unique(volume)
                               if strata[v]['phase_fov'] != 'standard'}
        result['contrasts'][name] = entry
    args.out.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')

    def cell(s):
        return f"{s['mean']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] ({s['n_volumes']})"

    lines = [f"PSNR differences in dB, slice-weighted mean [95% volume bootstrap CI] (volumes); seeds {args.seeds}.", '']
    for factor in FACTORS:
        levels = sorted({strata[v][factor] for v in strata})
        lines += [f'**By {factor.replace("_", " ")}**', '', '| Contrast | pooled | ' + ' | '.join(levels) + ' |',
                  '|---|---|' + '---|' * len(levels)]
        for name, entry in result['contrasts'].items():
            lines.append(f'| {name} | {cell(entry["pooled"])} | ' +
                         ' | '.join(cell(entry[factor][level]) for level in levels) + ' |')
        lines.append('')
    special = sorted(v for v in strata if strata[v]['phase_fov'] != 'standard')
    lines += ['**Non-standard phase-FOV volumes, one by one** (mean over the volume\'s slices, dB)', '',
              '| Contrast | ' + ' | '.join(f"{v.removeprefix('file_brain_AXFLAIR_').removesuffix('.h5')} "
                                         f"({strata[v]['scanner']}, {strata[v]['fov_y_mm']:.0f} mm)" for v in special) + ' |',
              '|---|' + '---|' * len(special)]
    for name, entry in result['contrasts'].items():
        lines.append(f'| {name} | ' + ' | '.join(f"{entry['per_volume'][v]:+.2f}" for v in special) + ' |')
    args.out.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
