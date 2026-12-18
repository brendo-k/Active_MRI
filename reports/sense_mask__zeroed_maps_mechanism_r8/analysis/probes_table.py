"""Tables from maps_probes.py and coil_state.py: map overlaps and ceilings, decode-probe changes, coil-state readouts.

Per protocol and seed, means over slices of: map overlaps (target^2-weighted in the kept region, interior and edge band),
map ceilings and own-decode PSNR (dB), each probe's PSNR change against the own decode of the network it uses (dB),
and the coil-state shares (coil_state.py). Writes results/maps_probes_summary.json and prints the tables.

    python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/probes_table.py
"""
import json

import pandas as pd

from common import PROTOCOLS, RESULTS, SEEDS

PROBES = {'null_no_extent_cut': 'null net, output without extent cut',
          'pre_no_extent_cut': 'pre net, output without extent cut',
          'pre_net_null_maps': "pre net with null run's maps (phase-aligned, zeroed)",
          'pre_net_support_0.05': 'pre net, support threshold 0.05',
          'pre_net_support_0.02': 'pre net, support threshold 0.02',
          'null_net_pre_maps': "null net with pre run's raw maps (phase-aligned)",
          'null_net_zeroed': 'null net with its maps zeroed outside the support'}
MAP_COLUMNS = ['null_ideal_overlap_kept_interior', 'pre_ideal_overlap_kept_interior', 'null_ideal_overlap_kept_edge',
               'pre_ideal_overlap_kept_edge', 'pre_null_overlap_kept_interior', 'pre_null_overlap_kept_edge',
               'null_ceiling_kept_psnr', 'pre_ceiling_kept_psnr', 'null_ceiling_trainer_psnr', 'pre_ceiling_trainer_psnr',
               'null_own_kept_psnr', 'pre_own_kept_psnr', 'null_own_trainer_psnr', 'pre_own_trainer_psnr',
               'zero_filled_outside_share', 'full_outside_share']


def load(prefix):
    frames = [pd.DataFrame(json.loads((RESULTS / f'{prefix}_s{seed}_slices.json').read_text())) for seed in SEEDS]
    return pd.concat(frames, ignore_index=True)


def probe_table():
    rows = load('maps_probes')
    out = []
    for name in PROBES:
        network = name.split('_')[0]
        for region in ('trainer', 'kept'):
            delta = rows[f'{name}_{region}_psnr'] - rows[f'{network}_own_{region}_psnr']
            means = delta.groupby([rows.condition, rows.seed]).mean()
            for protocol in PROTOCOLS:
                per_seed = means.loc[protocol]
                out.append({'probe': name, 'region': region, 'protocol': protocol, 'mean': float(per_seed.mean()),
                            'min': float(per_seed.min()), 'max': float(per_seed.max()),
                            **{f's{seed}': float(per_seed.loc[seed]) for seed in SEEDS}})
    return pd.DataFrame(out)


def map_table():
    return load('maps_probes').groupby(['condition', 'seed'])[MAP_COLUMNS].mean()


def coil_table():
    rows = load('coil_state')
    columns = [c for c in rows.columns if c not in ('key', 'condition', 'seed')]
    return rows.groupby(['condition', 'seed'])[columns].mean()


def cg_sense_table():
    """Mean kept- and trainer-region PSNR (dB) per protocol, map set, lambda and K of cg_sense.py (seed 42), and the
    support - full difference."""
    rows = pd.DataFrame(json.loads((RESULTS / 'cg_sense_s42_slices.json').read_text()))
    means = rows.drop(columns=['key', 'seed']).groupby('condition').mean()
    out = []
    for column in means.columns:
        maps, lam, k, region = column.split('_', 3)
        for protocol in PROTOCOLS:
            out.append({'protocol': protocol, 'maps': maps, 'lambda': float(lam[3:]), 'K': int(k[1:]),
                        'region': region.replace('_psnr', ''), 'psnr': float(means.loc[protocol, column])})
    frame = pd.DataFrame(out).pivot_table(index=['protocol', 'region', 'lambda', 'K'], columns='maps', values='psnr')
    frame['support_minus_full'] = frame['support'] - frame['full']
    return frame


def main():
    pd.set_option('display.width', 250)
    probes = probe_table()
    maps = map_table()
    summary = {'probes': probes.to_dict('records'), 'maps': maps.reset_index().to_dict('records')}
    print(maps.groupby('condition').mean().T.round(4).to_string())
    print(probes.pivot_table(index='probe', columns=['region', 'protocol'], values='mean').round(3).to_string())
    print(probes.pivot_table(index='probe', columns=['region', 'protocol'], values=['min', 'max']).round(2).to_string())
    try:
        coils = coil_table()
        summary['coil_state'] = coils.reset_index().to_dict('records')
        print(coils.groupby('condition').mean().T.round(4).to_string())
    except FileNotFoundError:
        print('coil_state results not found; skipped')
    cg = cg_sense_table()
    summary['cg_sense_s42'] = cg.reset_index().to_dict('records')
    print(cg.round(2).to_string())
    (RESULTS / 'maps_probes_summary.json').write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    main()
