"""C3 and the region / strata tables: what do the support-trained maps cost, and where?

Reads results/<arm>_slices.json (score.py). For each protocol (brain = FLAIR, knee-PD, knee-PDFS) and seed, the mean over
slices of the per-slice PSNR in a region (dB, peak = the slice's target max, as the trainer does), then the paired
pre_s - null_s difference.
  trainer   the apodized metric mask (C3's metric)
  kept      trainer mask inside the pre_network support
  cut       trainer mask outside it: tissue pre zeroes. Few slices have much of it, so it is reported as a pooled
            NMSE (sum of squared error over sum of target energy, dB) over all slices of the protocol
C3 (frozen), per protocol: worse if mean <= -0.10 dB and all 3 seeds < 0; tie if |mean| < 0.05 dB; else inconclusive.

Strata (descriptive): field, scanner model, coils and acquired phase lines from configs/datasets/fastmri_local_v1/
manifest.csv; support-size tertiles (pre_support_area, share of the 320 x 320 grid) within each protocol.

    python reports/sense_mask__support_maps_loupe_r8/analysis/compare.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
RESULTS = Path(__file__).resolve().parent.parent / 'results'
MANIFEST = REPO / 'configs/datasets/fastmri_local_v1/manifest.csv'
SEEDS = (42, 43, 44)
PROTOCOLS = ('brain', 'knee-PD', 'knee-PDFS')
WORSE_DB, TIE_DB = -0.10, 0.05


def slices(arm):
    frame = pd.DataFrame(json.loads((RESULTS / f'{arm}_slices.json').read_text()))
    frame['key'] = frame.fname + ':' + frame.slice_id.astype(str)
    return frame.set_index('key')


def nmse_db(frame, region):
    return float(10 * np.log10(frame[f'{region}_sse'].sum() / frame[f'{region}_energy'].sum()))


def readouts(frame):
    return {'psnr_trainer': float(frame.trainer_psnr.mean()), 'ssim_trainer': float(frame.trainer_ssim.mean()),
            'psnr_kept': float(frame.kept_psnr.mean()), 'nmse_db_trainer': nmse_db(frame, 'trainer'),
            'nmse_db_kept': nmse_db(frame, 'kept'), 'nmse_db_cut': nmse_db(frame, 'cut'),
            'cut_share_of_trainer': float(frame.cut_count.sum() / frame.trainer_count.sum()), 'slices': len(frame)}


def verdict(diffs):
    mean = float(np.mean(diffs))
    if mean <= WORSE_DB and all(d < 0 for d in diffs):
        return 'worse'
    if abs(mean) < TIE_DB:
        return 'tie'
    return 'inconclusive'


def paired(table, group_columns):
    """table rows: one per (seed, arm, group); returns the per-group pre - null differences per seed."""
    wide = table.pivot_table(index=group_columns + ['seed'], columns='method', values='psnr_trainer')
    wide['diff'] = wide['pre'] - wide['null']
    out = wide.groupby(level=group_columns)['diff'].agg(['mean', 'min', 'max', 'count'])
    out['seeds_negative'] = wide['diff'].lt(0).groupby(level=group_columns).sum()
    return out


def main():
    manifest = pd.read_csv(MANIFEST).set_index('file')
    frames = {(method, seed): slices(f'{method}_s{seed}') for seed in SEEDS for method in ('null', 'pre')}
    reference = frames[('null', 42)]
    for frame in frames.values():
        assert frame.index.equals(reference.index)
        frame['field'] = manifest.loc[frame.fname, 'field'].values
        frame['model'] = manifest.loc[frame.fname, 'model'].values
        frame['coils'] = manifest.loc[frame.fname, 'coils'].values
        frame['acq_lines'] = manifest.loc[frame.fname, 'acq_lines'].values
        frame['support_tertile'] = reference.groupby('condition').pre_support_area.transform(
            lambda area: pd.qcut(area, 3, labels=('small', 'middle', 'large'))).astype(str)

    rows = []
    for (method, seed), frame in frames.items():
        for protocol in PROTOCOLS:
            rows.append({'method': method, 'seed': seed, 'condition': protocol,
                         **readouts(frame[frame.condition == protocol])})
        rows.append({'method': method, 'seed': seed, 'condition': 'all', **readouts(frame)})
    protocol_table = pd.DataFrame(rows)

    c3 = {}
    for protocol in PROTOCOLS + ('all',):
        chosen = protocol_table[protocol_table.condition == protocol].set_index(['seed', 'method'])
        diff = {name: [float(chosen.loc[(seed, 'pre'), name] - chosen.loc[(seed, 'null'), name]) for seed in SEEDS]
                for name in ('psnr_trainer', 'ssim_trainer', 'psnr_kept', 'nmse_db_trainer', 'nmse_db_kept',
                             'nmse_db_cut')}
        null_mean = {name: float(chosen.xs('null', level='method')[name].mean())
                     for name in ('psnr_trainer', 'ssim_trainer', 'psnr_kept', 'nmse_db_cut', 'cut_share_of_trainer')}
        c3[protocol] = {'pre_minus_null_per_seed': diff,
                        'pre_minus_null_mean': {name: float(np.mean(values)) for name, values in diff.items()},
                        'null_mean': null_mean, 'verdict': verdict(diff['psnr_trainer'])}

    strata_rows = []
    for (method, seed), frame in frames.items():
        for columns in (['condition', 'field', 'model'], ['condition', 'coils'], ['condition', 'acq_lines'],
                        ['condition', 'support_tertile']):
            for values, group in frame.groupby(columns):
                strata_rows.append({'method': method, 'seed': seed, 'by': '+'.join(columns[1:]),
                                    'condition': values[0], 'stratum': '/'.join(map(str, values[1:])),
                                    'volumes': group.fname.nunique(), **readouts(group)})
    strata = pd.DataFrame(strata_rows)
    strata_diff = paired(strata, ['by', 'condition', 'stratum'])
    strata_info = strata[(strata.method == 'null') & (strata.seed == 42)].set_index(['by', 'condition', 'stratum'])
    strata_diff = strata_diff.join(strata_info[['volumes', 'slices', 'cut_share_of_trainer']])
    null_psnr = strata[strata.method == 'null'].groupby(['by', 'condition', 'stratum']).psnr_trainer.mean()
    strata_diff = strata_diff.join(null_psnr.rename('null_psnr_trainer'))

    protocol_table.to_csv(RESULTS / 'protocol_table.csv', index=False)
    strata_diff.reset_index().to_csv(RESULTS / 'strata_pre_minus_null.csv', index=False)
    (RESULTS / 'c3.json').write_text(json.dumps(c3, indent=1) + '\n')

    for protocol, entry in c3.items():
        print(f'{protocol:10s} verdict={entry["verdict"]:12s} pre-null trainer PSNR per seed (dB) '
              f'{np.round(entry["pre_minus_null_per_seed"]["psnr_trainer"], 3)} mean '
              f'{entry["pre_minus_null_mean"]["psnr_trainer"]:+.3f}; kept {entry["pre_minus_null_mean"]["psnr_kept"]:+.3f}; '
              f'cut NMSE {entry["pre_minus_null_mean"]["nmse_db_cut"]:+.2f} dB; '
              f'SSIM {entry["pre_minus_null_mean"]["ssim_trainer"]:+.4f}; null PSNR {entry["null_mean"]["psnr_trainer"]:.2f}')
    with pd.option_context('display.width', 200, 'display.max_rows', 200):
        print(strata_diff.round(3))


if __name__ == '__main__':
    main()
