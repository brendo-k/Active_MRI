"""Readout 3b: pre's per-slice brightness offset inside the support, against the slice's noise level and support size.

Reads the saved val images (as output.py). Per slice and arm, e = (output - target) / peak over the kept region
(metric mask inside the pre_network support):
  offset         mean of e over the kept region (> 0: too bright)
  d_offset       pre offset - null offset (same seed, same slice)
  noise floor    median of target / peak outside both the metric mask and the support: the RSS background level, a
                 per-slice noise proxy (the RSS of noise-only coils is about sqrt(C) sigma)
  outside share  target energy outside the support / all target energy
Per protocol, pooled over seeds 42-44: Spearman correlation of d_offset with the noise floor, the support area and the
outside share; d_offset by noise-floor quartile; share of slices where |pre offset| > |null offset|; and the signed error
and share of pre's extra squared error by target intensity (target / peak bins). Per scanner stratum (manifest model and
field) with >= 30 slices: the same Spearman and mean offsets, so a noise link inside one scanner is told apart from a
difference between scanners; 'within_scanner_spearman' is the slice-weighted mean of the per-stratum correlations.

    python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/offset.py
"""
import json

import numpy as np
import pandas as pd

from common import EXP_DIR, MANIFEST, PROTOCOLS, RESULTS, SEEDS, arm, source_slices

REFERENCE = '/export/scratch/bkadota/sense_mask__support_maps_loupe_r8/scores/reference_images.npz'
INTENSITY_BINS = [0, 0.05, 0.1, 0.2, 0.4, 1.01]
MIN_STRATUM_SLICES = 30


def strata(keys):
    manifest = pd.read_csv(MANIFEST, keep_default_na=False).set_index('file')
    fnames = keys.str.rsplit(':', n=1).str[0]
    return [f"{manifest.at[f, 'model']} {manifest.at[f, 'field']}" for f in fnames]


def stratum_rows(group):
    rows = []
    for stratum, members in group.groupby('stratum'):
        slices = members.key.nunique()
        if slices < MIN_STRATUM_SLICES:
            continue
        rows.append({'stratum': stratum, 'slices': int(slices),
                     'volumes': int(members.key.str.rsplit(':', n=1).str[0].nunique()),
                     'noise_floor_median': float(members.noise_floor.median()),
                     'null_offset': float(members.null_offset.mean()), 'pre_offset': float(members.pre_offset.mean()),
                     'd_offset': float(members.d_offset.mean()),
                     'mean_abs_offset_null': float(members.null_offset.abs().mean()),
                     'mean_abs_offset_pre': float(members.pre_offset.abs().mean()),
                     'spearman_d_offset_vs_noise_floor': float(members.d_offset.corr(members.noise_floor, method='spearman'))})
    return rows


def main():
    reference = np.load(REFERENCE)
    keys, targets, supports, trainers = reference['keys'], reference['target'], reference['pre_support'], reference['trainer_mask']
    conditions = source_slices('null', 42).loc[keys, 'condition'].values
    slice_rows, bin_rows = [], []
    for seed in SEEDS:
        outputs = {m: np.load(EXP_DIR / 'scores' / f'{arm(m, seed)}_images.npz')['output'] for m in ('null', 'pre')}
        for i in range(len(keys)):
            kept = trainers[i] & supports[i]
            if kept.sum() < 10:
                continue
            target = targets[i].astype(np.float32)
            peak = target.max()
            background = ~trainers[i] & ~supports[i]
            errors = {m: ((outputs[m][i].astype(np.float32) - target) / peak)[kept] for m in outputs}
            slice_rows.append({'seed': seed, 'protocol': conditions[i], 'key': keys[i],
                               'noise_floor': float(np.median(target[background]) / peak) if background.sum() > 100 else np.nan,
                               'support_area': float(supports[i].mean()),
                               'outside_share': float((target[~supports[i]] ** 2).sum() / (target ** 2).sum()),
                               'null_offset': float(errors['null'].mean()), 'pre_offset': float(errors['pre'].mean())})
            level = np.digitize(target[kept] / peak, INTENSITY_BINS) - 1
            for b in range(len(INTENSITY_BINS) - 1):
                chosen = level == b
                if chosen.any():
                    bin_rows.append({'protocol': conditions[i], 'bin': f'{INTENSITY_BINS[b]}-{INTENSITY_BINS[b + 1]}',
                                     'n': int(chosen.sum()),
                                     **{f'{m}_sum': float(errors[m][chosen].sum()) for m in errors},
                                     **{f'{m}_sq': float((errors[m][chosen] ** 2).sum()) for m in errors}})
    slices = pd.DataFrame(slice_rows)
    slices['d_offset'] = slices.pre_offset - slices.null_offset
    slices['stratum'] = strata(slices.key)
    summary = {}
    for protocol in PROTOCOLS:
        group = slices[slices.protocol == protocol]
        quartile = pd.qcut(group.noise_floor, 4, labels=['lowest', 'q2', 'q3', 'highest'])
        by_stratum = stratum_rows(group)
        weights = np.array([row['slices'] for row in by_stratum], dtype=float)
        within = np.array([row['spearman_d_offset_vs_noise_floor'] for row in by_stratum])
        summary[protocol] = {
            'slices': int(len(group)),
            'spearman_d_offset_vs_noise_floor': float(group.d_offset.corr(group.noise_floor, method='spearman')),
            'spearman_d_offset_vs_support_area': float(group.d_offset.corr(group.support_area, method='spearman')),
            'spearman_d_offset_vs_outside_share': float(group.d_offset.corr(group.outside_share, method='spearman')),
            'share_pre_offset_larger': float((group.pre_offset.abs() > group.null_offset.abs()).mean()),
            'mean_abs_offset': {'null': float(group.null_offset.abs().mean()), 'pre': float(group.pre_offset.abs().mean())},
            'within_scanner_spearman': float((weights * within).sum() / weights.sum()) if len(by_stratum) else np.nan,
            'by_scanner': by_stratum,
            'by_noise_quartile': [
                {'quartile': str(name), **{k: float(v) for k, v in row.items()}}
                for name, row in group.groupby(quartile, observed=True)[['noise_floor', 'null_offset', 'pre_offset',
                                                                         'd_offset']].mean().iterrows()],
        }
    bins = pd.DataFrame(bin_rows).groupby(['protocol', 'bin'])[['n', 'null_sum', 'pre_sum', 'null_sq', 'pre_sq']].sum()
    bins['pixel_share'] = bins.n / bins.n.groupby(level=0).transform('sum')
    bins['null_signed'], bins['pre_signed'] = bins.null_sum / bins.n, bins.pre_sum / bins.n
    extra = bins.pre_sq - bins.null_sq
    bins['extra_sq_share'] = extra / extra.groupby(level=0).transform('sum')
    out = {'summary': summary, 'intensity_bins': bins.reset_index().to_dict('records')}
    (RESULTS / 'offset.json').write_text(json.dumps(out, indent=1, default=float) + '\n')
    pd.set_option('display.width', 200)
    for protocol, values in summary.items():
        print(protocol, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in values.items()
                         if k not in ('by_noise_quartile', 'by_scanner')})
        print(pd.DataFrame(values['by_scanner']).round(4).to_string())
        print(pd.DataFrame(values['by_noise_quartile']).round(5).to_string())
    print(bins[['pixel_share', 'null_signed', 'pre_signed', 'extra_sq_share']].round(5).to_string())


if __name__ == '__main__':
    main()
