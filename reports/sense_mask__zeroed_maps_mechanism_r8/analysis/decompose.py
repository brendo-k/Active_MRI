"""Readout 1: split pre - null (region loss) trainer-region PSNR into the kept-region part and the cut-region part.

Per slice, trainer SSE = kept SSE + cut SSE (kept = metric mask inside the pre_network support, cut = metric mask
outside it), and PSNR(K, C) = 10 log10(peak^2 n / (K + C)) with n the metric-mask pixel count. The gap
PSNR(K_pre, C_pre) - PSNR(K_null, C_null) splits exactly into
  kept part = mean over the two substitution orders of the change from swapping null's kept SSE for pre's
  cut part  = gap - kept part
Means over slices per protocol and seed, and per brain scanner (seed mean). Cut floor = pooled cut SSE / cut target
energy (linear NMSE; 1 means the output is zero there).

    python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/decompose.py
"""
import json

import numpy as np
import pandas as pd

from common import PROTOCOLS, RESULTS, SEEDS, scanners, source_slices


def psnr(peak, count, kept, cut):
    return 10 * np.log10(peak ** 2 * count / np.maximum(kept + cut, 1e-30))


def split(null, pre):
    peak, n = null.peak, null.trainer_count
    full = psnr(peak, n, pre.kept_sse, pre.cut_sse) - psnr(peak, n, null.kept_sse, null.cut_sse)
    kept_first = psnr(peak, n, pre.kept_sse, null.cut_sse) - psnr(peak, n, null.kept_sse, null.cut_sse)
    kept_last = psnr(peak, n, pre.kept_sse, pre.cut_sse) - psnr(peak, n, null.kept_sse, pre.cut_sse)
    kept = 0.5 * (kept_first + kept_last)
    return pd.DataFrame({'gap': full, 'kept_part': kept, 'cut_part': full - kept})


def summarise(parts, null, pre):
    has_cut = null.cut_count > 0
    return {'gap_db': float(parts.gap.mean()), 'kept_part_db': float(parts.kept_part.mean()),
            'cut_part_db': float(parts.cut_part.mean()),
            'cut_share_of_gap': float(parts.cut_part.mean() / parts.gap.mean()),
            'cut_floor_pre': float(pre.cut_sse.sum() / pre.cut_energy.sum()) if has_cut.any() else None,
            'cut_nmse_null': float(null.cut_sse.sum() / null.cut_energy.sum()) if has_cut.any() else None,
            'slices_with_cut': float(has_cut.mean()),
            'cut_area_share': float((null.cut_count / null.trainer_count).mean()),
            'cut_energy_share': float((null.cut_energy / null.trainer_energy).mean()),
            'slices': int(len(parts))}


def main():
    per_seed, scanner_rows, worst = {}, [], []
    for seed in SEEDS:
        null, pre = source_slices('null', seed), source_slices('pre', seed)
        pre = pre.loc[null.index]
        for frame in (null, pre):
            assert np.allclose(frame.trainer_sse, frame.kept_sse + frame.cut_sse, rtol=1e-4), 'trainer != kept + cut'
        parts = split(null, pre)
        protocol = null.condition
        per_seed[seed] = {p: summarise(parts[protocol == p], null[protocol == p], pre[protocol == p]) for p in PROTOCOLS}
        brain = protocol == 'brain'
        models = scanners(null.fname[brain])
        for scanner, index in models.groupby(models).groups.items():
            entry = summarise(parts.loc[index], null.loc[index], pre.loc[index])
            scanner_rows.append({'seed': seed, 'scanner': scanner, 'volumes': int(null.loc[index].fname.nunique()), **entry})
        frame = parts.assign(protocol=protocol, fname=null.fname, seed=seed)
        worst.append(frame)
    table = pd.DataFrame([{'seed': seed, 'protocol': p, **values} for seed, row in per_seed.items() for p, values in row.items()])
    means = table.groupby('protocol')[['gap_db', 'kept_part_db', 'cut_part_db', 'cut_floor_pre', 'cut_nmse_null',
                                       'slices_with_cut', 'cut_area_share', 'cut_energy_share']].mean()
    scanner_table = pd.DataFrame(scanner_rows)
    scanner_means = scanner_table.groupby('scanner')[['volumes', 'gap_db', 'kept_part_db', 'cut_part_db', 'slices_with_cut',
                                                      'cut_energy_share']].mean()
    volumes = pd.concat(worst).groupby(['protocol', 'fname'])[['gap', 'kept_part', 'cut_part']].mean()
    out = {'per_seed': table.to_dict('records'), 'protocol_means': means.reset_index().to_dict('records'),
           'brain_scanners_per_seed': scanner_rows, 'brain_scanner_means': scanner_means.reset_index().to_dict('records'),
           'worst_volumes': {p: volumes.loc[p].sort_values('gap').head(5).reset_index().to_dict('records') for p in PROTOCOLS}}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / 'decomposition.json').write_text(json.dumps(out, indent=1) + '\n')
    pd.set_option('display.width', 200)
    print(table.round(3).to_string())
    print(means.round(3).to_string())
    print(scanner_means.round(3).to_string())
    for p in PROTOCOLS:
        print(p, volumes.loc[p].sort_values('gap').head(5).round(2).to_string())


if __name__ == '__main__':
    main()
