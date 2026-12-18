"""The frozen criteria and every table of sense_mask__outline_support_r8.

Reads the per-slice scores (parked scorer: <arm>_slices.json, _summary.json) of the nine runs, results/image_slices.csv and
image_arm_slices.csv (image_readouts.py), the learned LOUPE maps (last_model.pt) and the dataset manifest.

Per protocol (brain = FLAIR, knee-PD, knee-PDFS), arm and seed, means over slices:
  psnr_trainer  per-slice PSNR in the trainer metric mask (dB; peak = the slice's target max)
  psnr_kept     the same inside the metric mask and the 0.1 support
  ssim_trainer  SSIM in the metric mask
  nmse_db_cut   pooled NMSE (dB) in the metric mask outside the 0.1 support (0 dB = the output is zero there)
Frozen criteria (proposal.md), psnr_trainer, outline_region minus a control, paired by seed:
  M        knee-PD outline - pre >= +0.5 dB in 3 of 3 seeds
  Pass     M; brain outline - null >= +0.10 dB in 3 of 3; knee-PD and knee-PDFS outline - null >= -0.05 dB (mean of 3)
  Cost removed  M, not Pass, outline - null >= -0.05 dB (mean of 3) on all three protocols
  Improved, not viable  M, neither; Fail  not M
  Invalid run  not 40 epochs, or trainer SSIM < 0.80 on any protocol (as written; see validity)
  Also: support viable = brain outline - null >= -0.30 dB (mean of 3).
Decomposition (as reports/sense_mask__zeroed_maps_mechanism_r8 decompose.py): per slice, trainer SSE = kept SSE + cut
SSE, and the PSNR gap between two arms splits exactly into a kept part (mean over the two substitution orders of
swapping the kept SSE) and a cut part (the rest); on the fixed 0.1 regions (scorer SSE) and on the outline's own regions
(float16 images). By scanner stratum (manifest model and field): the same contrasts per protocol and stratum.
Offset (as offset.py there): kept-region brightness offset per arm, its change against null, and its Spearman
correlation with the slice's noise floor. Masks: smooth-band correlation of the learned p maps (parked masks.py).

    python reports/sense_mask__outline_support_r8/analysis/compare.py
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd
import torch

from common import (METHODS, PARKED_ANALYSIS, PROTOCOLS, RESULTS, SEEDS, OUTLINE_EXP_DIR, arm, run_dir, slices,
                    strata, summary)

sys.path.insert(0, str(PARKED_ANALYSIS))
from masks import corr, radius, ring_sums, smooth  # noqa: E402

M_BAR, BRAIN_PASS_BAR, KNEE_PASS_BAR, COST_BAR, VIABLE_BAR, SSIM_BAR = 0.5, 0.10, -0.05, -0.05, -0.30, 0.80
PAIRS = (('outline', 'null'), ('pre', 'null'), ('outline', 'pre'))
MIN_STRATUM_SLICES = 30


def nmse_db(frame, region):
    return float(10 * np.log10(frame[f'{region}_sse'].sum() / frame[f'{region}_energy'].sum()))


def psnr(peak, count, kept, cut):
    return 10 * np.log10(peak ** 2 * count / np.maximum(kept + cut, 1e-30))


def split(peak, count, a_kept, a_cut, b_kept, b_cut):
    gap = psnr(peak, count, a_kept, a_cut) - psnr(peak, count, b_kept, b_cut)
    kept = 0.5 * ((psnr(peak, count, a_kept, b_cut) - psnr(peak, count, b_kept, b_cut))
                  + (psnr(peak, count, a_kept, a_cut) - psnr(peak, count, b_kept, a_cut)))
    return pd.DataFrame({'gap': gap, 'kept_part': kept, 'cut_part': gap - kept})


def protocol_table(scores, conditions):
    rows = []
    for (method, seed), frame in scores.items():
        for protocol in PROTOCOLS:
            chosen = frame[conditions == protocol]
            rows.append({'protocol': protocol, 'method': method, 'seed': seed, 'slices': len(chosen),
                         'psnr_trainer': float(chosen.trainer_psnr.mean()), 'psnr_kept': float(chosen.kept_psnr.mean()),
                         'ssim_trainer': float(chosen.trainer_ssim.mean()), 'nmse_db_cut': nmse_db(chosen, 'cut')})
    return pd.DataFrame(rows).set_index(['protocol', 'method', 'seed']).sort_index()


def contrasts(table):
    out = {}
    for protocol in PROTOCOLS:
        out[protocol] = {}
        for readout in ('psnr_trainer', 'psnr_kept', 'ssim_trainer', 'nmse_db_cut'):
            per_seed = {seed: {f'{a}_minus_{b}': float(table.loc[(protocol, a, seed), readout]
                                                       - table.loc[(protocol, b, seed), readout]) for a, b in PAIRS}
                        for seed in SEEDS}
            means = {name: float(np.mean([per_seed[s][name] for s in SEEDS])) for name in per_seed[SEEDS[0]]}
            out[protocol][readout] = {'per_seed': per_seed, 'mean': means}
        out[protocol]['arm_means'] = {method: {readout: float(table.loc[(protocol, method)][readout].mean())
                                               for readout in ('psnr_trainer', 'psnr_kept', 'ssim_trainer', 'nmse_db_cut')}
                                      for method in METHODS}
        null = table.loc[(protocol, 'null')].psnr_trainer
        out[protocol]['null_seed_spread_db'] = float(null.max() - null.min())
    return out


def criteria(table, summaries):
    value = lambda protocol, a, b, seed: float(table.loc[(protocol, a, seed), 'psnr_trainer']  # noqa: E731
                                               - table.loc[(protocol, b, seed), 'psnr_trainer'])
    m_seeds = {seed: value('knee-PD', 'outline', 'pre', seed) for seed in SEEDS}
    brain_seeds = {seed: value('brain', 'outline', 'null', seed) for seed in SEEDS}
    means = {p: float(np.mean([value(p, 'outline', 'null', seed) for seed in SEEDS])) for p in PROTOCOLS}
    m = all(v >= M_BAR for v in m_seeds.values())
    passed = (m and all(v >= BRAIN_PASS_BAR for v in brain_seeds.values())
              and means['knee-PD'] >= KNEE_PASS_BAR and means['knee-PDFS'] >= KNEE_PASS_BAR)
    cost_removed = m and not passed and all(v >= COST_BAR for v in means.values())
    outcome = ('Pass' if passed else 'Cost removed' if cost_removed else 'Improved, not viable' if m else 'Fail')

    epochs = {name: s['epoch'] for name, s in summaries.items()}
    ssim = {f'{method}_region_s{seed}': {p: float(table.loc[(p, method, seed), 'ssim_trainer']) for p in PROTOCOLS}
            for method in METHODS for seed in SEEDS}
    below = {name: [p for p, v in values.items() if v < SSIM_BAR] for name, values in ssim.items()}
    pooled = {name: s['SSIM_Masked'] for name, s in summaries.items()}
    pdfs_vs_null = {seed: ssim[arm('outline', seed)]['knee-PDFS'] - ssim[arm('null', seed)]['knee-PDFS'] for seed in SEEDS}
    validity = {
        'epochs': epochs, 'all_40_epochs': all(e == 40 for e in epochs.values()),
        'ssim_trainer_by_protocol': ssim, 'protocols_below_0.80': below,
        'as_written_invalid_runs': sorted(name for name, protocols in below.items() if protocols or epochs[name] != 40),
        'pooled_ssim_masked': pooled, 'pooled_all_at_least_0.80': all(v >= SSIM_BAR for v in pooled.values()),
        'outline_minus_null_pdfs_ssim': pdfs_vs_null,
        'sampled_fraction': {name: [s['sampled_fraction_min'], s['sampled_fraction_max']] for name, s in summaries.items()},
        'eval_mask_deterministic': {name: s['eval_mask_deterministic'] for name, s in summaries.items()}}
    invalid = validity['as_written_invalid_runs']
    only_pdfs_ssim = validity['all_40_epochs'] and all(set(protocols) <= {'knee-PDFS'} for protocols in below.values())
    if not invalid:
        as_written = outcome
    else:
        as_written = (f'Invalid as written: {len(invalid)} of {len(epochs)} runs (controls included) have trainer SSIM < '
                      f'{SSIM_BAR} on {sorted({p for protocols in below.values() for p in protocols})}')
    return {
        'M': {'readout': 'knee-PD outline_region - pre_region, trainer PSNR (dB)', 'bar': f'>= {M_BAR} in 3 of 3',
              'per_seed': m_seeds, 'mean': float(np.mean(list(m_seeds.values()))), 'met': m},
        'Pass_brain': {'readout': 'brain outline_region - null_region (dB)', 'bar': f'>= {BRAIN_PASS_BAR} in 3 of 3',
                       'per_seed': brain_seeds, 'met': all(v >= BRAIN_PASS_BAR for v in brain_seeds.values())},
        'Pass_knee': {'readout': 'knee outline_region - null_region, mean of 3 seeds (dB)', 'bar': f'>= {KNEE_PASS_BAR}',
                      'knee-PD': means['knee-PD'], 'knee-PDFS': means['knee-PDFS'],
                      'met': means['knee-PD'] >= KNEE_PASS_BAR and means['knee-PDFS'] >= KNEE_PASS_BAR},
        'Cost_removed': {'readout': 'outline_region - null_region, mean of 3 seeds, every protocol (dB)',
                         'bar': f'>= {COST_BAR}', 'means': means, 'met_bar': all(v >= COST_BAR for v in means.values())},
        'support_viable': {'readout': 'brain outline_region - null_region, mean of 3 seeds (dB)', 'bar': f'>= {VIABLE_BAR}',
                           'value': means['brain'], 'met': means['brain'] >= VIABLE_BAR},
        'outcome_as_written': as_written,
        'outcome_if_pdfs_ssim_waived': outcome if only_pdfs_ssim else None,
        'outcome_from_psnr_criteria': outcome, 'validity': validity}


def decompositions(scores, conditions, images, per_slice):
    out = {'fixed_0.1_regions': {}, 'outline_regions': {}}
    for a, b in PAIRS:
        for seed in SEEDS:
            x, y = scores[(a, seed)], scores[(b, seed)]
            parts = split(x.peak, x.trainer_count, x.kept_sse, x.cut_sse, y.kept_sse, y.cut_sse)
            xi, yi = images[(a, seed)], images[(b, seed)]
            own = split(per_slice.peak, per_slice.trainer_count, xi.okept_sse, xi.ocut_sse, yi.okept_sse, yi.ocut_sse)
            for name, frame in (('fixed_0.1_regions', parts), ('outline_regions', own)):
                for protocol in PROTOCOLS:
                    chosen = frame[conditions == protocol]
                    out[name].setdefault(f'{a}_minus_{b}', {}).setdefault(protocol, {})[seed] = {
                        column: float(chosen[column].mean()) for column in ('gap', 'kept_part', 'cut_part')}
    for name in out:
        for pair, protocols in out[name].items():
            for protocol, per_seed in protocols.items():
                per_seed['mean'] = {c: float(np.mean([per_seed[s][c] for s in SEEDS])) for c in ('gap', 'kept_part', 'cut_part')}
    has = per_slice.ocut_count > 0
    out['outline_support'] = {p: {
        'slices': int((conditions == p).sum()), 'slices_with_cut': float(has[conditions == p].mean()),
        'cut_area_share': float((per_slice.ocut_count / per_slice.trainer_count)[conditions == p].mean()),
        'cut_energy_share': float((per_slice.ocut_energy / per_slice.trainer_energy)[conditions == p].mean()),
        'outline_area': float(per_slice.outline_area[conditions == p].mean()),
        'pre_area': float(per_slice.pre_area[conditions == p].mean()),
        'outline_arm_cut_nmse': {seed: float(images[('outline', seed)].ocut_sse[(conditions == p) & has].sum()
                                             / per_slice.ocut_energy[(conditions == p) & has].sum())
                                 if has[conditions == p].any() else None for seed in SEEDS}}
        for p in PROTOCOLS}
    f16 = {f'{m}_s{s}': float(np.abs(psnr(per_slice.peak, per_slice.trainer_count, images[(m, s)].trainer_sse_f16, 0)
                                     - scores[(m, s)].trainer_psnr).max()) for m in METHODS for s in SEEDS}
    out['float16_vs_scorer_max_abs_db'] = f16
    return out


def scanner_table(scores, conditions, stratum):
    rows = []
    for protocol in PROTOCOLS:
        for name, index in stratum[conditions == protocol].groupby(stratum[conditions == protocol]).groups.items():
            if len(index) < MIN_STRATUM_SLICES:
                continue
            means = {(m, s): float(scores[(m, s)].loc[index].trainer_psnr.mean()) for m in METHODS for s in SEEDS}
            row = {'protocol': protocol, 'stratum': name, 'slices': len(index),
                   'volumes': int(scores[('null', 42)].loc[index].fname.nunique()),
                   'null_psnr': float(np.mean([means[('null', s)] for s in SEEDS]))}
            for a, b in PAIRS:
                values = [means[(a, s)] - means[(b, s)] for s in SEEDS]
                row[f'{a}_minus_{b}'] = float(np.mean(values))
                row[f'{a}_minus_{b}_min'], row[f'{a}_minus_{b}_max'] = float(min(values)), float(max(values))
            rows.append(row)
    return pd.DataFrame(rows)


def offset_readouts(images, per_slice, conditions, stratum):
    frame = pd.concat([images[(m, s)].reset_index().assign(method=m, seed=s, condition=conditions.values, stratum=stratum.values,
                                             noise_floor=per_slice.noise_floor.values)
                       for m in METHODS for s in SEEDS])
    wide = frame.pivot_table(index=['key', 'seed', 'condition', 'stratum', 'noise_floor'], columns='method',
                             values='kept_offset').reset_index().dropna(subset=list(METHODS))
    for m in ('pre', 'outline'):
        wide[f'd_{m}'] = wide[m] - wide.null

    def describe(group):
        entry = {'slices': int(group.key.nunique()), 'noise_floor_median': float(group.noise_floor.median())}
        for m in METHODS:
            entry[f'{m}_offset'] = float(group[m].mean())
            entry[f'{m}_abs_offset'] = float(group[m].abs().mean())
        for m in ('pre', 'outline'):
            entry[f'd_{m}'] = float(group[f'd_{m}'].mean())
            entry[f'spearman_d_{m}_vs_noise_floor'] = float(group[f'd_{m}'].corr(group.noise_floor, method='spearman'))
            entry[f'share_abs_{m}_gt_null'] = float((group[m].abs() > group.null.abs()).mean())
        return entry

    out = {}
    for protocol in PROTOCOLS:
        group = wide[wide.condition == protocol]
        quartile = pd.qcut(group.noise_floor, 4, labels=['lowest', 'q2', 'q3', 'highest'])
        out[protocol] = {**describe(group),
                         'by_scanner': [{'stratum': name, **describe(members)} for name, members in group.groupby('stratum')
                                        if members.key.nunique() >= MIN_STRATUM_SLICES],
                         'by_noise_quartile': [{'quartile': str(name), **describe(members)}
                                               for name, members in group.groupby(quartile, observed=True)]}
    return out


def probability(name):
    checkpoint = torch.load(run_dir(name) / 'last_model.pt', map_location='cpu', weights_only=False)
    logits = checkpoint['model']['sampler.mask_net.mask']
    assert logits.shape[0] == 1, logits.shape
    return torch.sigmoid(checkpoint['options'].slope * logits[0, ..., 0].double()).numpy()


def mask_readouts():
    maps = {arm(m, s): probability(arm(m, s)) for m in METHODS for s in SEEDS}
    shape = next(iter(maps.values())).shape
    region = np.ones(shape, bool)
    region[shape[0] // 2 - 5:shape[0] // 2 + 5, shape[1] // 2 - 5:shape[1] // 2 + 5] = False
    smoothed = {name: smooth(p, region) for name, p in maps.items()}
    pair_corr = lambda a, b: corr(smoothed[a], smoothed[b], region)  # noqa: E731
    within = {m: {f'{s}|{t}': pair_corr(arm(m, s), arm(m, t)) for s, t in itertools.combinations(SEEDS, 2)} for m in METHODS}
    same_seed = {seed: {f'{a}|{b}': pair_corr(arm(a, seed), arm(b, seed)) for a, b in PAIRS} for seed in SEEDS}
    r = radius(shape)
    rings = {}
    for name, p in maps.items():
        inside = np.where(region, p, 0)
        rings[name] = {ring: value / inside.sum() for ring, value in ring_sums(inside, r).items()}
    (OUTLINE_EXP_DIR / 'scores').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTLINE_EXP_DIR / 'scores' / 'probability_maps.npz',
                        **{name: p.astype(np.float32) for name, p in maps.items()})
    return {'within_arm_between_seed_smooth_corr': within,
            'within_arm_min': float(min(v for values in within.values() for v in values.values())),
            'same_seed_smooth_corr': same_seed, 'ring_shares_of_p': rings}


def main():
    scores = {(m, s): slices(arm(m, s)) for m in METHODS for s in SEEDS}
    summaries = {arm(m, s): summary(arm(m, s)) for m in METHODS for s in SEEDS}
    index = scores[('null', 42)].index
    for key, frame in scores.items():
        assert frame.index.equals(index), key
    conditions = scores[('null', 42)].condition
    stratum = strata(scores[('null', 42)].fname)
    per_slice = pd.read_csv(RESULTS / 'image_slices.csv', keep_default_na=False, na_values=['']).set_index('key')
    assert per_slice.index.equals(index), 'image_slices order'
    arm_slices = pd.read_csv(RESULTS / 'image_arm_slices.csv', keep_default_na=False, na_values=[''])
    images = {(m, s): group.set_index('key').loc[index] for (m, s), group in arm_slices.groupby(['method', 'seed'])}

    table = protocol_table(scores, conditions)
    result = criteria(table, summaries)
    contrast = contrasts(table)
    parts = decompositions(scores, conditions, images, per_slice)
    scanners = scanner_table(scores, conditions, stratum)
    offsets = offset_readouts(images, per_slice, conditions, stratum)
    masks = mask_readouts()

    table.reset_index().to_csv(RESULTS / 'protocol_table.csv', index=False)
    scanners.to_csv(RESULTS / 'scanners.csv', index=False)
    for name, value in (('criteria', result), ('contrasts', contrast), ('decomposition', parts), ('offset', offsets),
                        ('masks', masks)):
        (RESULTS / f'{name}.json').write_text(json.dumps(value, indent=1, default=float) + '\n')

    pd.set_option('display.width', 250)
    print(json.dumps({k: v for k, v in result.items() if k != 'validity'}, indent=1))
    print(json.dumps({k: result['validity'][k] for k in ('all_40_epochs', 'protocols_below_0.80', 'pooled_all_at_least_0.80',
                                                         'outline_minus_null_pdfs_ssim')}, indent=1))
    print(table.round(3).to_string())
    for protocol in PROTOCOLS:
        print(protocol, json.dumps(contrast[protocol]['psnr_trainer']['mean']), 'kept',
              json.dumps(contrast[protocol]['psnr_kept']['mean']), 'null spread', contrast[protocol]['null_seed_spread_db'])
    for name in ('fixed_0.1_regions', 'outline_regions'):
        for pair, protocols in parts[name].items():
            print(name, pair, {p: {k: round(v, 3) for k, v in values['mean'].items()} for p, values in protocols.items()})
    print(json.dumps(parts['outline_support'], indent=1), parts['float16_vs_scorer_max_abs_db'])
    print(scanners.round(3).to_string())
    for protocol, values in offsets.items():
        print(protocol, {k: round(v, 4) for k, v in values.items() if isinstance(v, float)})
        print(pd.DataFrame(values['by_scanner']).round(4).to_string())
    print(json.dumps(masks['same_seed_smooth_corr'], indent=1), 'within-arm floor', round(masks['within_arm_min'], 4))


if __name__ == '__main__':
    main()
