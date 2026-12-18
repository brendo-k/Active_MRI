"""The frozen criteria and the 2 x 2 tables of sense_mask__loss_region_r8.

Reads the per-slice scores (score.py: <arm>_slices.json) and leak readouts (leakage.py: <arm>_leakage_slices.json) of
all 12 runs (whole arms from reports/sense_mask__support_maps_loupe_r8/results, region arms from this report), the
learned LOUPE maps (last_model.pt) and the dataset manifest. Per protocol (brain = FLAIR, knee-PD, knee-PDFS) and arm:
  psnr_trainer  mean over slices of the per-slice PSNR in the metric mask (dB; peak = the slice's target max)
  psnr_kept     the same inside metric mask and pre_network support
  ssim_trainer  mean SSIM in the metric mask
  nmse_db_cut   pooled NMSE (dB) in the metric mask outside the support: tissue pre zeroes (secondary readout)
  beyond_extent mean share of the coil images' k-space energy (S_c x) outside the acquired extent (leakage.py)
  background_fill  mean output over mean target outside the support (leakage.py)
Frozen criteria (proposal.md), brain, paired by seed:
  S1  pre_region beyond_extent < 1% in 3 of 3 seeds
  S2  (pre_region - null_region) - (pre_whole - null_whole) psnr_trainer >= +2.0 dB in 3 of 3 seeds
  Pass = S1 and S2; support viable = Pass and mean over seeds of pre_region - null_region >= -0.3 dB;
  Fail = S1 and not S2; Inconclusive = not S1.
Masks: smooth-band correlation of the learned p maps (definitions in the parked analysis/masks.py), same seed, between
loss arms and between map arms, against the lowest between-seed correlation within an arm.

    python reports/sense_mask__loss_region_r8/analysis/compare.py
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd
import torch

from common import ARMS, EXP_DIR, MANIFEST, METHODS, PARKED, PROTOCOLS, RESULTS, SEEDS, LOSSES, run_dir, slices

sys.path.insert(0, str(PARKED / 'analysis'))
from masks import corr, radius, ring_sums, smooth  # noqa: E402

S1_BAR, S2_BAR, VIABLE_BAR = 0.01, 2.0, -0.3
LEAKAGE = ('coil_images_beyond_extent', 'background_fill', 'map_beyond_extent', 'map_coherence')


def nmse_db(frame, region):
    return float(10 * np.log10(frame[f'{region}_sse'].sum() / frame[f'{region}_energy'].sum()))


def readouts(frame, leak):
    return {'psnr_trainer': float(frame.trainer_psnr.mean()), 'psnr_kept': float(frame.kept_psnr.mean()),
            'ssim_trainer': float(frame.trainer_ssim.mean()), 'nmse_db_cut': nmse_db(frame, 'cut'),
            'beyond_extent': float(leak.coil_images_beyond_extent.mean()),
            'background_fill': float(leak.background_fill.mean()),
            'map_beyond_extent': float(leak.map_beyond_extent.mean()), 'map_coherence': float(leak.map_coherence.mean()),
            'slices': len(frame)}


def cell(table, protocol, method, loss, seed, name):
    return float(table.loc[(protocol, method, loss, seed), name])


def contrasts(table, protocol, name):
    """Per seed: pre - null under each loss, the loss effect on each map, and the interaction."""
    out = {}
    for seed in SEEDS:
        value = lambda method, loss: cell(table, protocol, method, loss, seed, name)  # noqa: E731
        out[seed] = {'pre_minus_null_whole': value('pre', 'whole') - value('null', 'whole'),
                     'pre_minus_null_region': value('pre', 'region') - value('null', 'region'),
                     'region_minus_whole_null': value('null', 'region') - value('null', 'whole'),
                     'region_minus_whole_pre': value('pre', 'region') - value('pre', 'whole')}
        out[seed]['interaction'] = out[seed]['pre_minus_null_region'] - out[seed]['pre_minus_null_whole']
    return out


def probability(arm):
    checkpoint = torch.load(run_dir(arm) / 'last_model.pt', map_location='cpu', weights_only=False)
    logits = checkpoint['model']['sampler.mask_net.mask']
    return torch.sigmoid(checkpoint['options'].slope * logits[0, ..., 0].double()).numpy()


def mask_readouts():
    maps = {arm: probability(arm) for arm in ARMS}
    shape = maps[ARMS[0]].shape
    region = np.ones(shape, bool)
    region[shape[0] // 2 - 5:shape[0] // 2 + 5, shape[1] // 2 - 5:shape[1] // 2 + 5] = False
    smoothed = {arm: smooth(p, region) for arm, p in maps.items()}
    smooth_corr = lambda a, b: corr(smoothed[a], smoothed[b], region)  # noqa: E731
    within = {f'{method}_{loss}': {f'{s}|{t}': smooth_corr(f'{method}_{loss}_s{s}', f'{method}_{loss}_s{t}')
                                   for s, t in itertools.combinations(SEEDS, 2)}
              for method in METHODS for loss in LOSSES}
    same_seed = {}
    for seed in SEEDS:
        same_seed[seed] = {
            'null_region|null_whole': smooth_corr(f'null_region_s{seed}', f'null_whole_s{seed}'),
            'pre_region|pre_whole': smooth_corr(f'pre_region_s{seed}', f'pre_whole_s{seed}'),
            'pre_whole|null_whole': smooth_corr(f'pre_whole_s{seed}', f'null_whole_s{seed}'),
            'pre_region|null_region': smooth_corr(f'pre_region_s{seed}', f'null_region_s{seed}'),
            'pre_region|null_whole': smooth_corr(f'pre_region_s{seed}', f'null_whole_s{seed}')}
    r = radius(shape)
    rings = {}
    for arm, p in maps.items():
        inside = np.where(region, p, 0)
        sums = ring_sums(inside, r)
        rings[arm] = {ring: value / inside.sum() for ring, value in sums.items()}
    floor = min(value for arm in within.values() for value in arm.values())
    (EXP_DIR / 'scores').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EXP_DIR / 'scores' / 'probability_maps.npz', **{arm: p.astype(np.float32) for arm, p in maps.items()})
    return {'within_arm_between_seed_smooth_corr': within, 'within_arm_min': floor,
            'same_seed_smooth_corr': same_seed, 'ring_shares_of_p': rings}


def main():
    manifest = pd.read_csv(MANIFEST, keep_default_na=False).set_index('file')
    scores = {arm: slices(arm) for arm in ARMS}
    leaks = {arm: slices(arm, '_leakage_slices.json') for arm in ARMS}
    reference = scores['null_whole_s42'].index
    for arm in ARMS:
        assert scores[arm].index.equals(reference), arm
        leaks[arm] = leaks[arm].loc[reference]
    conditions = scores['null_whole_s42'].condition
    model = pd.Series(manifest.loc[scores['null_whole_s42'].fname, 'model'].values, index=reference)

    rows, scanner_rows = [], []
    for arm in ARMS:
        method, loss, seed = arm.split('_')
        for protocol in PROTOCOLS:
            chosen = conditions == protocol
            rows.append({'protocol': protocol, 'method': method, 'loss': loss, 'seed': int(seed[1:]),
                         **readouts(scores[arm][chosen], leaks[arm][chosen])})
        for scanner, index in model[conditions == 'brain'].groupby(model[conditions == 'brain']).groups.items():
            scanner_rows.append({'scanner': scanner, 'method': method, 'loss': loss, 'seed': int(seed[1:]),
                                 'volumes': scores[arm].loc[index].fname.nunique(),
                                 **readouts(scores[arm].loc[index], leaks[arm].loc[index])})
    table = pd.DataFrame(rows).set_index(['protocol', 'method', 'loss', 'seed']).sort_index()
    scanners = pd.DataFrame(scanner_rows)

    per_protocol = {}
    for protocol in PROTOCOLS:
        per_protocol[protocol] = {name: contrasts(table, protocol, name)
                                  for name in ('psnr_trainer', 'psnr_kept', 'ssim_trainer', 'nmse_db_cut')}
        per_protocol[protocol]['cells_mean'] = {
            f'{method}_{loss}': {name: float(table.loc[(protocol, method, loss)][name].mean())
                                 for name in ('psnr_trainer', 'psnr_kept', 'ssim_trainer', 'nmse_db_cut', 'beyond_extent',
                                              'background_fill', 'map_beyond_extent', 'map_coherence')}
            for method in METHODS for loss in LOSSES}

    brain = per_protocol['brain']['psnr_trainer']
    s1_values = {seed: cell(table, 'brain', 'pre', 'region', seed, 'beyond_extent') for seed in SEEDS}
    s2_values = {seed: brain[seed]['interaction'] for seed in SEEDS}
    s1 = all(value < S1_BAR for value in s1_values.values())
    s2 = all(value >= S2_BAR for value in s2_values.values())
    pre_minus_null_region_mean = float(np.mean([brain[seed]['pre_minus_null_region'] for seed in SEEDS]))
    outcome = 'pass' if s1 and s2 else 'fail' if s1 else 'inconclusive'
    criteria = {
        'S1': {'readout': 'brain pre_region coil-image energy beyond the acquired extent (share)', 'bar': f'< {S1_BAR}',
               'per_seed': s1_values, 'met': s1},
        'S2': {'readout': 'brain (pre_region - null_region) - (pre_whole - null_whole), trainer PSNR (dB)',
               'bar': f'>= {S2_BAR}', 'per_seed': s2_values, 'mean': float(np.mean(list(s2_values.values()))), 'met': s2},
        'outcome': outcome,
        'support_viable': {'readout': 'brain pre_region - null_region, trainer PSNR, mean of 3 seeds (dB)',
                           'bar': f'>= {VIABLE_BAR}', 'value': pre_minus_null_region_mean,
                           'met': outcome == 'pass' and pre_minus_null_region_mean >= VIABLE_BAR}}

    scanner_summary = {}
    for scanner, group in scanners.groupby('scanner'):
        wide = group.set_index(['method', 'loss', 'seed'])
        entry = {'volumes': int(group.volumes.iloc[0]), 'slices': int(group.slices.iloc[0])}
        for loss in LOSSES:
            diff = [wide.loc[('pre', loss, seed), 'psnr_trainer'] - wide.loc[('null', loss, seed), 'psnr_trainer']
                    for seed in SEEDS]
            entry[f'pre_minus_null_{loss}_db'] = float(np.mean(diff))
            entry[f'pre_{loss}_beyond_extent'] = float(np.mean([wide.loc[('pre', loss, seed), 'beyond_extent']
                                                                for seed in SEEDS]))
            entry[f'null_{loss}_psnr_trainer'] = float(np.mean([wide.loc[('null', loss, seed), 'psnr_trainer']
                                                                for seed in SEEDS]))
        scanner_summary[scanner] = entry

    masks = mask_readouts()
    grad_stats_file = RESULTS / 'grad_stats.json'
    grad_stats = json.loads(grad_stats_file.read_text()) if grad_stats_file.exists() else None

    RESULTS.mkdir(exist_ok=True)
    table.reset_index().to_csv(RESULTS / 'protocol_table.csv', index=False)
    (RESULTS / 'criteria.json').write_text(json.dumps(criteria, indent=1) + '\n')
    (RESULTS / 'contrasts.json').write_text(json.dumps(per_protocol, indent=1) + '\n')
    (RESULTS / 'brain_scanners.json').write_text(json.dumps(scanner_summary, indent=1) + '\n')
    (RESULTS / 'masks.json').write_text(json.dumps(masks, indent=1) + '\n')

    print(json.dumps(criteria, indent=1))
    for protocol in PROTOCOLS:
        print(protocol, pd.DataFrame(per_protocol[protocol]['psnr_trainer']).T.round(3).to_dict('list'))
        print(pd.DataFrame(per_protocol[protocol]['cells_mean']).T.round(4).to_string())
    print(pd.DataFrame(scanner_summary).T.round(3).to_string())
    print(json.dumps(masks['same_seed_smooth_corr'], indent=1), 'within-arm floor', round(masks['within_arm_min'], 4))
    if grad_stats is not None:
        print(pd.DataFrame(grad_stats).T[['clipped_share', 'total_norm_median', 'reconstructor_norm_median']].round(4))


if __name__ == '__main__':
    main()
