"""Why does pre_network cost dB? Tables from the evaluation-only diagnostics.

Reads results/<arm>_slices.json (score.py), <arm>_ceiling_slices.json (ceiling.py), <arm>_leakage_slices.json
(leakage.py), swap_s<seed>_slices.json (swap.py), the saved targets and supports (EXP_DIR/scores/reference_images.npz)
and the dataset manifest. Writes results/why_summary.json:
  ceiling       per protocol: mean PSNR (dB) of the support-only perfect-maps output (trainer and kept regions)
  leakage       per protocol and arm: means of background_fill, coil_images_beyond_extent, map_beyond_extent,
                map_coherence (definitions in leakage.py)
  brain_scanner per brain scanner model: acquired column fraction, background level outside the support (mean target
                there over the slice max), pre's coil-image energy beyond the extent and background fill (mean of
                3 seeds), and pre - null kept-region PSNR (dB, mean of 3 seeds)
  swap          per protocol and seed: kept-region PSNR (dB) of the four decodes; mask cost = null network on pre's
                mask minus on its own; network cost = pre network minus null network, both on pre's mask. That split
                depends on the order, so also the order-free 2 x 2 effects: network effect = pre minus null network,
                averaged over both masks; mask effect = pre's minus null's mask, averaged over both networks;
                interaction = the network effect on pre's mask minus on null's
  spearman      within non-Biograph brain slices, per seed: rank correlation of pre - null kept PSNR with pre's
                coil-image energy beyond the extent and with the background level

    python reports/sense_mask__support_maps_loupe_r8/analysis/why.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(os.environ.get('EXP_DIR', '/export/scratch/bkadota/sense_mask__support_maps_loupe_r8'))
REPO = Path(__file__).resolve().parents[3]
RESULTS = Path(__file__).resolve().parent.parent / 'results'
MANIFEST = REPO / 'configs/datasets/fastmri_local_v1/manifest.csv'
SEEDS = (42, 43, 44)
PROTOCOLS = ('brain', 'knee-PD', 'knee-PDFS')
LEAKAGE = ('background_fill', 'coil_images_beyond_extent', 'map_beyond_extent', 'map_coherence')
DECODES = ('null_net_null_mask', 'null_net_pre_mask', 'pre_net_pre_mask', 'pre_net_null_mask')


def by_key(name):
    frame = pd.DataFrame(json.loads((RESULTS / name).read_text()))
    frame['key'] = frame.fname + ':' + frame.slice_id.astype(str)
    return frame.set_index('key')


def background_level(keys):
    reference = np.load(EXP_DIR / 'scores' / 'reference_images.npz')
    assert list(reference['keys']) == list(keys)
    target = reference['target'].astype(np.float32).reshape(len(keys), -1)
    outside = ~reference['pre_support'].reshape(len(keys), -1)
    return (target * outside).sum(axis=1) / outside.sum(axis=1) / target.max(axis=1)


def main():
    manifest = pd.read_csv(MANIFEST).set_index('file')
    scores = {(method, seed): by_key(f'{method}_s{seed}_slices.json') for method in ('null', 'pre') for seed in SEEDS}
    base = scores[('null', 42)]
    slices = pd.DataFrame({'condition': base.condition, 'model': manifest.loc[base.fname, 'model'].values},
                          index=base.index)
    ceiling = by_key('null_s42_ceiling_slices.json').loc[base.index]
    slices['extent_cols_fraction'] = ceiling.extent_cols_fraction
    slices['background_level'] = background_level(base.index)
    for seed in SEEDS:
        slices[f'kept_diff_s{seed}'] = scores[('pre', seed)].kept_psnr - scores[('null', seed)].kept_psnr
        leak = by_key(f'pre_s{seed}_leakage_slices.json').loc[base.index]
        for name in LEAKAGE:
            slices[f'pre_{name}_s{seed}'] = leak[name]
    seed_mean = lambda prefix: slices[[f'{prefix}_s{seed}' for seed in SEEDS]].mean(axis=1)  # noqa: E731
    slices['kept_diff'] = seed_mean('kept_diff')
    slices['pre_coil_images_beyond_extent'] = seed_mean('pre_coil_images_beyond_extent')
    slices['pre_background_fill'] = seed_mean('pre_background_fill')

    summary = {'ceiling': {}, 'leakage': {}, 'brain_scanner': {}, 'swap': {}, 'spearman': {}}
    for protocol in PROTOCOLS:
        chosen = ceiling[slices.condition == protocol]
        summary['ceiling'][protocol] = {region: float(chosen[f'support_only_{region}_psnr'].mean())
                                        for region in ('trainer', 'kept')}
        summary['leakage'][protocol] = {}
        for method in ('null', 'pre'):
            for seed in SEEDS:
                leak = by_key(f'{method}_s{seed}_leakage_slices.json').loc[base.index][slices.condition == protocol]
                summary['leakage'][protocol][f'{method}_s{seed}'] = {name: float(leak[name].mean()) for name in LEAKAGE}
        perfect = by_key('null_s42_leakage_slices.json').loc[base.index][slices.condition == protocol]
        summary['leakage'][protocol]['exact_pre_model'] = {
            'coil_images_beyond_extent': float(perfect.perfect_coil_images_beyond_extent.mean()),
            'map_beyond_extent': float(perfect.perfect_map_beyond_extent.mean())}

    brain = slices[slices.condition == 'brain']
    for model, group in brain.groupby('model'):
        summary['brain_scanner'][model] = {
            'slices': len(group), 'extent_cols_fraction': float(group.extent_cols_fraction.mean()),
            'background_level': float(group.background_level.mean()),
            'pre_coil_images_beyond_extent': float(group.pre_coil_images_beyond_extent.mean()),
            'pre_background_fill': float(group.pre_background_fill.mean()),
            'pre_minus_null_kept_db': float(group.kept_diff.mean())}

    for seed in SEEDS:
        swap = by_key(f'swap_s{seed}_slices.json').loc[base.index]
        for protocol in PROTOCOLS:
            chosen = swap[slices.condition == protocol]
            kept = {name: float(chosen[f'{name}_kept_psnr'].mean()) for name in DECODES}
            entry = summary['swap'].setdefault(protocol, {})
            network_on = {mask: kept[f'pre_net_{mask}_mask'] - kept[f'null_net_{mask}_mask'] for mask in ('null', 'pre')}
            mask_on = {net: kept[f'{net}_net_pre_mask'] - kept[f'{net}_net_null_mask'] for net in ('null', 'pre')}
            entry[str(seed)] = {**kept, 'mask_cost_db': mask_on['null'], 'network_cost_db': network_on['pre'],
                                'own_vs_own_db': kept['pre_net_pre_mask'] - kept['null_net_null_mask'],
                                'network_effect_order_free_db': (network_on['null'] + network_on['pre']) / 2,
                                'mask_effect_order_free_db': (mask_on['null'] + mask_on['pre']) / 2,
                                'interaction_db': network_on['pre'] - network_on['null']}

    others = brain[brain.model != 'Biograph_mMR']
    for seed in SEEDS:
        summary['spearman'][str(seed)] = {
            'beyond_extent': float(others[f'kept_diff_s{seed}'].corr(others[f'pre_coil_images_beyond_extent_s{seed}'],
                                                                     method='spearman')),
            'background_level': float(others[f'kept_diff_s{seed}'].corr(others.background_level, method='spearman'))}

    (RESULTS / 'why_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({'ceiling': summary['ceiling'], 'spearman': summary['spearman']}, indent=1))
    print(pd.DataFrame(summary['brain_scanner']).T.round(3).to_string())
    for protocol, seeds in summary['swap'].items():
        print(protocol, pd.DataFrame(seeds).T[['mask_cost_db', 'network_cost_db', 'own_vs_own_db', 'network_effect_order_free_db',
                                               'mask_effect_order_free_db', 'interaction_db']].round(2).to_dict('list'))
    for protocol, arms in summary['leakage'].items():
        print(protocol)
        print(pd.DataFrame(arms).T.round(4).to_string())


if __name__ == '__main__':
    main()
