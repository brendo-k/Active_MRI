"""The frozen criteria and every table of sense_mask__cascade_supervision_r8.

Reads the per-slice scores of the twelve runs (parked scorer: <arm>_slices.json and _summary.json, in this report's
results for the new arms and in the reused reports' results for the controls), the per-cascade probe
(results/cascade_probe/<arm>.json and _gate.json), the learned LOUPE maps (last_model.pt) and the dataset manifest.

Readouts (trainer metric mask; per-slice PSNR with the slice's target max as peak, then the slice mean):
  pooled PSNR   the scorer's PSNR_Masked over all 1,938 val slices (dB); per protocol, the slice mean of trainer_psnr
  gain          <maps>_cascade_s - <maps>_region_s, same maps, same seed (dB)
  interaction   outline gain - null gain, same seed (dB)
  support cost  outline_<loss>_s - null_<loss>_s (dB)
Frozen criteria (proposal.md), pooled PSNR, each row read on its own:
  Stabilisation transfers   gain >= +0.05 dB in both maps arms, 3 of 3 seeds each
  Workspace matters         interaction <= -0.05 dB in 3 of 3 seeds
  Closes the support cost   interaction >= +0.05 dB in 3 of 3, and mean outline_cascade - null_cascade >= -0.05 dB
  Deep supervision hurts    gain <= -0.05 dB in both maps arms, 3 of 3 seeds each
  Two rows, read independently: the effect of the loss (transfers, hurts, else Inconclusive) and the interaction with
  the maps (workspace matters, closes the support cost, else Inconclusive)
  Gate (every row)         per new network, the mean over cascades 1-5 of the probe's pooled raw PSNR exceeds its
                            same-seed control's by >= 3 dB
  Invalid run               not 40 epochs, pooled SSIM < 0.80, or pooled SSIM more than 0.01 below the same-seed control
Probe summary (results/cascade_summary.csv): per arm, cascade and protocol (and pooled), means of the probe's PSNR
readouts and the kept-region brightness gain, medians of the energy ratios (skewed), and the share of slices scoring
below the zero-filled input (cascade 0). By scanner stratum (manifest model and field, >= 30 slices): the gains and the
interaction per protocol and stratum. Masks: smooth-band correlation of the learned p maps (parked masks.py), within an
arm between seeds and between arms at the same seed, and ring shares of p.

    python reports/sense_mask__cascade_supervision_r8/analysis/compare.py
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd
import torch

from common import (ARMS, EXP_DIR, GROUPS, MAPS, NEW_ARMS, PARKED_ANALYSIS, PROTOCOLS, RESULTS, SEEDS, arm, run_dir,
                    slices, strata, summary)

sys.path.insert(0, str(PARKED_ANALYSIS))
from masks import corr, radius, ring_sums, smooth  # noqa: E402

BAR, GATE_DB, SSIM_BAR, SSIM_DROP = 0.05, 3.0, 0.80, 0.01
MIN_STRATUM_SLICES = 30
PROBE = RESULTS / 'cascade_probe'
SUPERVISED = tuple(range(1, 6))
POOLED = 'pooled'
MEAN_READOUTS = ('T_psnr', 'K_psnr', 'T_psnr_fit', 'K_gain')
MEDIAN_READOUTS = ('out_share', 'out_vs_input', 'rim_share', 'rim_vs_input')


def nmse_db(frame):
    return float(10 * np.log10(frame.trainer_sse.sum() / frame.trainer_energy.sum()))


def protocol_table(scores, conditions):
    rows = []
    for name, frame in scores.items():
        for protocol in (POOLED, *PROTOCOLS):
            chosen = frame if protocol == POOLED else frame[conditions == protocol]
            rows.append({'protocol': protocol, 'group': name.rsplit('_s', 1)[0], 'seed': int(name.rsplit('_s', 1)[1]),
                         'slices': len(chosen), 'psnr_trainer': float(chosen.trainer_psnr.mean()),
                         'ssim_trainer': float(chosen.trainer_ssim.mean()), 'nmse_db_trainer': nmse_db(chosen)})
    return pd.DataFrame(rows).set_index(['protocol', 'group', 'seed']).sort_index()


def contrast_values(value):
    """value(group, seed) -> dB; returns per-seed gains, interaction and support costs."""
    gain = {maps: {seed: value(f'{maps}_cascade', seed) - value(f'{maps}_region', seed) for seed in SEEDS} for maps in MAPS}
    return {
        'gain_null': gain['null'], 'gain_outline': gain['outline'],
        'interaction': {seed: gain['outline'][seed] - gain['null'][seed] for seed in SEEDS},
        'support_cost_region': {seed: value('outline_region', seed) - value('null_region', seed) for seed in SEEDS},
        'support_cost_cascade': {seed: value('outline_cascade', seed) - value('null_cascade', seed) for seed in SEEDS}}


def with_means(values):
    return {name: {'per_seed': per_seed, 'mean': float(np.mean(list(per_seed.values()))),
                   'min': float(min(per_seed.values())), 'max': float(max(per_seed.values()))}
            for name, per_seed in values.items()}


def contrasts(table):
    out = {}
    for protocol in (POOLED, *PROTOCOLS):
        out[protocol] = {}
        for readout in ('psnr_trainer', 'ssim_trainer', 'nmse_db_trainer'):
            out[protocol][readout] = with_means(contrast_values(
                lambda group, seed: float(table.loc[(protocol, group, seed), readout])))
        out[protocol]['arm_means'] = {group: {readout: float(table.loc[(protocol, group)][readout].mean())
                                              for readout in ('psnr_trainer', 'ssim_trainer', 'nmse_db_trainer')}
                                      for group in GROUPS}
        null = table.loc[(protocol, 'null_region')].psnr_trainer
        out[protocol]['null_region_seed_spread_db'] = float(null.max() - null.min())
    return out


def load_probe():
    frames = []
    for name in ARMS:
        frame = pd.DataFrame(json.loads((PROBE / f'{name}.json').read_text()))
        frames.append(frame.assign(group=name.rsplit('_s', 1)[0], seed=int(name.rsplit('_s', 1)[1])))
    probe = pd.concat(frames, ignore_index=True)
    gates = {name: json.loads((PROBE / f'{name}_gate.json').read_text())['final_vs_forward_max_abs_db'] for name in ARMS}
    return probe, gates


def probe_summary(probe):
    zero_filled = probe[probe.cascade == 0][['arm', 'key', 'T_psnr']].rename(columns={'T_psnr': 'input_psnr'})
    probe = probe.merge(zero_filled, on=['arm', 'key'], validate='many_to_one')
    probe['below_input'] = probe.T_psnr < probe.input_psnr
    rows = []
    for protocol in (POOLED, *PROTOCOLS):
        chosen = probe if protocol == POOLED else probe[probe.protocol == protocol]
        grouped = chosen.groupby(['arm', 'group', 'seed', 'cascade'])
        table = pd.concat([grouped[list(MEAN_READOUTS)].mean(), grouped[list(MEDIAN_READOUTS)].median(),
                           grouped.below_input.mean().rename('share_below_input'), grouped.size().rename('slices')],
                          axis=1).reset_index()
        rows.append(table.assign(protocol=protocol))
    return pd.concat(rows, ignore_index=True)


def gate_values(summary_table):
    pooled = summary_table[(summary_table.protocol == POOLED) & summary_table.cascade.isin(SUPERVISED)]
    level = pooled.groupby('arm').T_psnr.mean()
    fitted = pooled.groupby('arm').T_psnr_fit.mean()
    out = {}
    for name in NEW_ARMS:
        control = name.replace('_cascade_', '_region_')
        out[name] = {'control': control, 'mean_c1_5_psnr_db': float(level[name]), 'control_mean_c1_5_psnr_db': float(level[control]),
                     'difference_db': float(level[name] - level[control]),
                     'fitted_difference_db': float(fitted[name] - fitted[control]),
                     'met': bool(level[name] - level[control] >= GATE_DB)}
    return out


def criteria(summaries, gates, final_gate):
    pooled = lambda group, seed: float(summaries[arm(group, seed)]['PSNR_Masked'])  # noqa: E731
    values = contrast_values(pooled)
    every = lambda per_seed, test: all(test(v) for v in per_seed.values())  # noqa: E731
    gate_met = all(g['met'] for g in gates.values())
    rows = {
        'Stabilisation transfers': every(values['gain_null'], lambda v: v >= BAR) and every(values['gain_outline'], lambda v: v >= BAR),
        'Workspace matters': every(values['interaction'], lambda v: v <= -BAR),
        'Stabilisation closes the support cost': (every(values['interaction'], lambda v: v >= BAR)
                                                  and np.mean(list(values['support_cost_cascade'].values())) >= -BAR),
        'Deep supervision hurts (GLEAM holds)': (every(values['gain_null'], lambda v: v <= -BAR)
                                                 and every(values['gain_outline'], lambda v: v <= -BAR))}

    epochs = {name: s['epoch'] for name, s in summaries.items()}
    ssim = {name: float(s['SSIM_Masked']) for name, s in summaries.items()}
    ssim_drop = {name: ssim[name] - ssim[name.replace('_cascade_', '_region_')] for name in NEW_ARMS}
    invalid = sorted(name for name in ARMS if epochs[name] != 40 or ssim[name] < SSIM_BAR
                     or (name in ssim_drop and ssim_drop[name] < -SSIM_DROP))
    validity = {'epochs': epochs, 'pooled_ssim_masked': ssim, 'ssim_minus_control': ssim_drop, 'invalid_runs': invalid,
                'final_decode_vs_forward_max_abs_db': final_gate,
                'sampled_fraction': {name: [s['sampled_fraction_min'], s['sampled_fraction_max']] for name, s in summaries.items()},
                'eval_mask_deterministic': {name: s['eval_mask_deterministic'] for name, s in summaries.items()}}
    outcome = {row: ('invalid runs' if invalid else 'loss did not take effect' if not gate_met else 'met' if met else 'not met')
               for row, met in rows.items()}
    read_together = {'effect of the loss': ('Stabilisation transfers', 'Deep supervision hurts (GLEAM holds)'),
                     'interaction with the maps': ('Workspace matters', 'Stabilisation closes the support cost')}
    row_outcomes = {}
    for row, members in read_together.items():
        met = [name for name in members if outcome[name] == 'met']
        blocked = {outcome[name] for name in members} - {'met', 'not met'}
        row_outcomes[row] = blocked.pop() if blocked else met[0] if met else 'Inconclusive'
    return {'pooled_psnr_db': {arm(group, seed): pooled(group, seed) for group in GROUPS for seed in SEEDS},
            'contrasts_db': with_means(values), 'rows_met': rows, 'outcome': outcome, 'row_outcomes': row_outcomes,
            'gate': {'bar_db': GATE_DB, 'met_all': gate_met, 'per_network': gates},
            'support_cost_cascade_mean_db': float(np.mean(list(values['support_cost_cascade'].values()))),
            'validity': validity}


def scanner_table(scores, conditions, stratum):
    rows = []
    reference = scores[arm('null_region', SEEDS[0])]
    for protocol in PROTOCOLS:
        members = stratum[conditions == protocol]
        for name, index in members.groupby(members).groups.items():
            if len(index) < MIN_STRATUM_SLICES:
                continue
            values = contrast_values(lambda group, seed: float(scores[arm(group, seed)].loc[index].trainer_psnr.mean()))
            row = {'protocol': protocol, 'stratum': name, 'slices': len(index), 'volumes': int(reference.loc[index].fname.nunique()),
                   'null_region_psnr': float(np.mean([scores[arm('null_region', s)].loc[index].trainer_psnr.mean() for s in SEEDS]))}
            for contrast, per_seed in values.items():
                row[contrast] = float(np.mean(list(per_seed.values())))
                row[f'{contrast}_min'], row[f'{contrast}_max'] = float(min(per_seed.values())), float(max(per_seed.values()))
            rows.append(row)
    return pd.DataFrame(rows)


def probability(name):
    checkpoint = torch.load(run_dir(name) / 'last_model.pt', map_location='cpu', weights_only=False)
    logits = checkpoint['model']['sampler.mask_net.mask']
    assert logits.shape[0] == 1, logits.shape
    return torch.sigmoid(checkpoint['options'].slope * logits[0, ..., 0].double()).numpy()


def mask_readouts():
    maps = {name: probability(name) for name in ARMS}
    shape = next(iter(maps.values())).shape
    region = np.ones(shape, bool)
    region[shape[0] // 2 - 5:shape[0] // 2 + 5, shape[1] // 2 - 5:shape[1] // 2 + 5] = False
    smoothed = {name: smooth(p, region) for name, p in maps.items()}
    pair_corr = lambda a, b: corr(smoothed[a], smoothed[b], region)  # noqa: E731
    within = {group: {f'{s}|{t}': pair_corr(arm(group, s), arm(group, t)) for s, t in itertools.combinations(SEEDS, 2)}
              for group in GROUPS}
    pairs = [(f'{maps}_cascade', f'{maps}_region') for maps in MAPS] + [(f'outline_{loss}', f'null_{loss}')
                                                                       for loss in ('region', 'cascade')]
    same_seed = {seed: {f'{a}|{b}': pair_corr(arm(a, seed), arm(b, seed)) for a, b in pairs} for seed in SEEDS}
    r = radius(shape)
    rings = {}
    for name, p in maps.items():
        inside = np.where(region, p, 0)
        rings[name] = {ring: value / inside.sum() for ring, value in ring_sums(inside, r).items()}
    (EXP_DIR / 'scores').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EXP_DIR / 'scores' / 'probability_maps.npz', **{name: p.astype(np.float32) for name, p in maps.items()})
    return {'within_arm_between_seed_smooth_corr': within,
            'control_between_seed_floor': float(min(v for g in ('null_region', 'outline_region') for v in within[g].values())),
            'same_seed_smooth_corr': same_seed, 'ring_shares_of_p': rings}


def main():
    scores = {name: slices(name) for name in ARMS}
    summaries = {name: summary(name) for name in ARMS}
    index = scores[ARMS[0]].index
    for name, frame in scores.items():
        assert frame.index.equals(index), name
        assert abs(frame.trainer_psnr.mean() - summaries[name]['PSNR_Masked']) < 1e-4, name
    conditions = scores[ARMS[0]].condition
    stratum = strata(scores[ARMS[0]].fname)

    probe, final_gate = load_probe()
    assert set(probe.key) == set(index), 'probe slices differ from the scorer'
    probe_table = probe_summary(probe)
    gates = gate_values(probe_table)

    table = protocol_table(scores, conditions)
    result = criteria(summaries, gates, final_gate)
    contrast = contrasts(table)
    scanners = scanner_table(scores, conditions, stratum)
    masks = mask_readouts()

    table.reset_index().to_csv(RESULTS / 'protocol_table.csv', index=False)
    probe_table.to_csv(RESULTS / 'cascade_summary.csv', index=False)
    scanners.to_csv(RESULTS / 'scanners.csv', index=False)
    for name, value in (('criteria', result), ('contrasts', contrast), ('masks', masks)):
        (RESULTS / f'{name}.json').write_text(json.dumps(value, indent=1, default=float) + '\n')

    pd.set_option('display.width', 250)
    print(json.dumps({k: v for k, v in result.items() if k not in ('validity', 'gate')}, indent=1))
    print(json.dumps(result['gate'], indent=1))
    print(json.dumps({k: result['validity'][k] for k in ('invalid_runs', 'pooled_ssim_masked', 'ssim_minus_control',
                                                         'final_decode_vs_forward_max_abs_db')}, indent=1))
    print(table.round(3).to_string())
    for protocol in (POOLED, *PROTOCOLS):
        print(protocol, {k: round(v['mean'], 3) for k, v in contrast[protocol]['psnr_trainer'].items()},
              'null spread', round(contrast[protocol]['null_region_seed_spread_db'], 3))
    pooled = probe_table[probe_table.protocol == POOLED].groupby(['group', 'cascade'])[
        ['T_psnr', 'T_psnr_fit', 'K_gain', 'share_below_input', 'out_vs_input', 'rim_vs_input', 'rim_share']].mean()
    print(pooled.round(3).to_string())
    print(scanners.round(3).to_string())
    print(json.dumps(masks['same_seed_smooth_corr'], indent=1), 'control floor', round(masks['control_between_seed_floor'], 4))
    print(json.dumps(masks['within_arm_between_seed_smooth_corr'], indent=1))


if __name__ == '__main__':
    main()
