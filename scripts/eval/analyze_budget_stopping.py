"""Stopping rules on the nested budget ladder (score_budget_ladder.py), against the frozen criteria of
reports/adaptivity_levers__variable_budget_stopping/proposal.md.

A slice is good enough at a step when its SSIM is within SSIM_MARGIN of its own SSIM at the last step (25% of k-space).
A policy picks one step per slice; its cost is the mean budget it uses, its rate the share of slices good enough there.
  fixed    one budget for every slice: the smallest that makes at least TARGET_RATE of the slices good enough
  snr      a budget per image-SNR tertile, SNR read at the first step: the cheapest of all 16^3 budget triples
  residual stop at the first step where a hold-out readout is at or below a threshold (`level`), or fell by no more than a
           threshold over the last 2 steps (`plateau`). Readouts, h = hold-out energy missed, 4 splits averaged:
             vs_first             h over its own first step
             minus_/over_held     h minus / over the energy missed when the 10x10 centre's own samples are held out
             minus_/over_fitted   h minus / over the energy the reconstruction misses of the centre samples it was given
  oracle   the first good-enough step
snr and residual are set to the cheapest option whose rate on the fitting scans is at least the fixed budget's rate there,
not TARGET_RATE: the 1.25-point grid makes the fixed budget overshoot its target, and policies are compared at one rate.

`val` fits everything on the val scans, leaving one scan out for the reported numbers, checks criteria 1 and 2, and picks
one residual rule for all seeds: the cheapest (leave-one-scan-out, mean over seeds) whose rate is at most RATE_TOLERANCE
below the fixed budget's. It writes frozen_policies.json: the rule, and each seed's settings fitted on all val scans.
`test` applies that file unchanged and checks criterion 3.

    python scripts/eval/analyze_budget_stopping.py val --scores <folder> --arms L_range_s42 L_range_s43 L_range_s44 \
        --controls L_blue_s42 L_blue_s43 L_blue_s44 --out <folder>
    python scripts/eval/analyze_budget_stopping.py test --scores <folder> --arms ... --out <folder>
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from activemri.utils.multistep import cluster_bootstrap

REPO = Path(__file__).resolve().parents[2]
STRATA = REPO / 'configs/datasets/fastmri_local_v1/flair_strata.csv'
SSIM_MARGIN, ABSOLUTE_SSIM = 0.01, 0.90
TARGET_RATE, RATE_TOLERANCE = 0.90, 0.02
PLATEAU_STEPS = 2
THRESHOLD_GRID = 400
R8_STEP, R4_STEP = 5, 15
MAX_R8_COST_DB, MIN_ORACLE_SAVING, MIN_RULE_SAVING = 0.15, 2.0, 1.0
FORMS = ('level', 'plateau')


def load_ladder(scores, name, split):
    with np.load(scores / f'{name}__{split}.npz', allow_pickle=False) as stored:
        ladder = {key: stored[key] for key in stored.files}
    strata = pd.read_csv(STRATA).set_index('file').loc[ladder['volume']]
    ladder['stratum'] = (strata.model + ' ' + strata.field).to_numpy(dtype=str)
    return ladder


def readouts(ladder):
    """{name: [slices, steps]}, each falling as the prediction of held-out samples improves."""
    missed = ladder['outer_error'].mean(2) / ladder['outer_energy'].mean(2)
    centre_energy = ladder['centre_energy'].mean(1, keepdims=True)
    held = ladder['centre_error'].mean(1, keepdims=True) / centre_energy
    fitted = ladder['centre_fit_error'] / centre_energy
    return {'vs_first': missed / missed[:, :1], 'minus_held': missed - held, 'over_held': missed / held,
            'minus_fitted': missed - fitted, 'over_fitted': missed / fitted}


def first_true(condition):
    """Index of the first True along the last axis, or the last index if there is none."""
    return np.where(condition.any(-1), condition.argmax(-1), condition.shape[-1] - 1)


def statistic(readout, form):
    """What a residual rule compares with its threshold: the readout, or its fall over PLATEAU_STEPS steps."""
    if form == 'level':
        return readout
    fall = np.full_like(readout, np.inf)
    fall[:, PLATEAU_STEPS:] = readout[:, :-PLATEAU_STEPS] - readout[:, PLATEAU_STEPS:]
    return fall


def threshold_grid(values):
    """Quantiles of the statistic, and -inf: never stop early, so every rule can reach any rate."""
    return np.append(-np.inf, np.unique(np.quantile(values[np.isfinite(values)], np.linspace(0, 1, THRESHOLD_GRID))))


def picked(good, stops):
    return np.take_along_axis(good, stops[..., None], axis=-1)[..., 0]


def fit_fixed(good, target=TARGET_RATE):
    """(step, its rate on these slices); the last step if no budget reaches the target."""
    step = int(first_true(good.mean(0) >= target))
    return step, float(good[:, step].mean())


def cheapest(rates, costs, target):
    """Index of the lowest cost among options whose rate reaches `target`, or of the highest rate if none does."""
    enough = rates >= target - 1e-12
    return int(np.where(enough, costs, np.inf).argmin()) if enough.any() else int(rates.argmax())


def snr_tertile(snr, edges):
    return np.digitize(snr, edges)


def fit_snr(snr, good, budgets, target):
    """(tertile edges in dB, step per tertile)."""
    edges = np.quantile(snr, [1 / 3, 2 / 3])
    tertile = snr_tertile(snr, edges)
    hits = np.stack([good[tertile == t].sum(0) for t in range(3)])
    sizes = np.bincount(tertile, minlength=3)
    triples = np.array(list(itertools.product(range(len(budgets)), repeat=3)))
    rates = hits[np.arange(3), triples].sum(1) / len(snr)
    costs = (budgets[triples] * sizes).sum(1) / len(snr)
    return edges, triples[cheapest(rates, costs, target)]


def fit_threshold(values, good, budgets, target, grid):
    stops = first_true(values[None] <= grid[:, None, None])
    rates = np.stack([picked(good, s).mean() for s in stops])
    return float(grid[cheapest(rates, budgets[stops].mean(1), target)])


def residual_rules(ladder):
    """{(readout, form): the statistic compared with a threshold}."""
    return {(name, form): statistic(values, form) for name, values in readouts(ladder).items() for form in FORMS}


def leave_one_scan_out(ladder, good, rules):
    """{policy: step per slice}, every slice's policy fitted on the other scans."""
    budgets, snr, volumes = ladder['budgets'], ladder['image_snr_db'][:, 0], ladder['volume']
    names, position = np.unique(volumes, return_inverse=True)
    scans = np.arange(len(names))
    size = np.bincount(position)

    def others(per_slice):
        """[options, scans]: the mean of `per_slice` [options, slices] over every other scan's slices."""
        by_scan = np.stack([np.bincount(position, weights=row, minlength=len(names)) for row in per_slice])
        return (by_scan.sum(1, keepdims=True) - by_scan) / (size.sum() - size)

    stops = {'fixed': np.zeros(len(volumes), int), 'snr': np.zeros(len(volumes), int)}
    targets = np.zeros(len(names))
    for scan in scans:
        inside = position == scan
        step, targets[scan] = fit_fixed(good[~inside])
        stops['fixed'][inside] = step
        edges, steps = fit_snr(snr[~inside], good[~inside], budgets, targets[scan])
        stops['snr'][inside] = steps[snr_tertile(snr[inside], edges)]
    for rule, values in rules.items():
        options = first_true(values[None] <= threshold_grid(values)[:, None, None])
        rates = others(np.stack([picked(good, s) for s in options]).astype(float))
        costs = others(budgets[options])
        best = np.array([cheapest(rates[:, scan], costs[:, scan], targets[scan]) for scan in scans])
        stops[rule] = options[best[position], np.arange(len(volumes))]
    stops['oracle'] = first_true(good)
    return stops


def policy_table(ladder, good, stops):
    """One row per policy and group (all slices, each scanner stratum): rate, cost, SSIM lost, and the whole-scan cost
    (a 2D multi-slice scan runs until its last slice stops)."""
    budgets = 100 * ladder['budgets']
    rows = []
    for policy, steps in stops.items():
        for group in ('all', *np.unique(ladder['stratum'])):
            inside = np.ones(len(steps), bool) if group == 'all' else ladder['stratum'] == group
            last = pd.Series(steps[inside]).groupby(ladder['volume'][inside]).max().to_numpy()
            shortfall = (ladder['ssim'][:, -1] - picked(ladder['ssim'], steps))[inside]
            rows.append({'policy': label(policy), 'group': group, 'slices': int(inside.sum()), 'scans': len(last),
                         'good_enough_pct': 100 * picked(good, steps)[inside].mean(),
                         'mean_budget_pct': budgets[steps][inside].mean(), 'whole_scan_budget_pct': budgets[last].mean(),
                         'mean_ssim_lost': shortfall.mean(), 'worst_ssim_lost': shortfall.max()})
    return pd.DataFrame(rows)


def label(policy):
    return policy if isinstance(policy, str) else ':'.join(policy)


def saving(ladder, comparator, steps):
    """Mean budget points (% of k-space) `steps` saves against `comparator`, with a scan-level bootstrap 95% CI."""
    budgets = 100 * ladder['budgets']
    return cluster_bootstrap(budgets[comparator] - budgets[steps], ladder['volume'], ladder['stratum'])


def quality_curve(ladder):
    return {'psnr_db': ladder['psnr'].mean(0).tolist(), 'ssim': ladder['ssim'].mean(0).tolist()}


def criterion_1(ladders, controls):
    """`L_range` costs at most MAX_R8_COST_DB at R=8 (mean over seeds), and its mean PSNR rises at every step to R=4."""
    differences = {}
    for (name, ladder), (control_name, control) in zip(ladders.items(), controls.items()):
        if not np.array_equal(ladder['dataset_index'], control['dataset_index']):
            raise ValueError(f'{name} and {control_name} were scored on different slices')
        differences[f'{name}-{control_name}'] = float((ladder['psnr'] - control['psnr'])[:, R8_STEP].mean())
    smallest_rise = {name: float(np.diff(ladder['psnr'].mean(0)).min()) for name, ladder in ladders.items()}
    mean = float(np.mean(list(differences.values())))
    return {'r8_psnr_difference_db': differences, 'r8_mean_difference_db': mean,
            'smallest_step_to_step_psnr_rise_db': smallest_rise,
            'met': bool(mean >= -MAX_R8_COST_DB and min(smallest_rise.values()) > 0)}


def good_enough(ladder):
    return ladder['ssim'] >= ladder['ssim'][:, -1:] - SSIM_MARGIN


def subset(ladder, keep):
    return {key: value if key == 'budgets' else value[keep] for key, value in ladder.items()}


def choose_rule(tables):
    """The cheapest residual rule (mean over seeds) whose rate is within RATE_TOLERANCE of the fixed budget's."""
    pooled = pd.concat([table[table.group == 'all'] for table in tables.values()]).groupby('policy')[
        ['good_enough_pct', 'mean_budget_pct']].mean()
    residual = pooled[pooled.index.str.contains(':')]
    enough = residual[residual.good_enough_pct >= pooled.good_enough_pct['fixed'] - 100 * RATE_TOLERANCE]
    chosen = enough.mean_budget_pct.idxmin() if len(enough) else residual.good_enough_pct.idxmax()
    return tuple(chosen.split(':')), pooled


def run_val(args):
    ladders = {name: load_ladder(args.scores, name, 'val') for name in args.arms}
    controls = {name: load_ladder(args.scores, name, 'val') for name in args.controls}
    tables, secondary, oracle_saving = {}, {}, {}
    for name, ladder in ladders.items():
        good = good_enough(ladder)
        stops = leave_one_scan_out(ladder, good, residual_rules(ladder))
        tables[name] = policy_table(ladder, good, stops)
        step, _ = fit_fixed(good)
        oracle_saving[name] = saving(ladder, np.full(len(good), step), stops['oracle'])
        reaches = (ladder['ssim'] >= ABSOLUTE_SSIM).any(1)
        reachable = subset(ladder, reaches)
        absolute = reachable['ssim'] >= ABSOLUTE_SSIM
        secondary[name] = policy_table(reachable, absolute, leave_one_scan_out(reachable, absolute,
                                                                              residual_rules(reachable)))
        secondary[name]['reachable_pct'] = 100 * reaches.mean()
    rule, pooled = choose_rule(tables)
    policies = {'rule': rule, 'seeds': {}}
    for name, ladder in ladders.items():
        good, budgets = good_enough(ladder), ladder['budgets']
        step, target = fit_fixed(good)
        edges, steps = fit_snr(ladder['image_snr_db'][:, 0], good, budgets, target)
        values = residual_rules(ladder)[rule]
        policies['seeds'][name] = {
            'fixed_step': step, 'fixed_budget_pct': 100 * float(budgets[step]), 'fixed_rate_on_val': target,
            'snr_edges_db': edges.tolist(), 'snr_steps': steps.tolist(),
            'threshold': fit_threshold(values, good, budgets, target, threshold_grid(values))}
    mean_oracle = float(np.mean([s['mean'] for s in oracle_saving.values()]))
    checks = {'criterion_1': criterion_1(ladders, controls) if controls else None,
              'criterion_2': {'oracle_saving_points': oracle_saving, 'mean_over_seeds': mean_oracle,
                              'met': mean_oracle >= MIN_ORACLE_SAVING},
              'quality': {name: quality_curve(ladder) for name, ladder in {**ladders, **controls}.items()}}
    write(args.out, 'val', tables, secondary, checks)
    (args.out / 'frozen_policies.json').write_text(json.dumps(policies, indent=2) + '\n')
    print(pooled.round(2).to_string())
    print(json.dumps({key: checks[key] for key in ('criterion_1', 'criterion_2')}, indent=2))
    print('frozen:', json.dumps(policies, indent=2))


def frozen_stops(ladder, good, rule, settings):
    snr = ladder['image_snr_db'][:, 0]
    return {'fixed': np.full(len(good), settings['fixed_step']),
            'snr': np.array(settings['snr_steps'])[snr_tertile(snr, settings['snr_edges_db'])],
            rule: first_true(residual_rules(ladder)[rule] <= settings['threshold']), 'oracle': first_true(good)}


def run_test(args):
    policies = json.loads((args.out / 'frozen_policies.json').read_text())
    rule = tuple(policies['rule'])
    tables, seeds = {}, {}
    for name in args.arms:
        ladder = load_ladder(args.scores, name, 'test')
        good = good_enough(ladder)
        stops = frozen_stops(ladder, good, rule, policies['seeds'][name])
        tables[name] = policy_table(ladder, good, stops)
        rate = {policy: 100 * float(picked(good, steps).mean()) for policy, steps in stops.items()}
        seeds[name] = {}
        for comparator in ('fixed', 'snr'):
            gain = saving(ladder, stops[comparator], stops[rule])
            seeds[name][comparator] = {
                'saving_points': gain, 'rate_difference_points': rate[rule] - rate[comparator],
                'met': bool(gain['mean'] >= MIN_RULE_SAVING and gain['ci95'][0] > 0
                            and rate[rule] - rate[comparator] >= -100 * RATE_TOLERANCE)}
    met = all(check['met'] for seed in seeds.values() for check in seed.values())
    checks = {'criterion_3': {'rule': rule, 'seeds': seeds, 'met': met}}
    write(args.out, 'test', tables, {}, checks)
    print(pd.concat(tables, names=['arm']).query("group == 'all'").round(2).to_string())
    print(json.dumps(checks, indent=2))


def write(out, split, tables, secondary, checks):
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, names=['arm']).reset_index(level=0).to_csv(out / f'policies_{split}.csv', index=False)
    if secondary:
        pd.concat(secondary, names=['arm']).reset_index(level=0).to_csv(out / f'policies_{split}_ssim090.csv', index=False)
    (out / f'criteria_{split}.json').write_text(json.dumps(checks, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('val', 'test'))
    parser.add_argument('--scores', type=Path, required=True, help='folder of <arm>__<split>.npz ladders')
    parser.add_argument('--arms', nargs='+', required=True, help='the variable-budget runs, one per seed')
    parser.add_argument('--controls', nargs='*', default=[], help='their same-seed R=8 controls, in the same order')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.controls and len(args.controls) != len(args.arms):
        parser.error('--controls needs one run per arm')
    {'val': run_val, 'test': run_test}[args.stage](args)


if __name__ == '__main__':
    main()
