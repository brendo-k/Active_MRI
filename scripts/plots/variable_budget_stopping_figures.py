"""Curves, policy comparison and per-scan breakdown for reports/adaptivity_levers__variable_budget_stopping.

Reads the ladders (score_budget_ladder.py), the policy tables (analyze_budget_stopping.py) and the training logs. Writes
  figures/training_curves.png     training loss and trainer validation PSNR per epoch
  figures/quality_vs_budget.png   mean PSNR and SSIM of every model along the budget ladder
  figures/policies_<split>.png    k-space used by each stopping policy, per slice and per whole scan
  figures/needed_budget_<split>.png  the budget every slice needs, scan by scan
  exploratory_<split>.json        numbers behind the breakdown; none of them is a frozen criterion
A split is skipped until its ladders and policy table exist.

    python scripts/plots/variable_budget_stopping_figures.py --ladders <folder> --runs <folder> --control-runs <folder> \
        --results reports/<topic>/results --figures reports/<topic>/figures
"""
import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import _path  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from analyze_budget_stopping import (R4_STEP, R8_STEP, first_true, fit_fixed, fit_snr, frozen_stops,  # noqa: E402
                                     good_enough, load_ladder, picked, readouts, saving, snr_tertile, subset)

SEEDS = (42, 43, 44)
RANGE, CONTROL, R4 = 'L_range', 'L_blue', 'L_R4'
COLORS = {CONTROL: '#257de0', RANGE: '#f47230', R4: '#00b894'}
LABELS = {CONTROL: 'trained at R=8 only (L_blue, 3 seeds)', RANGE: 'trained at random R 4-16 (L_range, 3 seeds)',
          R4: 'trained at R=4 only (L_R4, 1 seed)'}
INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
HOLD_OUT, REFERENCE = '#257de0', '#8a8a8a'
SCAN_SHARE = 0.90
END_SLICES = 3
READOUTS = {'vs_first': 'relative to first step', 'minus_held': 'minus held-out centre', 'over_held': 'over held-out centre',
            'minus_fitted': 'minus fitted centre', 'over_fitted': 'over fitted centre'}
POLICIES = {'oracle': 'perfect rule (sees the reference)', 'fixed': 'one fixed budget', 'snr': 'lookup from image SNR'}
EPOCH = re.compile(r'Epoch = \[\s*(\d+)/\s*\d+\] TrainLoss = ([\d.eE+-]+)')
VALIDATION = re.compile(r'\[brain\].* PSNR=([\d.]+)')


def style(ax, xlabel, ylabel=None):
    ax.set_xlabel(xlabel, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(colors=MUTED)


def training_log(run):
    """(epochs, training loss, trainer validation PSNR in dB; NaN at epochs without one)."""
    epochs, losses, psnrs, latest = [], [], [], np.nan
    for line in (run / 'train_sequential.log').read_text().splitlines():
        if found := VALIDATION.search(line):
            latest = float(found[1])
        elif found := EPOCH.search(line):
            epochs.append(int(found[1]))
            losses.append(float(found[2]))
            psnrs.append(latest)
            latest = np.nan
    return np.array(epochs), np.array(losses), np.array(psnrs)


def model_runs(args):
    """(arm, run folder) of every model in the report."""
    return [(CONTROL, args.control_runs / f'{CONTROL}_s{s}') for s in SEEDS] + \
           [(RANGE, args.runs / f'{RANGE}_s{s}') for s in SEEDS] + [(R4, args.runs / f'{R4}_s42')]


def legend_below(fig, axes, columns):
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncols=columns, frameon=False, fontsize=9)


def plot_training(args):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    seen = set()
    for arm, run in model_runs(args):
        epochs, losses, psnrs = training_log(run)
        label = None if arm in seen else LABELS[arm]
        seen.add(arm)
        axes[0].plot(epochs, losses, color=COLORS[arm], linewidth=1.3, alpha=0.85, label=label)
        scored = np.isfinite(psnrs)
        axes[1].plot(epochs[scored], psnrs[scored], color=COLORS[arm], linewidth=1.3, alpha=0.85)
    axes[0].set_yscale('log')
    style(axes[0], 'epoch', 'training loss (L1, log scale)')
    style(axes[1], 'epoch', 'trainer validation PSNR (dB)')
    axes[0].set_title('Training loss (each arm at its own R)', loc='left', fontsize=10)
    axes[1].set_title('Validation PSNR at R=8 (L_R4: at R=4)', loc='left', fontsize=10)
    legend_below(fig, axes, 3)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(args.figures / 'training_curves.png', dpi=150)
    plt.close(fig)


def plot_quality(args):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    seen = set()
    for arm, run in model_runs(args):
        with np.load(args.ladders / f'{run.name}__val.npz') as ladder:
            budgets, curves = 100 * ladder['budgets'], (ladder['psnr'].mean(0), ladder['ssim'].mean(0))
        label = None if arm in seen else LABELS[arm]
        seen.add(arm)
        for ax, curve in zip(axes, curves):
            ax.plot(budgets, curve, color=COLORS[arm], linewidth=1.8, label=label)
    for ax, name in zip(axes, ('mean PSNR (dB)', 'mean SSIM (0-1)')):
        style(ax, 'k-space acquired (%)', name)
        for step, text in ((R8_STEP, 'R=8'), (R4_STEP, 'R=4')):
            ax.axvline(budgets[step], color=MUTED, linewidth=0.8, linestyle=':')
            ax.text(budgets[step] - 0.2, ax.get_ylim()[0], text, color=MUTED, fontsize=8, ha='right', va='bottom')
    legend_below(fig, axes, 3)
    fig.suptitle('Quality along the budget ladder, 605 validation slices', x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(args.figures / 'quality_vs_budget.png', dpi=150)
    plt.close(fig)


def policy_name(policy):
    if policy in POLICIES:
        return POLICIES[policy]
    readout, form = policy.split(':')
    return f'hold-out {READOUTS[readout]}, {form}'


def plot_policies(args, split):
    table = pd.read_csv(args.results / f'policies_{split}.csv').query("group == 'all'")
    means = table.groupby('policy')[['mean_budget_pct', 'whole_scan_budget_pct', 'good_enough_pct']].mean()
    order = means.mean_budget_pct.sort_values(ascending=False).index
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 1.6 + 0.36 * len(order)), sharey=True)
    for ax, column, title in ((axes[0], 'mean_budget_pct', 'Each slice stops on its own'),
                              (axes[1], 'whole_scan_budget_pct', 'A scan runs until its last slice stops')):
        ax.axvline(means[column]['fixed'], color=MUTED, linewidth=1, linestyle=':')
        for row, policy in enumerate(order):
            color = REFERENCE if policy in POLICIES else HOLD_OUT
            ax.scatter(table[table.policy == policy][column], [row] * len(SEEDS), s=26, color=color, alpha=0.45, linewidth=0)
            ax.scatter(means[column][policy], row, s=70, color=color, edgecolor='white', linewidth=1.2, zorder=3)
        ax.set_title(title, loc='left', fontsize=10)
        style(ax, 'mean k-space used (%)')
    axes[0].set_yticks(range(len(order)), [f'{policy_name(p)}  ({means.good_enough_pct[p]:.0f}% good)' for p in order],
                       color=INK)
    fig.suptitle(f'K-space each stopping policy uses, {split} scans. Large dot: mean of 3 seeds. Blue: hold-out rules. '
                 'Dotted: fixed budget.', x=0.01, ha='left', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.figures / f'policies_{split}.png', dpi=150)
    plt.close(fig)


def needed_budget(ladder):
    """[slices]: the smallest budget (% of k-space) at which each slice is good enough."""
    return 100 * ladder['budgets'][first_true(good_enough(ladder))]


def plot_needed(args, split, ladders):
    ladder = next(iter(ladders.values()))
    needed = np.mean([needed_budget(l) for l in ladders.values()], axis=0)
    slices = pd.DataFrame({'needed': needed, 'volume': ladder['volume'], 'stratum': ladder['stratum']})
    scans = slices.groupby('volume').agg(stratum=('stratum', 'first'), mean=('needed', 'mean'), last=('needed', 'max'))
    scans = scans.sort_values(['stratum', 'mean'])
    position = {volume: x for x, volume in enumerate(scans.index)}
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.scatter(slices.volume.map(position), slices.needed, s=14, color=COLORS[CONTROL], alpha=0.4, linewidth=0,
               label='one slice')
    ax.scatter(range(len(scans)), scans['last'], s=46, color=COLORS[RANGE], edgecolor='white', linewidth=1,
               label='the scan: its last slice')
    policies = json.loads((args.results / 'frozen_policies.json').read_text())
    fixed = policies['seeds'][f'{RANGE}_s{SEEDS[0]}']['fixed_budget_pct']
    ax.axhline(fixed, color=MUTED, linewidth=1, linestyle=':', label=f'the fixed budget, {fixed:g}%')
    starts = scans.reset_index().groupby('stratum').size().cumsum()
    left = 0
    for stratum, right in starts.items():
        ax.axvline(right - 0.5, color=GRID, linewidth=1.2)
        ax.text((left + right - 1) / 2, 26.0, stratum.replace('_', ' ').replace(' ', '\n'), ha='center', va='bottom',
                fontsize=8, color=INK)
        left = right
    style(ax, 'scan, grouped by scanner', 'k-space needed (%)')
    ax.set_xticks([])
    ax.set_xlim(-0.8, len(scans) - 0.2)
    ax.set_ylim(5, 29)
    ax.legend(frameon=False, loc='lower left', ncols=3, fontsize=9)
    ax.set_title(f'K-space each slice needs to be within 0.01 SSIM of its own 25% image ({split} scans, mean of 3 seeds)',
                 loc='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(args.figures / f'needed_budget_{split}.png', dpi=150)
    plt.close(fig)


def scan_level(ladder):
    """The whole scan as the unit: one budget for all its slices, good enough when SCAN_SHARE of them are."""
    good, budgets = good_enough(ladder), 100 * ladder['budgets']
    by_scan = pd.DataFrame(good).groupby(ladder['volume']).mean().to_numpy()
    scans_good = by_scan >= SCAN_SHARE
    fixed = int(first_true(scans_good.mean(0) >= SCAN_SHARE))
    oracle = first_true(scans_good)
    return {'fixed_budget_pct': float(budgets[fixed]), 'fixed_scans_good_pct': 100 * float(scans_good[:, fixed].mean()),
            'oracle_mean_budget_pct': float(budgets[oracle].mean()),
            'oracle_saving_points': float(budgets[fixed] - budgets[oracle].mean())}


def end_slices(ladder):
    """[slices] bool: among the END_SLICES lowest or highest slice positions of its scan."""
    position = pd.Series(ladder['slice_id']).groupby(ladder['volume'])
    return ((position.rank() <= END_SLICES) | (position.rank(ascending=False) <= END_SLICES)).to_numpy()


def without_end_slices(ladder, needed):
    """Do the end slices keep a scan running? Budgets needed inside and outside them, and the whole-scan comparison redone
    on the middle slices alone (its own fixed budget; the scan stops when its last middle slice is good enough)."""
    ends = end_slices(ladder)
    volume = pd.Series(ladder['volume'])
    neediest = pd.Series(needed).groupby(volume).transform('max').to_numpy() == needed
    middle, good = subset(ladder, ~ends), good_enough(ladder)[~ends]
    step, rate = fit_fixed(good)
    return {'end_slices_share_of_all': float(ends.mean()), 'needed_budget_end_slices_pct': float(needed[ends].mean()),
            'needed_budget_middle_slices_pct': float(needed[~ends].mean()),
            'scans_whose_neediest_slice_is_an_end_slice_pct':
                100 * float(pd.Series(neediest & ends).groupby(volume).any().mean()),
            'middle_fixed_budget_pct': 100 * float(ladder['budgets'][step]), 'middle_fixed_rate_pct': 100 * rate,
            'middle_oracle_mean_budget_pct': float(needed[~ends].mean()),
            'middle_oracle_whole_scan_budget_pct': float(pd.Series(needed[~ends]).groupby(middle['volume']).max().mean())}


def lookup(ladder, predictor, first_step):
    """(mean budget %, good-enough %) of the SNR lookup's recipe on another per-slice predictor, leaving one scan out; no
    slice stops before `first_step`, where the predictor is read."""
    good, volumes = good_enough(ladder), ladder['volume']
    steps = np.zeros(len(volumes), int)
    for volume in np.unique(volumes):
        inside = volumes == volume
        target = fit_fixed(good[~inside])[1]
        edges, by_tertile = fit_snr(predictor[~inside], good[~inside], ladder['budgets'], target)
        steps[inside] = by_tertile[snr_tertile(predictor[inside], edges)]
    steps = np.maximum(steps, first_step)
    return {'mean_budget_pct': 100 * float(ladder['budgets'][steps].mean()),
            'good_enough_pct': 100 * float(picked(good, steps).mean())}


def lookups(ladder):
    return {'image_snr_first_step': lookup(ladder, ladder['image_snr_db'][:, 0], 0),
            **{f'{name}_at_r8': lookup(ladder, values[:, R8_STEP], R8_STEP) for name, values in readouts(ladder).items()}}


def exploratory(ladder):
    needed = needed_budget(ladder)
    between = pd.Series(needed).groupby(ladder['volume']).transform('mean').var(ddof=0)
    good = good_enough(ladder)
    fixed = np.full(len(good), fit_fixed(good)[0])
    predictors = {'image_snr_first_step': ladder['image_snr_db'][:, 0],
                  **{f'{name}_at_r8': values[:, R8_STEP] for name, values in readouts(ladder).items()}}
    correlations = {name: float(spearmanr(values, needed)[0]) for name, values in predictors.items()}
    return {'needed_budget_mean_pct': float(needed.mean()), 'needed_budget_sd_points': float(needed.std()),
            'share_of_needed_budget_variance_between_scans': float(between / needed.var()),
            'spearman_with_needed_budget': correlations,
            'oracle_saving_vs_this_split_fixed_points': saving(ladder, fixed, first_true(good)),
            'whole_scan_90pct_of_slices': scan_level(ladder), 'end_slices': without_end_slices(ladder, needed)}


def snr_lookup_against_fixed(ladder, policies, name):
    """What the frozen SNR lookup saves against the frozen fixed budget: per slice, and per scan run to its last slice."""
    good = good_enough(ladder)
    stops = frozen_stops(ladder, good, tuple(policies['rule']), policies['seeds'][name])
    last = pd.Series(stops['snr']).groupby(ladder['volume']).transform('max').to_numpy()
    return {'saving_points': saving(ladder, stops['fixed'], stops['snr']),
            'whole_scan_saving_points': saving(ladder, stops['fixed'], last),
            'rate_difference_points': 100 * float(picked(good, stops['snr']).mean() - picked(good, stops['fixed']).mean())}


def r4_gap(args):
    """L_range minus L_R4 at R=4 on val, dB and SSIM, per L_range seed (one L_R4 seed)."""
    with np.load(args.ladders / f'{R4}_s42__val.npz') as reference:
        quality = {metric: reference[metric][:, R4_STEP] for metric in ('psnr', 'ssim')}
    gaps = {}
    for seed in SEEDS:
        with np.load(args.ladders / f'{RANGE}_s{seed}__val.npz') as ladder:
            gaps[f'{RANGE}_s{seed}'] = {m: float((ladder[m][:, R4_STEP] - quality[m]).mean()) for m in quality}
    return gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ladders', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True, help='L_range and L_R4 run folders')
    parser.add_argument('--control-runs', type=Path, required=True, help='L_blue run folders')
    parser.add_argument('--results', type=Path, required=True, help='policies_<split>.csv; exploratory_<split>.json go here')
    parser.add_argument('--figures', type=Path, required=True)
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    plot_training(args)
    plot_quality(args)
    for split in ('val', 'test'):
        if not (args.results / f'policies_{split}.csv').exists():
            print(f'{split}: no policy table yet, skipped')
            continue
        ladders = {f'{RANGE}_s{s}': load_ladder(args.ladders, f'{RANGE}_s{s}', split) for s in SEEDS}
        plot_policies(args, split)
        plot_needed(args, split, ladders)
        numbers = {'per_seed': {name: exploratory(ladder) for name, ladder in ladders.items()}}
        if split == 'val':
            numbers['l_range_minus_l_r4_at_r4'] = r4_gap(args)
            numbers['one_time_lookup_leave_one_scan_out'] = {name: lookups(ladder) for name, ladder in ladders.items()}
        else:
            policies = json.loads((args.results / 'frozen_policies.json').read_text())
            numbers['snr_lookup_minus_fixed'] = {name: snr_lookup_against_fixed(ladder, policies, name)
                                                 for name, ladder in ladders.items()}
        (args.results / f'exploratory_{split}.json').write_text(json.dumps(numbers, indent=2) + '\n')
        print(split, json.dumps(numbers, indent=2))


if __name__ == '__main__':
    main()
