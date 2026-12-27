"""Figures of the early stop and the three small tables behind them. Reads results/ (analyze_pattern_follows_budget.py early-stop and
swap_masks.py first), both runs' training logs and the control's ladder.

  figures/gain_by_budget.png   PSNR gain at each budget, and how many predictor scans First look puts there
  figures/masks.png            both runs' masks at four budgets
  figures/swap_masks.png       each network with its own and with the other run's masks
  figures/training_curves.png  training loss and the trainer's validation PSNR
  results/scans_per_budget.csv, mask_stats.csv, training_curves.csv

    python reports/adaptivity_levers__pattern_follows_budget/analysis/figures.py
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPORT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPORT.parents[1] / 'scripts' / 'eval'), str(REPORT.parents[1])]

import analyze_pattern_follows_budget as follows  # noqa: E402

RESULTS, FIGURES = REPORT / 'results', REPORT / 'figures'
DATA = Path('/export/scratch/bkadota/adaptivity_levers__pattern_follows_budget')
T2_PLAN = DATA / 't2_plan_4738379'
LOGS = {'T2_range': Path('~/data/seqmri_checkpoints/adaptivity_levers__skyra_t2_first_look_budget/T2_range_s42/train_sequential.log').expanduser(),
        'T2_follow': DATA / 'runs' / 'T2_follow_s42' / 'train_sequential.log'}
NAMES = {'T2_range': 'control: one pattern', 'T2_follow': 'pattern follows the budget'}
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
NEAR_CENTRE_PX = 64
plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white'})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f'{name}.png', dpi=140, bbox_inches='tight')
    plt.close(fig)


def label_right(ax, y, text, colour=INK, x=1.015):
    ax.text(x, y, text, transform=ax.get_yaxis_transform(), va='center', fontsize=8, color=colour)


def scans_per_budget():
    """How many of the 200 predictor scans First look puts at each budget (control of seed 42, one scan left out at a time)."""
    frozen = json.loads((T2_PLAN / 'results' / 'frozen_predictors.json').read_text())
    steps = follows.left_out_budgets(T2_PLAN / 'ladders' / 'T2_range_s42__val.npz', frozen)
    budgets = pd.read_csv(RESULTS / 'gain_by_budget_early_stop.csv').budget_pct
    table = pd.DataFrame({'budget_pct': budgets, 'scans': np.bincount(steps, minlength=len(budgets))})
    table.to_csv(RESULTS / 'scans_per_budget.csv', index=False)
    return table


def plot_gain():
    gain, scans = pd.read_csv(RESULTS / 'gain_by_budget_early_stop.csv'), scans_per_budget()
    own = json.loads((RESULTS / 'criteria_early_stop.json').read_text())['psnr_gain_db_own_budgets']['mean']
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.4, 5.2), sharex=True, gridspec_kw={'height_ratios': (3, 1), 'hspace': 0.12})
    top.axhline(0, color=MUTED, lw=1)
    top.axhline(follows.EARLY_GAIN_DB, color=INK, lw=1, ls=(0, (4, 3)))
    top.fill_between(gain.budget_pct, gain.low, gain.high, color=BLUE, alpha=0.18, lw=0)
    top.plot(gain.budget_pct, gain.psnr_gain_db, color=BLUE, lw=2, marker='o', ms=5, mec='white')
    label_right(top, follows.EARLY_GAIN_DB, f'needed: +{follows.EARLY_GAIN_DB:.2f} on average\nover the 200 scans')
    label_right(top, 0, 'control', MUTED)
    label_right(top, own, f'measured: {own:+.3f} on\naverage over the scans')
    top.set_ylabel('PSNR against the control (dB)')
    top.set_ylim(-0.5, 0.18)
    top.grid(axis='y', color=GRID, lw=0.6)
    bottom.bar(scans.budget_pct, scans.scans, width=0.95, color=MUTED)
    for budget, count in zip(scans.budget_pct, scans.scans):
        bottom.text(budget, count + 1, str(count), ha='center', fontsize=7, color=MUTED)
    bottom.set_ylabel('scans')
    bottom.set_ylim(0, scans.scans.max() * 1.25)
    bottom.set_xlabel("share of k-space sampled (%). Bars: where First look puts the 200 scans. Band: 95% CI over scans.")
    bottom.set_xticks([6.25, 10, 12.5, 15, 17.5, 20, 22.5, 25], ['6.25\n(R=16)', '10', '12.5\n(R=8)', '15', '17.5', '20', '22.5', '25\n(R=4)'])
    save(fig, 'gain_by_budget')


def mask_stats(masks, budgets):
    rows, columns = np.mgrid[:masks['T2_range'].shape[1], :masks['T2_range'].shape[2]]
    radius = np.hypot(rows - rows.shape[0] // 2, columns - rows.shape[1] // 2)
    right = columns > rows.shape[1] // 2
    table = []
    for step, budget in enumerate(budgets):
        both = (masks['T2_range'][step] & masks['T2_follow'][step]).sum()
        for name, drawn in masks.items():
            mask = drawn[step]
            table.append({'budget_pct': budget, 'run': name, 'within_64px_pct': 100 * mask[radius <= NEAR_CENTRE_PX].sum() / mask.sum(),
                          'right_of_centre_pct': 100 * mask[right].sum() / mask.sum(), 'shared_with_other_run_pct': 100 * both / mask.sum()})
    pd.DataFrame(table).to_csv(RESULTS / 'mask_stats.csv', index=False, float_format='%.2f')
    return pd.DataFrame(table).set_index(['run', 'budget_pct'])


def plot_masks():
    with np.load(RESULTS / 'masks.npz') as stored:
        budgets, masks = stored['budgets_pct'], {name: stored[name] for name in NAMES}
    stats = mask_stats(masks, budgets)
    shown = [int(np.argmin(np.abs(budgets - budget))) for budget in (6.25, 12.5, 17.5, 25)]
    fig, axes = plt.subplots(2, len(shown), figsize=(12.4, 6.7))
    for row, name in zip(axes, NAMES):
        for ax, step in zip(row, shown):
            ax.imshow(~masks[name][step], cmap='gray', interpolation='nearest')
            ax.add_patch(plt.Circle((160, 160), NEAR_CENTRE_PX, fill=False, color=ORANGE, lw=1.2))
            ax.set_xticks([])
            ax.set_yticks([])
            share = stats.loc[(name, budgets[step])]
            ax.set_xlabel(f"{share.within_64px_pct:.0f}% in the circle, {share.right_of_centre_pct:.0f}% right of centre", fontsize=8)
            if ax in axes[0]:
                ax.set_title(f'{budgets[step]:g}% of k-space', fontsize=10, color=INK)
        row[0].set_ylabel(NAMES[name], fontsize=10, color=INK)
    fig.subplots_adjust(wspace=0.05, hspace=0.12)
    save(fig, 'masks')


def plot_swap():
    table = pd.read_csv(RESULTS / 'swap_masks.csv')
    lines = (('T2_follow', 'T2_follow', BLUE, 'follow network,\nits own masks'), ('T2_range', 'T2_follow', ORANGE, "control's network,\nfollow masks"),
             ('T2_follow', 'T2_range', AQUA, "follow network,\ncontrol's masks"))
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    ax.axhline(0, color=MUTED, lw=1)
    label_right(ax, 0, "control's network, its own masks", MUTED)
    label_at = {BLUE: -0.32, ORANGE: -0.68, AQUA: -1.04}
    for network, masks, colour, label in lines:
        line = table[(table.network == network) & (table.masks == masks)]
        ax.fill_between(line.budget_pct, line.low, line.high, color=colour, alpha=0.18, lw=0)
        ax.plot(line.budget_pct, line.minus_control_db, color=colour, lw=2, marker='o', ms=4.5, mec='white')
        ax.plot([1.015, 1.045], [label_at[colour]] * 2, color=colour, lw=3, clip_on=False, transform=ax.get_yaxis_transform())
        label_right(ax, label_at[colour], label, x=1.055)
    ax.set_xlim(5.8, 25.4)
    ax.set_ylabel('PSNR against the control (dB)')
    ax.set_xlabel(f'share of k-space sampled (%). {table.scans.iloc[0]} predictor scans, band: 95% CI over scans')
    ax.set_xticks([6.25, 10, 12.5, 15, 17.5, 20, 22.5, 25], ['6.25', '10', '12.5', '15', '17.5', '20', '22.5', '25'])
    ax.grid(axis='y', color=GRID, lw=0.6)
    save(fig, 'swap_masks')


def training_curves():
    """Per epoch and run: training loss, and PSNR (dB) and SSIM on the trainer's 40 validation scans at R=8."""
    rows = []
    for name, path in LOGS.items():
        scored = None
        for line in path.read_text().splitlines():
            val = re.search(r'\[brain\] MSE=\S+ NMSE=\S+ PSNR=([\d.]+) SSIM=([\d.]+)', line)
            if val:
                scored = [float(value) for value in val.groups()]
            epoch = re.search(r'Epoch = \[ *(\d+)/ *\d+\] TrainLoss = ([\d.]+)', line)
            if epoch:
                rows.append({'run': name, 'epoch': int(epoch.group(1)), 'train_loss': float(epoch.group(2)), 'val_psnr': scored[0], 'val_ssim': scored[1]})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / 'training_curves.csv', index=False)
    return table


def plot_training():
    table = training_curves().pivot(index='epoch', columns='run')
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 3.3), gridspec_kw={'wspace': 0.22})
    for name, colour in (('T2_range', MUTED), ('T2_follow', BLUE)):
        left.plot(table.index, table['val_psnr', name], color=colour, lw=2, label=NAMES[name])
    left.set_ylim(40, 43)
    left.set_ylabel('PSNR (dB)')
    left.set_xlabel("epoch. The trainer's 40 validation scans at R=8")
    left.legend(frameon=False, loc='lower right')
    right.axhline(0, color=MUTED, lw=1)
    right.plot(table.index, table['val_psnr', 'T2_follow'] - table['val_psnr', 'T2_range'], color=BLUE, lw=2)
    right.set_ylabel('PSNR against the control (dB)')
    right.set_xlabel('epoch')
    for ax in (left, right):
        ax.grid(axis='y', color=GRID, lw=0.6)
    save(fig, 'training_curves')


if __name__ == '__main__':
    plot_gain()
    plot_masks()
    plot_swap()
    plot_training()
    print('figures:', sorted(path.name for path in FIGURES.glob('*.png')))
