"""Figures: the frozen decision, the contrasts by protocol and scanner, how well the masks follow the learned density, training curves, masks
and kernels, learned densities, and reconstructions with error maps. Reads results/*.csv and the three experiments' examples.npz.

    python reports/sense_mask__sharp_greedy_draw_r8/analysis/figures.py
"""
import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ARMS, EXP_DIR, REPORT, RESULTS, SEEDS, WIDE_EXP_DIR, scorer  # noqa: E402

FIGURES = REPORT / 'figures'
COLOURS = {'greedy_sharp': '#0f8a5f', 'greedy_blue': '#257de0', 'average': '#f47230', 'null_region': '#666666'}
LABELS = {'greedy_sharp': 'greedy_sharp: greedy draw, sharp generic kernel', 'greedy_blue': 'greedy_blue: greedy draw, wide generic kernel',
          'average': 'average: greedy draw, protocol kernel', 'null_region': 'null_region: threshold-map blue noise (baseline)'}
ORDER = ('null_region', 'greedy_blue', 'greedy_sharp', 'average')
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': INK,
                     'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white'})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f'{name}.png', dpi=130, bbox_inches='tight')
    plt.close(fig)


def plot_decision():
    result = json.loads((RESULTS / 'criteria.json').read_text())['greedy_sharp - null_region']
    fig, ax = plt.subplots(figsize=(9, 2.1))
    for low, high, name, shade in ((-0.05, 0.10, 'below the bar', '#f1f1f1'), (0.10, 0.30, 'sharpness is enough', '#d2d2d2')):
        ax.axvspan(low, high, color=shade, lw=0)
        ax.text((low + high) / 2, 0.86, name, ha='center', fontsize=9, color=INK)
    ax.hlines(0.4, *result['seed_interval'], color=COLOURS['greedy_sharp'], lw=2, alpha=0.5)
    ax.scatter(result['per_seed'], [0.4] * 3, s=26, color='white', edgecolor=COLOURS['greedy_sharp'], zorder=3)
    ax.scatter(result['mean'], 0.4, s=80, color=COLOURS['greedy_sharp'], edgecolor='white', zorder=4)
    for arm, value in (('greedy_blue', 0.076), ('average', 0.151)):
        ax.vlines(value, 0, 0.72, color=COLOURS[arm], lw=2)
        ax.text(value + 0.002, 0.08, f'{arm}: +{value}', color=INK, fontsize=8)
    ax.set_xlim(-0.05, 0.30)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel('greedy_sharp − null_region, pooled PSNR (dB). Filled: mean of 3 seeds. Open: single seeds. Line: 95% t interval over the seeds.')
    save(fig, 'decision')


def plot_density_follow():
    follow = pd.read_csv(RESULTS / 'density_follow.csv')
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ranges = ('below_05', '05_50', '50_90', 'above_90')
    for arm in ARMS:
        rows = follow[follow.arm == arm]
        kept = [name for name in ranges if name != 'above_90' or rows.share_p_90.mean() > 1e-3]
        ax.plot([rows[f'mean_p_{name}'].mean() for name in kept], [rows[f'sampled_if_p_{name}'].mean() for name in kept], marker='o', ms=5,
                lw=1.6, color=COLOURS[arm], label=arm)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=':')
    ax.set_xlabel('mean learned probability of the locations (four ranges)')
    ax.set_title('Share of those locations that get sampled (dotted: as learned)', loc='left', fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    save(fig, 'density_follow')


def plot_contrasts():
    table = pd.read_csv(RESULTS / 'contrasts.csv')
    groups = list(dict.fromkeys(table.group))
    panels = (('greedy_sharp - null_region', 'against the baseline'), ('average - greedy_sharp', 'what coils and outlines still add'),
              ('greedy_sharp - greedy_blue', 'sharp against wide'))
    fig, axes = plt.subplots(1, 3, figsize=(14, 0.34 * len(groups) + 1.6), sharex=True, sharey=True)
    y = np.arange(len(groups))[::-1]
    for ax, (contrast, question) in zip(axes, panels):
        rows = table[table.contrast == contrast].set_index('group').loc[groups]
        ax.axvline(0, color=MUTED, lw=1)
        ax.hlines(y, rows.low, rows.high, color=COLOURS['greedy_sharp'], lw=2, alpha=0.45)
        for seed in SEEDS:
            ax.scatter(rows[f's{seed}'], y, s=16, color='white', edgecolor=COLOURS['greedy_sharp'], linewidth=1, zorder=3)
        ax.scatter(rows['mean'], y, s=46, color=COLOURS['greedy_sharp'], edgecolor='white', linewidth=1, zorder=4)
        ax.set_yticks(y, [f'{name}  (n = {n})' for name, n in zip(groups, rows.slices)])
        ax.set_title(f'{contrast.replace(" - ", " − ")}\n{question}', loc='left', fontsize=10)
        ax.set_xlabel('PSNR difference (dB)')
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    fig.suptitle('Filled: mean of 3 seeds. Open: single seeds. Line: 95% interval over volumes.', x=0.01, ha='left', fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, 'contrasts')


def plot_curves():
    table = pd.read_csv(RESULTS / 'curves.csv', keep_default_na=False, na_values=[''])
    panels = (('train_loss', 'Training L1 in the metric mask', False), ('val/PSNR_Masked', "Val PSNR (dB), trainer's val subset", True),
              ('val/SSIM_Masked', "Val SSIM, trainer's val subset", True))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (column, title, validated) in zip(axes, panels):
        ax.axvspan(0, 12, color='#f4f4f4', zorder=0)
        for arm in ARMS:
            for seed in SEEDS:
                data = table[table.arm == f'{arm}_s{seed}'].dropna(subset=[column])
                ax.plot(data.epoch.astype(float) + 1, data[column].astype(float), color=COLOURS[arm], lw=1.6, alpha=0.85,
                        marker='o' if validated else None, ms=3.5, label=LABELS[arm] if seed == SEEDS[0] else None)
        ax.set_title(title, loc='left', fontsize=10)
        ax.set_xlabel('epoch (grey: flat-mask warm-up)')
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yscale('log')
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, 'training_curves')


def show(ax, image, title='', **kwargs):
    ax.imshow(image, interpolation='nearest', **kwargs)
    ax.set_title(title, fontsize=8, loc='left')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_masks(data):
    names, crop = list(data['names']), slice(96, 224)
    picks = [i for i, name in enumerate(names) if name.endswith('large')]
    greedy = ORDER[1:]
    fig, axes = plt.subplots(len(picks), 8, figsize=(22.5, 3 * len(picks)))
    for row, i in enumerate(picks):
        show(axes[row][0], np.sqrt(data['target'][i] / data['target'][i].max()), f"{names[i].split('|')[0]}: fully sampled", cmap='gray')
        for column, arm in enumerate(greedy, start=1):
            show(axes[row][column], np.sqrt(data[f'{arm}_kernel'][i]), f'{arm}: kernel, ±20 px (sqrt)', cmap='gray_r', vmin=0, vmax=1)
        for column, arm in enumerate(ORDER, start=4):
            show(axes[row][column], data[f'{arm}_mask'][i][crop, crop], f'{arm}: mask, central 128 × 128', cmap='gray', vmin=0, vmax=1)
    fig.tight_layout()
    save(fig, 'masks')
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.9))
    for ax, arm in zip(axes, ORDER):
        show(ax, data[f'{arm}_density'][names.index('knee-PD|large')], f'{arm}_s42: learned density, knee', cmap='gray', vmin=0, vmax=1)
    fig.tight_layout()
    save(fig, 'learned_densities')


def plot_reconstructions(data):
    for size in ('large', 'small'):
        picks = [i for i, name in enumerate(data['names']) if name.endswith(size)]
        fig, axes = plt.subplots(2 * len(picks), 5, figsize=(14.4, 5.6 * len(picks)))
        for row, i in enumerate(picks):
            target, region = data['target'][i], data['region'][i]
            peak = target.max()
            show(axes[2 * row][0], np.sqrt(target / peak), f"{data['names'][i].split('|')[0]}: fully sampled", cmap='gray', vmin=0, vmax=1)
            show(axes[2 * row + 1][0], region, 'metric mask', cmap='gray')
            for column, arm in enumerate(ORDER, start=1):
                output = data[f'{arm}_output'][i]
                error = np.abs(output - target) * region
                psnr = 10 * np.log10(peak ** 2 / ((error ** 2).sum() / region.sum()))
                show(axes[2 * row][column], np.sqrt(np.clip(output / peak, 0, 1)), f'{arm}_s42: {psnr:.2f} dB', cmap='gray', vmin=0, vmax=1)
                show(axes[2 * row + 1][column], error / peak, '|error| in metric mask, 0 to 10% of peak', cmap='magma', vmin=0, vmax=0.1)
        fig.tight_layout()
        save(fig, f'reconstructions_{size}_objects')


def main():
    plot_decision()
    plot_contrasts()
    plot_density_follow()
    plot_curves()
    data = {}
    for path in (scorer.EXP_DIR / 'examples.npz', WIDE_EXP_DIR / 'examples.npz', EXP_DIR / 'examples.npz'):
        with np.load(path) as stored:
            data.update({name: stored[name] for name in stored.files})
    plot_masks(data)
    plot_reconstructions(data)


if __name__ == '__main__':
    main()
