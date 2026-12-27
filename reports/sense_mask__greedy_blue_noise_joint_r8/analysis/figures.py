"""Figures: the frozen decision, the contrasts by protocol and scanner, the post-hoc kernel test, training curves, masks and kernels, learned
densities, and reconstructions with error maps. Reads results/*.csv and both experiments' examples.npz.

    python reports/sense_mask__greedy_blue_noise_joint_r8/analysis/figures.py
"""
import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ARMS, EXP_DIR, REPORT, RESULTS, SEEDS, parent  # noqa: E402

FIGURES = REPORT / 'figures'
COLOURS = {'greedy_blue': '#257de0', 'average': '#f47230', 'null_region': '#666666'}
LABELS = {'greedy_blue': 'greedy_blue: greedy draw, generic kernel', 'average': 'average: greedy draw, protocol kernel',
          'null_region': 'null_region: threshold-map blue noise (baseline)'}
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': INK,
                     'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white'})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f'{name}.png', dpi=130, bbox_inches='tight')
    plt.close(fig)


def plot_decision():
    result = json.loads((RESULTS / 'criteria.json').read_text())['draw_db']
    fig, ax = plt.subplots(figsize=(9, 2.1))
    for low, high, name, shade in ((-0.05, 0.05, 'kernel earns it', '#f1f1f1'), (0.05, 0.10, 'shared', '#e2e2e2'), (0.10, 0.25, 'drawing method earns it', '#d2d2d2')):
        ax.axvspan(low, high, color=shade, lw=0)
        ax.text((low + high) / 2, 0.86, name, ha='center', fontsize=9, color=INK)
    ax.hlines(0.4, *result['seed_interval'], color=COLOURS['greedy_blue'], lw=2, alpha=0.5)
    ax.scatter(result['per_seed'], [0.4] * 3, s=26, color='white', edgecolor=COLOURS['greedy_blue'], zorder=3)
    ax.scatter(result['mean'], 0.4, s=80, color=COLOURS['greedy_blue'], edgecolor='white', zorder=4)
    ax.vlines(0.151, 0, 0.72, color=COLOURS['average'], lw=2)
    ax.text(0.153, 0.08, 'average − null_region: +0.151', color=INK, fontsize=8)
    ax.set_xlim(-0.05, 0.25)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel('greedy_blue − null_region, pooled PSNR (dB). Filled: mean of 3 seeds. Open: single seeds. Line: 95% t interval over the seeds.')
    save(fig, 'decision')


def plot_kernel_shape():
    """Post-hoc: the average networks drawn with other kernels, and how often each arm samples a location LOUPE marked p >= 0.9."""
    shapes = pd.read_csv(RESULTS / 'kernel_shape.csv')
    follow = pd.read_csv(RESULTS / 'density_follow.csv')
    names = {'radial': 'protocol kernel averaged over angle', 'sigma087': 'Gaussian, sigma 0.87 px (as sharp)', 'sigma100': 'Gaussian, sigma 1.00 px',
             'sigma150': 'Gaussian, sigma 1.50 px (greedy_blue)'}
    fig, axes = plt.subplots(1, 2, figsize=(13, 2.9), gridspec_kw={'width_ratios': (1.2, 1)})
    for y, name in enumerate(reversed(names)):
        values = shapes[shapes.kernel == name].minus_average_db
        axes[0].scatter(values, [y] * len(values), s=20, color='white', edgecolor=COLOURS['average'], zorder=3)
        axes[0].scatter(values.mean(), y, s=60, color=COLOURS['average'], edgecolor='white', zorder=4)
    axes[0].axvline(0, color=MUTED, lw=1)
    axes[0].set_yticks(range(len(names)), list(reversed(names.values())))
    axes[0].set_ylim(-0.6, len(names) - 0.4)
    axes[0].set_xlabel('PSNR change (dB) against their own protocol kernel. Filled: mean of 3 seeds')
    axes[0].set_title('average networks, no retraining: only the kernel of the draw changes', loc='left', fontsize=10)
    ranges = (('below_05', '< 0.05'), ('05_50', '0.05-0.5'), ('50_90', '0.5-0.9'), ('above_90', '>= 0.9'))
    for arm in ARMS:
        rows = follow[follow.arm == arm]
        kept = [name for name, _ in ranges if name != 'above_90' or rows.share_p_90.mean() > 1e-3]
        axes[1].plot([rows[f'mean_p_{name}'].mean() for name in kept], [rows[f'sampled_if_p_{name}'].mean() for name in kept], marker='o', ms=5,
                     lw=1.6, color=COLOURS[arm], label=arm)
    axes[1].plot([0, 1], [0, 1], color=MUTED, lw=1, ls=':')
    axes[1].set_xlabel('mean learned probability of the locations (four ranges)')
    axes[1].set_title('share of those locations that get sampled (dotted: as learned)', loc='left', fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    fig.tight_layout()
    save(fig, 'kernel_shape')


def plot_contrasts():
    table = pd.read_csv(RESULTS / 'contrasts.csv')
    groups = list(dict.fromkeys(table.group))
    panels = (('greedy_blue - null_region', 'the drawing method'), ('average - greedy_blue', 'the kernel'), ('average - null_region', 'both together'))
    fig, axes = plt.subplots(1, 3, figsize=(14, 0.34 * len(groups) + 1.6), sharex=True, sharey=True)
    y = np.arange(len(groups))[::-1]
    for ax, (contrast, question) in zip(axes, panels):
        rows = table[table.contrast == contrast].set_index('group').loc[groups]
        ax.axvline(0, color=MUTED, lw=1)
        ax.hlines(y, rows.low, rows.high, color=COLOURS['greedy_blue'], lw=2, alpha=0.45)
        for seed in SEEDS:
            ax.scatter(rows[f's{seed}'], y, s=16, color='white', edgecolor=COLOURS['greedy_blue'], linewidth=1, zorder=3)
        ax.scatter(rows['mean'], y, s=46, color=COLOURS['greedy_blue'], edgecolor='white', linewidth=1, zorder=4)
        ax.set_yticks(y, [f'{name}  (n = {n})' for name, n in zip(groups, rows.slices)])
        ax.set_title(f'{contrast.replace(" - ", " − ")}\n{question}', loc='left', fontsize=10)
        ax.set_xlabel('PSNR difference (dB)')
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    fig.suptitle('Filled: mean of 3 seeds. Open: single seeds. Blue line: 95% interval over volumes.', x=0.01, ha='left', fontsize=9, color=MUTED)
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
    fig, axes = plt.subplots(len(picks), 6, figsize=(17, 3 * len(picks)))
    for row, i in enumerate(picks):
        show(axes[row][0], np.sqrt(data['target'][i] / data['target'][i].max()), f"{names[i].split('|')[0]}: fully sampled", cmap='gray')
        for column, arm in enumerate(('greedy_blue', 'average'), start=1):
            show(axes[row][column], np.sqrt(data[f'{arm}_kernel'][i]), f'{arm}: spacing kernel, ±20 px (sqrt)', cmap='gray_r', vmin=0, vmax=1)
        for column, arm in enumerate(('null_region', 'greedy_blue', 'average'), start=3):
            show(axes[row][column], data[f'{arm}_mask'][i][crop, crop], f'{arm}: mask, central 128 × 128', cmap='gray', vmin=0, vmax=1)
    fig.tight_layout()
    save(fig, 'masks')
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, arm in zip(axes, ('null_region', 'greedy_blue', 'average')):
        show(ax, data[f'{arm}_density'][names.index('knee-PD|large')], f'{arm}_s42: learned density, knee', cmap='gray', vmin=0, vmax=1)
    fig.tight_layout()
    save(fig, 'learned_densities')


def plot_reconstructions(data):
    for size in ('large', 'small'):
        picks = [i for i, name in enumerate(data['names']) if name.endswith(size)]
        fig, axes = plt.subplots(2 * len(picks), 4, figsize=(11.5, 5.6 * len(picks)))
        for row, i in enumerate(picks):
            target, region = data['target'][i], data['region'][i]
            peak = target.max()
            show(axes[2 * row][0], np.sqrt(target / peak), f"{data['names'][i].split('|')[0]}: fully sampled", cmap='gray', vmin=0, vmax=1)
            show(axes[2 * row + 1][0], region, 'metric mask', cmap='gray')
            for column, arm in enumerate(('null_region', 'greedy_blue', 'average'), start=1):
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
    plot_kernel_shape()
    plot_curves()
    data = {}
    for path in (parent.EXP_DIR / 'examples.npz', EXP_DIR / 'examples.npz'):
        with np.load(path) as stored:
            data.update({name: stored[name] for name in stored.files})
    plot_masks(data)
    plot_reconstructions(data)


if __name__ == '__main__':
    main()
