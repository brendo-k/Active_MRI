"""Every figure of this report, from results/*.csv, criteria.json and the examples.npz files of this and the reused experiment.

    python reports/loupe_training__spacing_width_r8/analysis/figures.py
"""
import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import EXP_DIR, REPORT, RESULTS, SEEDS, SPACING_EXP_DIR  # noqa: E402

FIGURES = REPORT / 'figures'
ARMS = ('null_region', 'width_1.5px', 'width_1.0px', 'average')
LABELS = {'null_region': 'blue noise (baseline)', 'width_1.5px': '1.5 px kernel', 'width_1.0px': '1.0 px kernel',
          'average': 'coil-and-outline kernel'}
COLOURS = {'null_region': '#666666', 'width_1.5px': '#257de0', 'width_1.0px': '#0f8a5f', 'average': '#f47230'}
MARKERS = {'null_region': 's', 'width_1.5px': '^', 'width_1.0px': 'o', 'average': 'D'}
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': INK,
                     'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white'})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f'{name}.png', dpi=130, bbox_inches='tight')
    plt.close(fig)


def grid(ax, axis):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def plot_criteria():
    result = json.loads((RESULTS / 'criteria.json').read_text())
    rows = (('gain_db', 'G: 1.0 px kernel − blue noise', 'width_1.0px', (0.10, 0.35), 'needs at least +0.10 dB'),
            ('width_db', 'W: 1.0 px − 1.5 px kernel', 'width_1.0px', (0.05, 0.35), 'needs at least +0.05 dB'),
            ('machine_db', 'M: CoreHPC − Yippee, 1.5 px kernel', 'width_1.5px', (-0.05, 0.05), 'needs to be within ±0.05 dB'))
    fig, ax = plt.subplots(figsize=(10, 3))
    for y, (key, _, arm, (low, high), rule) in zip((2, 1, 0), rows):
        ax.fill_between((low, high), y - 0.36, y + 0.36, color='#e9e9e9', lw=0)
        ax.text(0.055 if arm == 'width_1.5px' else low + 0.004, y + 0.2, rule, fontsize=8, color=MUTED)
        ax.hlines(y, *result[key]['seed_interval'], color=COLOURS[arm], lw=2, alpha=0.5)
        ax.scatter(result[key]['per_seed'], [y] * len(SEEDS), s=28, color='white', edgecolor=COLOURS[arm], zorder=3)
        ax.scatter(result[key]['mean'], y, s=80, color=COLOURS[arm], edgecolor='white', zorder=4)
        ax.text(result[key]['mean'], y - 0.3, f'{result[key]["mean"]:+.3f}'.replace('-', '−'), ha='center', fontsize=9)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks((2, 1, 0), [label for _, label, *_ in rows])
    ax.set_xlim(-0.13, 0.32)
    ax.set_ylim(-0.5, 2.5)
    ax.set_xlabel('PSNR difference (dB). Filled: mean of 3 seeds. Open: single seeds. Line: 95% t interval over the seeds. Grey: the frozen rule.')
    grid(ax, 'x')
    save(fig, 'criteria')


def plot_kernel_width():
    table = pd.read_csv(RESULTS / 'by_width.csv').set_index('arm')
    widths = {'greedy_sharp': 0.87, 'width_1.0px': 1.0, 'width_1.5px': 1.5, 'greedy_blue': 1.5}
    panels = (('gain_db', 1, 'PSNR gain over blue noise (dB)', '{:+.2f}'), ('touching', 100, 'Samples that touch another sample (%)', '{:.0f}'),
              ('low_density', 100, 'Samples where the learned density is under 0.05 (%)', '{:.0f}'))
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.7))
    for ax, (column, scale, title, form) in zip(axes, panels):
        for arm, side in (('average', 'bottom'), ('null_region', 'top' if column == 'low_density' else 'bottom')):
            value = scale * table.loc[arm, column].mean()
            ax.axhline(value, color=COLOURS[arm], lw=1.4, ls='--')
            ax.text(1.735, value, f'{LABELS[arm]}: {form.format(value) if value else 0}', ha='right', va=side, fontsize=8)
        for arm, width in widths.items():
            here = arm.startswith('width')
            x = width + (0.02 if arm == 'width_1.5px' else -0.02 if arm == 'greedy_blue' else 0)
            colour, marker = COLOURS['width_1.5px' if width == 1.5 else 'width_1.0px'], 'o' if here else 's'
            values = scale * table.loc[arm, column]
            ax.scatter([x] * len(values), values, s=22, marker=marker, color='white', edgecolor=colour, zorder=3)
            ax.scatter(x, values.mean(), s=70, marker=marker, color=colour, edgecolor='white', zorder=4)
        ax.set_title(title, loc='left', fontsize=10)
        ax.set_xticks((0.87, 1.0, 1.5), ('0.87', '1.0', '1.5'))
        ax.set_xlim(0.75, 1.74)
        ax.set_xlabel('width of the plain Gaussian kernel (sigma, px)')
        ax.set_ylim(*((-0.01, 0.23) if column == 'gain_db' else (0, 58)))
        grid(ax, 'y')
    for marker, label in (('o', 'trained on CoreHPC (this experiment)'), ('s', 'trained on Yippee (earlier reports)')):
        axes[0].scatter([], [], marker=marker, color=INK, s=45, label=label)
    axes[0].legend(frameon=False, fontsize=8, loc='upper right')
    fig.text(0.01, -0.03, 'Filled: mean of 3 seeds. Open: single seeds. Dashed: the baseline and the coil-and-outline kernel, means of 3 seeds.',
             fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, 'kernel_width')


def plot_contrasts():
    table = pd.read_csv(RESULTS / 'contrasts.csv')
    groups = list(dict.fromkeys(table.group))
    panels = (('width_1.0px - null_region', 'G: 1.0 px kernel − blue noise', 'width_1.0px'),
              ('width_1.0px - width_1.5px', 'W: 1.0 px − 1.5 px kernel', 'width_1.0px'),
              ('width_1.5px - greedy_blue', 'M: CoreHPC − Yippee, 1.5 px kernel', 'width_1.5px'))
    fig, axes = plt.subplots(1, 3, figsize=(14, 0.34 * len(groups) + 1.6), sharex=True, sharey=True)
    y = np.arange(len(groups))[::-1]
    for ax, (contrast, title, arm) in zip(axes, panels):
        rows = table[table.contrast == contrast].set_index('group').loc[groups]
        ax.axvline(0, color=MUTED, lw=1)
        ax.hlines(y, rows.low, rows.high, color=COLOURS[arm], lw=2, alpha=0.45)
        for seed in SEEDS:
            ax.scatter(rows[f's{seed}'], y, s=16, color='white', edgecolor=COLOURS[arm], linewidth=1, zorder=3)
        ax.scatter(rows['mean'], y, s=46, color=COLOURS[arm], edgecolor='white', linewidth=1, zorder=4)
        ax.set_yticks(y, [f'{name}  ({n} slices, {volumes} vol.)' for name, n, volumes in zip(groups, rows.slices, rows.volumes)])
        ax.set_title(title, loc='left', fontsize=10)
        ax.set_xlabel('PSNR difference (dB)')
        grid(ax, 'x')
    fig.suptitle('Filled: mean of 3 seeds. Open: single seeds. Line: 95% bootstrap interval over volumes.', x=0.01, ha='left', fontsize=9,
                 color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, 'contrasts')


def plot_density_follow():
    follow = pd.read_csv(RESULTS / 'density_follow.csv')
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for arm in ARMS:
        rows = follow[follow.arm == arm]
        ranges = [name for name in ('below_05', '05_50', '50_90', 'above_90') if name != 'above_90' or rows.share_p_90.mean() > 1e-3]
        ax.plot([rows[f'mean_p_{name}'].mean() for name in ranges], [rows[f'sampled_if_p_{name}'].mean() for name in ranges],
                marker=MARKERS[arm], ms=6, lw=1.8, color=COLOURS[arm], label=LABELS[arm])
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=':')
    ax.set_xlabel('mean learned probability of the locations (ranges 0–0.05, 0.05–0.5, 0.5–0.9, 0.9–1)')
    ax.set_title('Share of those locations that get sampled (dotted: as learned)', loc='left', fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    grid(ax, 'both')
    save(fig, 'density_follow')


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
                        marker=MARKERS[arm] if validated else None, ms=4, label=LABELS[arm] if seed == SEEDS[0] else None)
        ax.set_title(title, loc='left', fontsize=10)
        ax.set_xlabel('epoch (grey: flat-mask warm-up)')
        grid(ax, 'y')
    axes[0].set_yscale('log')
    axes[1].legend(frameon=False, fontsize=8)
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
    names, centre = list(data['names']), slice(96, 224)
    picks = [i for i, name in enumerate(names) if name.endswith('large')]
    fig, axes = plt.subplots(len(picks), 8, figsize=(22.5, 3 * len(picks)))
    for row, i in enumerate(picks):
        show(axes[row][0], np.sqrt(data['target'][i] / data['target'][i].max()), f"{names[i].split('|')[0]}: fully sampled", cmap='gray')
        for column, arm in enumerate(ARMS[1:], start=1):
            show(axes[row][column], np.sqrt(data[f'{arm}_kernel'][i]), f'{LABELS[arm]}, ±20 px (sqrt)', cmap='gray_r', vmin=0, vmax=1)
        for column, arm in enumerate(ARMS, start=4):
            show(axes[row][column], data[f'{arm}_mask'][i][centre, centre], f'mask, {LABELS[arm]}: central 128 × 128', cmap='gray', vmin=0, vmax=1)
    fig.tight_layout()
    save(fig, 'masks')
    fig, axes = plt.subplots(1, len(ARMS), figsize=(14.5, 3.9))
    for ax, arm in zip(axes, ARMS):
        show(ax, data[f'{arm}_density'][names.index('knee-PD|large')], f'{LABELS[arm]}, seed 42: learned density, knee', cmap='gray', vmin=0, vmax=1)
    fig.tight_layout()
    save(fig, 'learned_densities')


def plot_reconstructions(data):
    for size in ('large', 'small'):
        picks = [i for i, name in enumerate(data['names']) if name.endswith(size)]
        fig, axes = plt.subplots(2 * len(picks), 1 + len(ARMS), figsize=(14.4, 5.6 * len(picks)))
        for row, i in enumerate(picks):
            target, region = data['target'][i], data['region'][i]
            peak = target.max()
            show(axes[2 * row][0], np.sqrt(target / peak), f"{data['names'][i].split('|')[0]}: fully sampled", cmap='gray', vmin=0, vmax=1)
            show(axes[2 * row + 1][0], region, 'metric mask', cmap='gray')
            for column, arm in enumerate(ARMS, start=1):
                output = data[f'{arm}_output'][i]
                error = np.abs(output - target) * region
                psnr = 10 * np.log10(peak ** 2 / ((error ** 2).sum() / region.sum()))
                print(f"{data['names'][i]}, {LABELS[arm]}: {psnr:.2f} dB")
                show(axes[2 * row][column], np.sqrt(np.clip(output / peak, 0, 1)), f'{LABELS[arm]}: {psnr:.2f} dB', cmap='gray', vmin=0, vmax=1)
                show(axes[2 * row + 1][column], error / peak, '|error| in metric mask, 0 to 10% of peak', cmap='magma', vmin=0, vmax=0.1)
        fig.tight_layout()
        save(fig, f'reconstructions_{size}_objects')


def main():
    plot_criteria()
    plot_kernel_width()
    plot_contrasts()
    plot_density_follow()
    plot_curves()
    data = {}
    for path in (SPACING_EXP_DIR / 'examples.npz', EXP_DIR / 'examples.npz'):
        with np.load(path) as stored:
            data.update({name: stored[name] for name in stored.files})
    plot_masks(data)
    plot_reconstructions(data)


if __name__ == '__main__':
    main()
