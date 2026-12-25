"""Figures: the contrasts against the frozen bars, training curves, learned densities, masks and kernels, and
reconstructions with error maps. Reads results/contrasts.csv, results/curves.csv and EXP_DIR/examples.npz (examples.py).

    python reports/sense_mask__support_spacing_joint_r8/analysis/figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPORT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = REPORT / 'results', REPORT / 'figures'
EXAMPLES = Path('/export/scratch/bkadota/sense_mask__support_spacing_joint_r8/examples.npz')
COLOURS = {'own': '#257de0', 'average': '#f47230', 'other': '#00b894', 'null_region': '#666666'}
LABELS = {'own': "own: this patient's spacing", 'average': 'average: protocol-average spacing',
          'other': "other: spacing from another patient's outline", 'null_region': 'null_region: blue-noise baseline'}
SEEDS = ('s42', 's43', 's44')
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': INK,
                     'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white'})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f'{name}.png', dpi=130, bbox_inches='tight')
    plt.close(fig)


def plot_contrasts():
    table = pd.read_csv(RESULTS / 'contrasts.csv')
    groups = list(dict.fromkeys(table.group))
    panels = (('own - average', 'does adapting help?', True), ('own - other', "this patient's outline?", True),
              ('own - null_region', 'adaptive vs baseline', True), ('average - null_region', 'non-adaptive vs baseline', False))
    fig, axes = plt.subplots(1, 4, figsize=(16, 0.34 * len(groups) + 1.6), sharex=True, sharey=True)
    for ax, (contrast, question, has_bar) in zip(axes, panels):
        rows = table[table.contrast == contrast].set_index('group').loc[groups]
        y = np.arange(len(groups))[::-1]
        ax.axvline(0, color=MUTED, lw=1)
        bars = {'all': 0.10, 'object < 25% of FOV': 0.15} if contrast == 'own - average' else {'all': 0.10} if has_bar else {}
        for group, bar in bars.items():
            row = y[groups.index(group)]
            ax.vlines(bar, row - 0.45, row + 0.45, color=INK, lw=2)
        ax.hlines(y, rows.low, rows.high, color=COLOURS['own'], lw=2, alpha=0.45)
        for seed in SEEDS:
            ax.scatter(rows[seed], y, s=16, color='white', edgecolor=COLOURS['own'], linewidth=1, zorder=3)
        ax.scatter(rows['mean'], y, s=46, color=COLOURS['own'], edgecolor='white', linewidth=1, zorder=4)
        ax.set_yticks(y, [f'{name}  (n = {n})' for name, n in zip(groups, rows.slices)])
        ax.set_title(f'{contrast.replace(" - ", " − ")}\n{question}', loc='left', fontsize=10)
        ax.set_xlabel('PSNR difference (dB)')
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    fig.suptitle('Filled: mean of 3 seeds. Open: single seeds. Blue line: 95% interval over volumes. Black tick: the frozen bar for that row '
                 '(+0.10 dB; +0.15 dB for small objects). Rows without a tick have no criterion.', x=0.01, ha='left', fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, 'contrasts')


def plot_curves():
    table = pd.read_csv(RESULTS / 'curves.csv', keep_default_na=False, na_values=[''])
    table['group'] = table.arm.str.rsplit('_s', n=1).str[0]
    panels = (('train_loss', 'Training L1 in the metric mask', False), ('val/PSNR_Masked', "Val PSNR (dB), trainer's val subset", True),
              ('val/SSIM_Masked', "Val SSIM, trainer's val subset", True))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (column, title, validated) in zip(axes, panels):
        ax.axvspan(0, 12, color='#f4f4f4', zorder=0)
        for name, group in table.groupby('arm', sort=False):
            kind = group.group.iloc[0]
            data = group.dropna(subset=[column])
            ax.plot(data.epoch + 1, data[column], color=COLOURS[kind], lw=1.6, alpha=0.85, marker='o' if validated else None, ms=3.5,
                    label=LABELS[kind] if name.endswith('s42') else None)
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
    arms = ('own', 'average', 'other', 'null_region')
    crop = slice(96, 224)
    for size in ('large', 'small'):
        picks = [i for i, name in enumerate(data['names']) if name.endswith(size)]
        fig, axes = plt.subplots(len(picks), 8, figsize=(20, 2.7 * len(picks)))
        for row, i in enumerate(picks):
            protocol = data['names'][i].split('|')[0]
            show(axes[row][0], np.sqrt(data['target'][i] / data['target'][i].max()), f"{protocol}: fully sampled", cmap='gray')
            for column, arm in enumerate(arms[:3], start=1):
                show(axes[row][column], np.sqrt(data[f'{arm}_kernel'][i]), f'{arm}: spacing kernel, ±20 px (sqrt)', cmap='gray_r', vmin=0, vmax=1)
            for column, arm in enumerate(arms, start=4):
                show(axes[row][column], data[f'{arm}_mask'][i][crop, crop], f'{arm}: mask, central 128 × 128', cmap='gray', vmin=0, vmax=1)
        fig.tight_layout()
        save(fig, f'masks_{size}_objects')
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.7))
    for ax, arm in zip(axes, arms):
        show(ax, data[f'{arm}_density'][list(data['names']).index('knee-PD|large')], f'{arm}_s42: learned density, knee', cmap='gray', vmin=0, vmax=1)
    fig.tight_layout()
    save(fig, 'learned_densities')


def plot_reconstructions(data):
    arms = ('own', 'average', 'other', 'null_region')
    for size in ('large', 'small'):
        picks = [i for i, name in enumerate(data['names']) if name.endswith(size)]
        fig, axes = plt.subplots(2 * len(picks), 5, figsize=(14, 5.4 * len(picks)))
        for row, i in enumerate(picks):
            target, region = data['target'][i], data['region'][i]
            peak = target.max()
            show(axes[2 * row][0], np.sqrt(target / peak), f"{data['names'][i].split('|')[0]}: fully sampled", cmap='gray', vmin=0, vmax=1)
            show(axes[2 * row + 1][0], region, 'metric mask', cmap='gray')
            for column, arm in enumerate(arms, start=1):
                output = data[f'{arm}_output'][i]
                error = np.abs(output - target) * region
                psnr = 10 * np.log10(peak ** 2 / ((error ** 2).sum() / region.sum()))
                show(axes[2 * row][column], np.sqrt(np.clip(output / peak, 0, 1)), f'{arm}_s42: {psnr:.2f} dB', cmap='gray', vmin=0, vmax=1)
                show(axes[2 * row + 1][column], error / peak, '|error| in metric mask, 0 to 10% of peak', cmap='magma', vmin=0, vmax=0.1)
        fig.tight_layout()
        save(fig, f'reconstructions_{size}_objects')


def main():
    plot_contrasts()
    plot_curves()
    with np.load(EXAMPLES) as stored:
        data = {name: stored[name] for name in stored.files}
    plot_masks(data)
    plot_reconstructions(data)


if __name__ == '__main__':
    main()
