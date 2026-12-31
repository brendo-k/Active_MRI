"""Every figure of this report, from results/*.csv, criteria.json and examples.npz.

    python reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/figures.py
"""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from common import EXP_DIR, PAIRS, REPORT, RESULTS  # noqa: E402

FIGURES = REPORT / 'figures'
BLUE_NOISE, NEW_DRAW, AT_TEST = '#666666', '#0f8a5f', '#257de0'
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
STEP_COLOURS = ListedColormap(['#ffffff', '#b8b8b8', '#1c5cab', '#5598e7', '#f0a35e', '#d1495b'])
LABELS = {'F_shifted_r1': 'SeqMRI, blue noise', 'F_greedy_r1': 'SeqMRI, new draw', 'L_shifted_s42': 'LOUPE, blue noise', 'L_greedy_s42': 'LOUPE, new draw'}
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


def psnr_rows(contrasts, group='all'):
    table = pd.read_csv(RESULTS / 'contrasts.csv')
    table = table[(table.metric == 'psnr') & (table.group == group)].set_index('contrast')
    return table.loc[list(contrasts)]


def draw_rows(ax, rows, colours):
    for y, ((_, row), colour) in enumerate(zip(rows.iterrows(), colours)):
        repeats = row[[c for c in rows.columns if c.startswith('repeat_')]].dropna()
        ax.hlines(-y, row.low, row.high, color=colour, lw=2, alpha=0.5)
        ax.scatter(repeats, [-y] * len(repeats), s=26, color='white', edgecolor=colour, zorder=3)
        ax.scatter(row['mean'], -y, s=75, color=colour, edgecolor='white', zorder=4)
        ax.text(row['mean'], -y + 0.22, f'{row["mean"]:+.3f}'.replace('-', '−'), ha='center', fontsize=8.5)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_ylim(-len(rows) + 0.4, 0.6)
    grid(ax, 'x')


def plot_gains():
    contrasts = {'SeqMRI: new draw - blue noise': ('SeqMRI, trained with the new draw', NEW_DRAW),
                 'SeqMRI: only at test - blue noise': ('SeqMRI, new draw only at test', AT_TEST),
                 'LOUPE: new draw - blue noise': ('LOUPE, trained with the new draw', NEW_DRAW),
                 'LOUPE: only at test - blue noise': ('LOUPE, new draw only at test', AT_TEST)}
    fig, ax = plt.subplots(figsize=(9, 3.3))
    draw_rows(ax, psnr_rows(contrasts), [colour for _, colour in contrasts.values()])
    ax.axvline(0.05, color=INK, lw=1, ls=':')
    ax.text(0.051, -len(contrasts) + 0.45, 'bar for every repeat', fontsize=8, color=MUTED, va='bottom')
    ax.set_yticks([-y for y in range(len(contrasts))], [label for label, _ in contrasts.values()])
    ax.set_xlabel('PSNR gain over the same start fine-tuned with blue noise (dB)\nFilled: mean. Open: single runs. Line: 95% interval over volumes')
    save(fig, 'gains')


def plot_lead():
    contrasts = {'SeqMRI - LOUPE, blue noise': ('blue noise', BLUE_NOISE), 'SeqMRI - LOUPE, new draw only at test': ('new draw only at test', AT_TEST),
                 'SeqMRI - LOUPE, new draw': ('trained with the new draw', NEW_DRAW)}
    fig, axes = plt.subplots(1, 3, figsize=(13, 2.7), sharey=True)
    for ax, group in zip(axes, ('all', '198-line protocol', 'other scans')):
        rows = psnr_rows(contrasts, group)
        draw_rows(ax, rows, [colour for _, colour in contrasts.values()])
        ax.set_title(f'{group} ({int(rows.slices.iloc[0])} slices, {int(rows.volumes.iloc[0])} volumes)', loc='left', fontsize=10)
        ax.set_xlabel('SeqMRI − LOUPE (dB)')
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_yticks([-y for y in range(len(contrasts))], [label for label, _ in contrasts.values()])
    fig.tight_layout()
    save(fig, 'lead')


def plot_curves():
    table = pd.read_csv(RESULTS / 'curves.csv')
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.4), sharex=True)
    for row, (sampler, prefix) in enumerate((('SeqMRI', 'F_'), ('LOUPE', 'L_'))):
        for column, (key, title) in enumerate((('train_loss', 'training L1'), ('val_psnr', "val PSNR (dB), trainer's own metric"))):
            ax = axes[row][column]
            for new, (control, _) in PAIRS.items():
                if new.startswith(prefix):
                    for name, colour, label in ((control, BLUE_NOISE, 'blue noise'), (new, NEW_DRAW, 'new draw')):
                        data = table[table.run == name]
                        first = new in ('F_greedy_r1', 'L_greedy_s42')
                        ax.plot(data.epoch, data[key], color=colour, lw=1.7, marker='o', ms=3, label=label if first else None)
            ax.set_title(f'{sampler}: {title}', loc='left', fontsize=10)
            grid(ax, 'y')
        axes[row][0].legend(frameon=False, fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel('fine-tuning epoch (rates x 0.1 from epoch 9)')
    fig.tight_layout()
    save(fig, 'training_curves')


def show(ax, image, title='', **kwargs):
    ax.imshow(image, interpolation='nearest', **kwargs)
    ax.set_title(title, fontsize=8.5, loc='left')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_examples():
    with np.load(EXP_DIR / 'examples.npz') as stored:
        data = {name: stored[name] for name in stored.files}
    crop = slice(112, 208)
    fig, axes = plt.subplots(len(data['names']), 4, figsize=(14, 4.1 * len(data['names'])))
    for row, name in enumerate(data['names']):
        for column, (network, label) in enumerate(LABELS.items()):
            show(axes[row][column], data[f'{network}_steps'][row][crop, crop], f'{label} ({name})', cmap=STEP_COLOURS, vmin=-0.5, vmax=5.5)
    handles = [plt.Line2D([], [], marker='s', ls='', ms=8, color=STEP_COLOURS(i), label=label)
               for i, label in ((1, 'preselected centre'), (2, 'step 1 (LOUPE: its only step)'), (3, 'step 2'), (4, 'step 3'), (5, 'step 4'))]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=9)
    fig.suptitle('Central 96 x 96 points of the masks', x=0.01, ha='left', fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98), h_pad=2)
    save(fig, 'masks')

    fig, axes = plt.subplots(2 * len(data['names']), 1 + len(LABELS), figsize=(14.4, 5.6 * len(data['names'])))
    for row, name in enumerate(data['names']):
        target, region = data['target'][row], data['region'][row]
        peak = target.max()
        show(axes[2 * row][0], np.sqrt(target / peak), f'{name}: fully sampled', cmap='gray', vmin=0, vmax=1)
        show(axes[2 * row + 1][0], region, 'metric mask', cmap='gray')
        for column, (network, label) in enumerate(LABELS.items(), start=1):
            output = data[f'{network}_output'][row]
            error = np.abs(output - target) * region
            psnr = 10 * np.log10(peak ** 2 / ((error ** 2).sum() / region.sum()))
            print(f'{name}, {label}: {psnr:.2f} dB')
            show(axes[2 * row][column], np.sqrt(np.clip(output / peak, 0, 1)), f'{label}: {psnr:.2f} dB', cmap='gray', vmin=0, vmax=1)
            show(axes[2 * row + 1][column], error / peak, '|error| in metric mask, 0 to 10% of peak', cmap='magma', vmin=0, vmax=0.1)
    fig.tight_layout()
    save(fig, 'reconstructions')


def main():
    plot_gains()
    plot_lead()
    plot_curves()
    plot_examples()


if __name__ == '__main__':
    main()
