"""Figures of multistep_adaptivity__fixed_learned_map_r8, from the training logs, contrasts_dev.json, parts.json,
value_by_state.json, gradient_check.json and the example slices masks.py saved. No GPU.

    .venv/bin/python reports/multistep_adaptivity__fixed_learned_map_r8/analysis/figures.py \
        --runs /export/scratch/bkadota/multistep_adaptivity__fixed_learned_map_r8/runs --examples /export/scratch/bkadota/multistep_adaptivity__fixed_learned_map_r8/masks_examples.npz
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPORT = Path(__file__).resolve().parents[1]
COLOURS = {'shifted': '#257de0', 'fixed': '#f47230', 'learned': '#00b894'}
WORDS = {'shifted': 'random shift per slice (control)', 'fixed': 'one fixed map', 'learned': 'fixed map + learned per-point map'}
INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
STYLES = ('-', '--', ':')
STEP_COLOURS = ('#0d3b73', '#257de0', '#7db4f0', '#c9e0fa')

plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'savefig.dpi': 160})


def read_curves(run):
    """(validation PSNR, training loss) per epoch from the trainer's log."""
    text = (run / 'train_sequential.log').read_text()
    psnr = [float(v) for v in re.findall(r'\[brain\][^\n]*? PSNR=([\d.]+)', text)]
    loss = [float(v) for v in re.findall(r'Epoch = \[[^\]]*\] TrainLoss = ([\d.e+-]+)', text)]
    return psnr[:len(loss)], loss


def curves(runs, out):
    rows = (('LOUPE', ['L_shifted', 'L_fixed', 'L_learned'], ('s42', 's43', 's44'), 'starting network'),
            ('SeqMRI', ['F_shifted', 'F_fixed', 'F_learned'], ('r1', 'r2'), 'repeat'))
    figure, axes = plt.subplots(2, 2, figsize=(13, 7), constrained_layout=True)
    for row, (sampler, arms, repeats, what) in enumerate(rows):
        for arm in arms:
            version = arm.split('_')[1]
            for repeat, style in zip(repeats, STYLES):
                if not (runs / f'{arm}_{repeat}' / 'train_sequential.log').exists():
                    continue
                for axis, values in zip(axes[row], read_curves(runs / f'{arm}_{repeat}')):
                    axis.plot(np.arange(1, len(values) + 1), values, style, color=COLOURS[version], linewidth=2,
                              label=f'{version}, {what} {repeat}')
        axes[row, 0].set_title(f'{sampler}: validation PSNR (dB, trainer metric)', loc='left')
        axes[row, 1].set_title(f'{sampler}: training loss (L1)', loc='left')
        axes[row, 1].legend(fontsize=9, frameon=False, loc='center left', bbox_to_anchor=(1.01, 0.5))
        for axis in axes[row]:
            axis.axvline(8.5, color=MUTED, linewidth=0.8)
            axis.set_xlabel('fine-tuning epoch (line: every rate x 0.1)')
    figure.savefig(out / 'curves.png')
    plt.close(figure)


def contrasts(result, parts, out):
    shown = [(name, entry) for name, entry in {**result['criteria'], **result['descriptive']}.items()
             if entry['per_repeat_db'] and 'starting network' not in name and 'SeqMRI - LOUPE' not in name]
    for sampler in ('LOUPE', 'SeqMRI'):
        entry = parts[f'{sampler} control with the better draw - control']
        shown.append((f'Not trained: {sampler} shifted, better test-time draw',
                      {'psnr_db': entry, 'per_repeat_db': dict(enumerate(entry['repeats']))}))
    figure, axis = plt.subplots(figsize=(9, 0.62 * len(shown) + 1.5), constrained_layout=True)
    for y, (name, entry) in enumerate(shown):
        low, high = entry['psnr_db']['ci95']
        frozen = name in result['criteria']
        axis.plot([low, high], [y, y], color=INK if frozen else MUTED, linewidth=2)
        axis.plot(list(entry['per_repeat_db'].values()), [y + 0.24] * len(entry['per_repeat_db']), 'o', color='#8ab8ec', markersize=5,
                  markeredgecolor='white', markeredgewidth=0.8)
        axis.plot(entry['psnr_db']['mean'], y, 'o', color=INK if frozen else MUTED, markersize=8, markeredgecolor='white', markeredgewidth=1)
        axis.annotate(f"{entry['psnr_db']['mean']:+.3f}", (high, y), xytext=(8, 0), textcoords='offset points', va='center', fontsize=9)
    axis.axvline(0, color=MUTED, linewidth=1)
    axis.axvline(result['bar_db'], color=MUTED, linewidth=1, linestyle='--')
    axis.annotate('bar for a pass, +0.05 dB', (result['bar_db'], -0.62), xytext=(4, 0), textcoords='offset points', fontsize=8, color=MUTED)
    axis.set_yticks(range(len(shown)), [name for name, _ in shown])
    axis.set_ylim(len(shown) - 0.4, -0.8)
    axis.grid(axis='y', visible=False)
    axis.set_xlabel('PSNR difference (dB), mean and 95% interval over volumes\n(light dots: single repeats)')
    figure.savefig(out / 'contrasts.png')
    plt.close(figure)


def learning_signal(states, checks, out):
    """Left: the loss change per point the training signal predicts, and the measured one. Right: PSNR of the held-out
    training volumes while only LOUPE's map is trained, for each rule."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    names = [(sampler, change) for sampler in ('LOUPE', 'SeqMRI') for change in ('remove', 'add')]
    for x, (sampler, change) in enumerate(names):
        for offset, kind, colour in ((-0.18, 'predicted', '#8ab8ec'), (0.18, 'measured', '#0d3b73')):
            value, low, high = states[sampler][change][f'{kind}_per_point_1e-7']
            left.bar(x + offset, value, width=0.33, color=colour, label={'predicted': 'predicted by the training signal', 'measured': 'measured'}[kind] if x == 0 else None)
            left.plot([x + offset] * 2, [low, high], color=INK, linewidth=1)
            left.annotate(f'{value:+.1f}', (x + offset, max(high, 0)), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=8.5)
    left.axhline(0, color=MUTED, linewidth=1)
    left.set_xticks(range(len(names)), [f"{s}:\n{'remove a sample' if c == 'remove' else 'add a free point'}" for s, c in names], fontsize=8.5)
    left.set_title('Loss change per point (1e-7; above 0 = worse image)', loc='left', fontsize=10)
    left.grid(axis='x', visible=False)
    left.set_ylim(-8.6, 8.6)
    left.legend(frameon=False, fontsize=8.5, ncol=2, loc='lower center')
    rules = {'shifted': ('random shifts, current signal', COLOURS['shifted']), 'fixed': ('fixed map, current signal', COLOURS['fixed']),
             'local10': ('learned map: judged while missing, against its neighbours', COLOURS['learned'])}
    for name, (label, colour) in rules.items():
        curve = checks['LOUPE'][name]['curve']
        steps = [0, *[point['step'] for point in curve]]
        right.plot(steps, [0, *[point['psnr_change_db'] for point in curve]], 'o-', color=colour, linewidth=2, markersize=6, label=label)
        right.fill_between(steps, [0, *[point['ci95'][0] for point in curve]], [0, *[point['ci95'][1] for point in curve]], color=colour,
                           alpha=0.15, linewidth=0)
    right.axhline(0, color=MUTED, linewidth=1)
    right.set_xlabel("training steps of LOUPE's map alone (networks frozen)")
    right.set_title('PSNR change on 16 held-out training volumes (dB)', loc='left', fontsize=10)
    right.legend(frameon=False, fontsize=8.5, loc='lower left')
    figure.savefig(out / 'learning_signal.png')
    plt.close(figure)


def step_image(steps):
    """[H, W, 3]: white where unsampled, the centre and each step's new samples in darker to lighter blues."""
    picture = np.ones((*steps.shape[-2:], 3))
    seen = np.zeros(steps.shape[-2:], bool)
    colours = STEP_COLOURS if len(steps) > 1 else STEP_COLOURS[:1]
    for mask, colour in zip(steps, colours):
        picture[(mask > 0) & ~seen] = matplotlib.colors.to_rgb(colour)
        seen |= mask > 0
    return picture


def masks(examples, out, crop=48):
    panels = [('SeqMRI, start', 'F_blue_s42'), *[(f'SeqMRI, {v}', f'F_{v}_r1') for v in COLOURS], ('LOUPE, start', 'L_blue_s42'),
              *[(f'LOUPE, {v}', f'L_{v}_s42') for v in COLOURS]]
    panels = [(title, run) for title, run in panels if f'{run}__steps' in examples]
    figure, axes = plt.subplots(2, len(panels), figsize=(2.5 * len(panels), 5.6), constrained_layout=True)
    for column, (title, run) in enumerate(panels):
        steps = examples[f'{run}__steps'][1]
        picture, middle = step_image(steps), steps.shape[-1] // 2
        axes[0, column].imshow(picture, interpolation='nearest')
        axes[1, column].imshow(picture[middle - crop:middle + crop, middle - crop:middle + crop], interpolation='nearest')
        axes[0, column].set_title(title, fontsize=10)
        for axis in axes[:, column]:
            axis.set(xticks=[], yticks=[])
            axis.grid(False)
    axes[0, 0].set_ylabel('whole k-space')
    axes[1, 0].set_ylabel(f'central {2 * crop} x {2 * crop}')
    figure.suptitle(f"Masks of {examples['named'][1]}. SeqMRI: darkest = centre and step 1, lightest = step 4", fontsize=10)
    figure.savefig(out / 'masks.png')
    plt.close(figure)


def learned_maps(examples, out):
    runs = [run for run in ('F_learned_r1', 'F_learned_r2', 'L_learned_s42') if f'{run}__learned_map' in examples]
    if not runs:
        return
    figure, axes = plt.subplots(len(runs), 2, figsize=(8.4, 4.1 * len(runs)), constrained_layout=True, squeeze=False)
    limit = max(float(np.percentile(np.abs(examples[f'{run}__learned_map']), 99.5)) for run in runs)
    for row, run in enumerate(runs):
        values = examples[f'{run}__learned_map']
        middle = values.shape[-1] // 2
        axes[row, 0].imshow(values, cmap='RdBu_r', vmin=-limit, vmax=limit, interpolation='nearest')
        shown = axes[row, 1].imshow(values[middle - 48:middle + 48, middle - 48:middle + 48], cmap='RdBu_r', vmin=-limit, vmax=limit,
                                    interpolation='nearest')
        axes[row, 0].set_title(f"{'SeqMRI, repeat ' + run[-1] if run[0] == 'F' else 'LOUPE, network ' + run[-3:]}: whole k-space", fontsize=10)
        axes[row, 1].set_title('central 96 x 96', fontsize=10)
        for axis in axes[row]:
            axis.set(xticks=[], yticks=[])
            axis.grid(False)
        figure.colorbar(shown, ax=axes[row, 1], label='learned map subtracted from the score (logits)')
    figure.suptitle('Learned maps: blue = sampled earlier than under the fixed map, red = later', fontsize=10)
    figure.savefig(out / 'learned_maps.png')
    plt.close(figure)


def recons(examples, out):
    panels = [('start', 'F_blue_s42'), *[(v, f'F_{v}_r1') for v in COLOURS if f'F_{v}_r1__image' in examples]]
    for index, named in enumerate(examples['named']):
        target = examples['target'][index]
        rows, columns = np.where(examples['metric_mask'][index] > 0)
        box = np.s_[max(rows.min() - 6, 0):rows.max() + 6, max(columns.min() - 6, 0):columns.max() + 6]
        top = np.percentile(target[box], 99.7)
        errors = {run: np.abs(examples[f'{run}__image'][index] - target)[box] for _, run in panels}
        error_top = max(np.percentile(error, 99.5) for error in errors.values())
        figure, axes = plt.subplots(2, len(panels) + 1, figsize=(3 * (len(panels) + 1), 7), constrained_layout=True)
        axes[0, 0].imshow(target[box], cmap='gray', vmin=0, vmax=top, interpolation='nearest')
        axes[0, 0].set_title('fully sampled', fontsize=10)
        axes[1, 0].set_visible(False)
        for column, (title, run) in enumerate(panels, start=1):
            axes[0, column].imshow(examples[f'{run}__image'][index][box], cmap='gray', vmin=0, vmax=top, interpolation='nearest')
            axes[0, column].set_title(f"SeqMRI {title}: {examples[f'{run}__psnr'][index]:.2f} dB", fontsize=10)
            shown = axes[1, column].imshow(errors[run], cmap='magma', vmin=0, vmax=error_top, interpolation='nearest')
        axes[1, 1].set_ylabel('absolute error')
        figure.colorbar(shown, ax=axes[:, -1], shrink=0.45, anchor=(0, 0.1), label='absolute error')
        for axis in axes.flat:
            axis.set(xticks=[], yticks=[])
            axis.grid(False)
        figure.suptitle(f'{named}, R = 8', fontsize=10)
        figure.savefig(out / f'recon_{index}.png')
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--examples', type=Path, required=True)
    args = parser.parse_args()
    out = REPORT / 'figures'
    out.mkdir(exist_ok=True)
    curves(args.runs.expanduser(), out)
    contrasts(json.loads((REPORT / 'contrasts_dev.json').read_text()), json.loads((REPORT / 'parts.json').read_text())['contrasts'], out)
    learning_signal(json.loads((REPORT / 'value_by_state.json').read_text()), json.loads((REPORT / 'gradient_check.json').read_text()), out)
    examples = np.load(args.examples)
    masks(examples, out)
    learned_maps(examples, out)
    recons(examples, out)


if __name__ == '__main__':
    main()
