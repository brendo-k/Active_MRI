"""Figures: training curves, the criteria, the per-cascade readouts, every cascade's image, reconstructions with error
maps and evaluation masks, and the learned LOUPE maps.

Reads results/curves.csv (curves.py), criteria.json, contrasts.json, cascade_summary.csv, masks.json (compare.py),
EXP_DIR/scores/cascade_images.npz (cascade_images.py), the saved val outputs and evaluation masks of every arm and the
reference images (targets, metric masks; parked scorer), the outline supports and the learned maps (compare.py).

    python reports/sense_mask__cascade_supervision_r8/analysis/figures.py
"""
import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import (COLOURS, EXP_DIR, FIGURES, GROUPS, LABELS, PROTOCOLS, RESULTS, REUSED, SEEDS, arm,  # noqa: E402
                    image_file, reference_file, slices)

SUPPORTS = REUSED['outline_region'][0] / 'scores' / 'supports.npz'
STYLE = {'null_region': '-', 'outline_region': '-', 'null_cascade': '--', 'outline_cascade': '--'}
SHORT = {'null_region': 'null, output loss', 'outline_region': 'outline, output loss',
         'null_cascade': 'null, every-cascade loss', 'outline_cascade': 'outline, every-cascade loss'}


def plot_curves():
    table = pd.read_csv(RESULTS / 'curves.csv', keep_default_na=False, na_values=[''])
    table['group'] = table.arm.str.rsplit('_s', n=1).str[0]
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5))
    panels = [('final_loss', "training L1 of the output (the controls' whole loss)", False),
              ('val/brain/PSNR', "val PSNR, brain (dB), trainer's val subset", True),
              ('val/knee/PSNR', "val PSNR, knee (dB), trainer's val subset", True),
              ('val/SSIM_Masked', "val SSIM in metric mask, trainer's val subset", True),
              ('reconstructor_norm_median', 'median reconstructor gradient norm (before clip)', False)]
    for ax, (column, title, validated) in zip(axes.flat, panels):
        for name, group in table.groupby('arm'):
            kind = group.group.iloc[0]
            data = group.dropna(subset=[column]) if validated else group
            ax.plot(data.epoch + 1, data[column], color=COLOURS[kind], ls=STYLE[kind], marker='o' if validated else None,
                    ms=3, alpha=0.85, label=SHORT[kind] if name.endswith('s42') else None)
        ax.axvspan(0, 12, color='0.92', zorder=0)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel('epoch')
    axes[0][0].set_yscale('log')
    axes[0][0].legend(fontsize=8)
    ax = axes[1][2]
    cascade = table[table.group.str.endswith('_cascade')]
    for index in range(1, 6):
        mean = cascade.groupby(['group', 'epoch'])[f'cascade_loss_c{index}'].mean()
        for kind in ('null_cascade', 'outline_cascade'):
            ax.plot(mean[kind].index + 1, mean[kind].values, color=plt.cm.viridis(index / 6), ls=STYLE[kind] if kind == 'null_cascade' else ':',
                    label=f'cascade {index}' if kind == 'null_cascade' else None)
    final = cascade.groupby(['group', 'epoch']).final_loss.mean()
    for kind in ('null_cascade', 'outline_cascade'):
        ax.plot(final[kind].index + 1, final[kind].values, color='k', ls='--' if kind == 'null_cascade' else ':',
                label='output (cascade 6)' if kind == 'null_cascade' else None)
    ax.set_yscale('log')
    ax.set_xlabel('epoch')
    ax.set_title('every-cascade arms: training L1 of each cascade, mean of 3 seeds\n(dashed null maps, dotted outline maps)', fontsize=9)
    ax.legend(fontsize=7, ncol=2)
    fig.suptitle('12 runs (3 seeds per arm, L1 inside the metric mask); solid: output loss, dashed: every-cascade loss; '
                 'grey: flat-mask warm-up epochs', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / 'training_curves.png', dpi=100)
    plt.close(fig)


def plot_criteria():
    contrasts = json.loads((RESULTS / 'contrasts.json').read_text())
    criteria = json.loads((RESULTS / 'criteria.json').read_text())
    panels = (('gain_null', 'gain, null maps\n(null_cascade - null_region)', COLOURS['null_cascade']),
              ('gain_outline', 'gain, outline maps\n(outline_cascade - outline_region)', COLOURS['outline_cascade']),
              ('interaction', 'interaction\n(outline gain - null gain)', '#805ad5'),
              ('support_cost_region', 'support cost, output loss\n(outline_region - null_region)', COLOURS['outline_region']),
              ('support_cost_cascade', 'support cost, every-cascade loss\n(outline_cascade - null_cascade)', '#68d391'))
    fig, ax = plt.subplots(figsize=(16, 5.5))
    protocols = ('pooled', *PROTOCOLS)
    width = 0.16
    for index, protocol in enumerate(protocols):
        values = contrasts[protocol]['psnr_trainer']
        for shift, (name, label, colour) in enumerate(panels):
            per_seed = [values[name]['per_seed'][str(seed)] for seed in SEEDS]
            x = index + (shift - 2) * width
            ax.bar(x, np.mean(per_seed), width * 0.92, color=colour, alpha=0.85, label=label if index == 0 else None)
            ax.scatter([x] * 3, per_seed, color='k', s=10, zorder=3)
        spread = contrasts[protocol]['null_region_seed_spread_db']
        ax.fill_between([index - 0.45, index + 0.45], -spread / 2, spread / 2, color='0.88', zorder=0)
    ax.axhline(0, color='k', lw=0.8)
    for bar in (0.05, -0.05):
        ax.axhline(bar, color='k', ls=':', lw=0.8)
    ax.set_xticks(range(len(protocols)), protocols)
    ax.set_ylabel('trainer-region PSNR difference (dB); dots = seeds')
    outcome = '; '.join(f'{row}: {value}' for row, value in criteria['row_outcomes'].items())
    ax.set_title(f'frozen criteria (pooled): {outcome}\ndotted: +-0.05 dB bars; grey band: null_region seed range '
                 '(centred on 0)', fontsize=9)
    ax.legend(fontsize=8, ncol=5, loc='lower center')
    fig.tight_layout()
    fig.savefig(FIGURES / 'criteria.png', dpi=100)
    plt.close(fig)


def plot_cascades():
    table = pd.read_csv(RESULTS / 'cascade_summary.csv', keep_default_na=False, na_values=[''])
    panels = (('T_psnr', 'PSNR in metric mask (dB)', 'mean'), ('T_psnr_fit', 'PSNR after a brightness fit (dB)', 'mean'),
              ('K_gain', 'brightness: mean decode / mean target, kept region', 'mean'),
              ('out_vs_input', 'coil energy outside the outline / input energy there', 'median'),
              ('rim_vs_input', 'coil energy in the unscored rim / input energy there', 'median'))
    protocols = ('pooled', *PROTOCOLS)
    fig, axes = plt.subplots(len(protocols), len(panels), figsize=(22, 4 * len(protocols)))
    for row, protocol in enumerate(protocols):
        chosen = table[table.protocol == protocol]
        for column, (readout, title, statistic) in enumerate(panels):
            ax = axes[row][column]
            for kind in GROUPS:
                group = chosen[chosen.group == kind]
                for seed, runs in group.groupby('seed'):
                    ax.plot(runs.cascade, runs[readout], color=COLOURS[kind], ls=STYLE[kind], marker='o', ms=3, alpha=0.8,
                            label=SHORT[kind] if seed == SEEDS[0] else None)
            if readout in ('K_gain', 'out_vs_input', 'rim_vs_input'):
                ax.axhline(1, color='k', lw=0.6)
            if readout in ('out_vs_input', 'rim_vs_input'):
                ax.set_yscale('log')
            ax.set_title(f'{protocol}: {title}\n(slice {statistic}, one line per seed)', fontsize=8)
            ax.set_xlabel('cascade (0 = zero-filled input, 6 = output)')
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / 'cascades.png', dpi=80)
    plt.close(fig)


def gamma(image, vmax):
    return np.sqrt(np.clip(image / vmax, 0, 1))


def plot_cascade_images():
    data = np.load(EXP_DIR / 'scores' / 'cascade_images.npz')
    reference = np.load(reference_file())
    keys = list(reference['keys'])
    names = list(data['arms'])
    for slice_index, key in enumerate(data['keys']):
        index = keys.index(key)
        target = reference['target'][index].astype(float)
        metric = reference['trainer_mask'][index]
        vmax = np.percentile(target[metric], 99.5)
        cascades = data['decode'].shape[2]
        fig, axes = plt.subplots(2 * len(names), cascades + 1, figsize=(2.4 * (cascades + 1), 4.9 * len(names)))
        for row, name in enumerate(names):
            kind = name.rsplit('_s', 1)[0]
            top, bottom = axes[2 * row], axes[2 * row + 1]
            top[0].imshow(gamma(target, vmax), cmap='gray', vmin=0, vmax=1)
            top[0].set_title(f'target\n{SHORT[kind]}', fontsize=7)
            bottom[0].imshow(data['mask'][row, slice_index], cmap='gray', vmin=0, vmax=1)
            bottom[0].set_title('evaluation mask (k-space)', fontsize=7)
            for c in range(cascades):
                image = data['decode'][row, slice_index, c].astype(float)
                error = np.abs(image - target)
                psnr = 10 * np.log10(target.max() ** 2 / np.mean(error[metric] ** 2))
                top[c + 1].imshow(gamma(image, vmax), cmap='gray', vmin=0, vmax=1)
                top[c + 1].set_title(f'cascade {c}{" (input)" if c == 0 else " (output)" if c == cascades - 1 else ""}\n'
                                     f'{psnr:.1f} dB in metric mask', fontsize=7)
                bottom[c + 1].imshow(error * metric, cmap='inferno', vmin=0, vmax=vmax / 4)
                bottom[c + 1].set_title('|error| in metric mask (x4)', fontsize=7)
        for ax in axes.flat:
            ax.axis('off')
        fig.suptitle(f'{key}: every cascade decoded with the output step, seed 42 (sqrt display, same window per row)',
                     fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        fig.savefig(FIGURES / f'cascade_images_{PROTOCOLS[slice_index]}.png', dpi=70)
        plt.close(fig)


def median_slice(values, chosen):
    ordered = values[chosen].sort_values()
    return ordered.index[len(ordered) // 2]


def plot_recons(seed=42):
    reference = np.load(reference_file())
    keys = list(reference['keys'])
    outline = np.load(SUPPORTS)['outline']
    names = [arm(kind, seed) for kind in GROUPS]
    scores = {name: slices(name) for name in names}
    outputs, masks = {}, {}
    for name in names:
        data = np.load(image_file(name))
        assert list(data['keys']) == keys, name
        outputs[name], masks[name] = data['output'], data['mask']
    gain = scores[arm('null_cascade', seed)].trainer_psnr - scores[arm('null_region', seed)].trainer_psnr
    condition = scores[names[0]].condition
    chosen = [(f'{p}, median null gain', median_slice(gain, condition == p)) for p in PROTOCOLS]
    fig, axes = plt.subplots(3 * len(chosen), len(names) + 1, figsize=(4 * (len(names) + 1), 12 * len(chosen)))
    for block, (title, key) in enumerate(chosen):
        index = keys.index(key)
        target = reference['target'][index].astype(float)
        metric = reference['trainer_mask'][index]
        vmax = np.percentile(target[metric], 99.5)
        top, middle, bottom = axes[3 * block], axes[3 * block + 1], axes[3 * block + 2]
        top[0].imshow(gamma(target, vmax), cmap='gray', vmin=0, vmax=1)
        top[0].contour(metric.astype(float), levels=[0.5], colors=['#ecc94b'], linewidths=0.8)
        top[0].contour(outline[index].astype(float), levels=[0.5], colors=['#48bb78'], linewidths=0.8)
        top[0].set_title(f'{title}\n{key.replace("file_brain_", "").replace("file_", "")}\n'
                         'target; yellow metric mask, green outline', fontsize=8)
        middle[0].axis('off')
        bottom[0].axis('off')
        for column, name in enumerate(names, start=1):
            kind = name.rsplit('_s', 1)[0]
            output = outputs[name][index].astype(float)
            top[column].imshow(gamma(output, vmax), cmap='gray', vmin=0, vmax=1)
            top[column].set_title(f'{SHORT[kind]}\n{scores[name].trainer_psnr[key]:.2f} dB in metric mask, seed {seed}',
                                  fontsize=8)
            middle[column].imshow(np.abs(output - target) * metric, cmap='inferno', vmin=0, vmax=vmax / 4)
            middle[column].set_title('|error| in metric mask (x4)', fontsize=8)
            bottom[column].imshow(masks[name][index], cmap='gray', vmin=0, vmax=1)
            bottom[column].set_title(f'evaluation mask, {masks[name][index].mean():.3f} of the grid', fontsize=8)
        for ax in list(top) + list(middle) + list(bottom):
            ax.axis('off')
    fig.tight_layout()
    fig.savefig(FIGURES / 'reconstructions.png', dpi=70)
    plt.close(fig)


def plot_masks():
    maps = np.load(EXP_DIR / 'scores' / 'probability_maps.npz')
    mean = {kind: np.mean([maps[arm(kind, seed)] for seed in SEEDS], axis=0) for kind in GROUPS}
    fig, axes = plt.subplots(1, 6, figsize=(28, 5))
    for ax, kind in zip(axes, GROUPS):
        image = ax.imshow(mean[kind], cmap='viridis', vmin=0, vmax=1)
        ax.set_title(f'learned p, mean of 3 seeds:\n{LABELS[kind]}', fontsize=8)
        fig.colorbar(image, ax=ax, fraction=0.046)
    for ax, maps_kind in zip(axes[4:], ('null', 'outline')):
        image = ax.imshow(mean[f'{maps_kind}_cascade'] - mean[f'{maps_kind}_region'], cmap='RdBu_r', vmin=-0.5, vmax=0.5)
        ax.set_title(f'p({maps_kind}_cascade) - p({maps_kind}_region)', fontsize=8)
        fig.colorbar(image, ax=ax, fraction=0.046)
    for ax in axes:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(FIGURES / 'masks.png', dpi=80)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    plot_curves()
    plot_criteria()
    plot_cascades()
    plot_cascade_images()
    plot_recons()
    plot_masks()


if __name__ == '__main__':
    main()
