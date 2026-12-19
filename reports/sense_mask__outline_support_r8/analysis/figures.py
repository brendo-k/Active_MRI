"""Figures: training curves, the criteria and the gap split, reconstructions with error maps, the supports, the learned
masks, and the kept-region offset by scanner.

Reads results/curves.csv (curves.py), criteria.json, contrasts.json, decomposition.json, offset.json (compare.py),
results/screen_slices.csv (screen.py), the saved val outputs of every arm and the reference images (targets, metric
masks, 0.1 supports; parked scorer), the production supports (screen.py) and the learned maps (compare.py).

    python reports/sense_mask__outline_support_r8/analysis/figures.py
"""
import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import (COLOURS, FIGURES, LABELS, METHODS, OUTLINE_EXP_DIR, PROTOCOLS, RESULTS, SEEDS, SUPPORTS,  # noqa: E402
                    arm, image_file, reference_file, slices)
from rules import CURRENT  # noqa: E402

SUPPORT_COLOURS = {'metric mask': '#ecc94b', '0.1 support': '#e53e3e', 'outline': '#48bb78'}


def plot_curves():
    table = pd.read_csv(RESULTS / 'curves.csv', keep_default_na=False, na_values=[''])
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    panels = [('train_loss', 'training loss (L1 inside the metric mask)', False),
              ('val/brain/PSNR', "val PSNR, brain (dB), trainer's val subset", True),
              ('val/knee/PSNR', "val PSNR, knee (dB), trainer's val subset", True),
              ('val/SSIM_Masked', "val SSIM in metric mask, trainer's val subset", True),
              ('reconstructor_norm_median', 'median reconstructor gradient norm (before clip)', False),
              ('sensetivity_net_norm_median', 'median sensitivity-net gradient norm (before clip)', False)]
    for ax, (column, title, validated) in zip(axes.flat, panels):
        for name, group in table.groupby('arm'):
            method = name.split('_')[0]
            data = group.dropna(subset=[column]) if validated else group
            ax.plot(data.epoch + 1, data[column], color=COLOURS[method], marker='o' if validated else None, ms=3,
                    alpha=0.85, label=LABELS[method] if name.endswith('s42') else None)
        ax.axvspan(0, 12, color='0.92', zorder=0)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel('epoch')
    axes[0][0].set_yscale('log')
    axes[0][0].legend(fontsize=8)
    fig.suptitle('9 runs (3 seeds per arm, L1 inside the metric mask); grey: random-mask warm-up epochs', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / 'training_curves.png', dpi=100)
    plt.close(fig)


def plot_criteria():
    contrasts = json.loads((RESULTS / 'contrasts.json').read_text())
    criteria = json.loads((RESULTS / 'criteria.json').read_text())
    parts = json.loads((RESULTS / 'decomposition.json').read_text())['fixed_0.1_regions']
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    pairs = (('outline_minus_null', 'outline - null', COLOURS['outline']), ('pre_minus_null', 'pre - null', COLOURS['pre']),
             ('outline_minus_pre', 'outline - pre', '#805ad5'))
    for index, protocol in enumerate(PROTOCOLS):
        per_seed = contrasts[protocol]['psnr_trainer']['per_seed']
        for shift, (name, label, colour) in enumerate(pairs):
            values = [per_seed[str(seed)][name] for seed in SEEDS]
            x = index + (shift - 1) * 0.27
            axes[0].bar(x, np.mean(values), 0.25, color=colour, alpha=0.75, label=label if index == 0 else None)
            axes[0].scatter([x] * 3, values, color='k', s=10, zorder=3)
        spread = contrasts[protocol]['null_seed_spread_db']
        axes[0].fill_between([index - 0.42, index + 0.42], -spread / 2, spread / 2, color='0.85', zorder=0)
    axes[0].axhline(0, color='k', lw=0.8)
    axes[0].plot([0.6, 1.4], [0.5, 0.5], 'k--', lw=0.8)
    axes[0].text(1.42, 0.5, 'M bar (+0.5, outline - pre)', fontsize=7, va='center')
    axes[0].axhline(-0.05, color='k', ls=':', lw=0.8)
    axes[0].set_xticks(range(len(PROTOCOLS)), PROTOCOLS)
    axes[0].set_ylabel('PSNR difference in metric mask (dB); dots = seeds')
    axes[0].legend(fontsize=8, loc='lower left')
    axes[0].set_title(f'PSNR criteria: {criteria["outcome_from_psnr_criteria"]} (valid only if the knee-PDFS SSIM clause is '
                      f'waived; see criteria.json)\ndotted: -0.05 dB; grey band: null_region seed spread', fontsize=9)
    for index, protocol in enumerate(PROTOCOLS):
        for shift, (name, label, colour) in enumerate(pairs[:2]):
            mean = parts[name][protocol]['mean']
            x = index + (shift - 0.5) * 0.36
            axes[1].bar(x, mean['kept_part'], 0.34, color=colour, alpha=0.9, label=f'{label}: kept part' if index == 0 else None)
            axes[1].bar(x, mean['cut_part'], 0.34, bottom=min(mean['kept_part'], 0), color=colour, alpha=0.35, hatch='//',
                        label=f'{label}: cut part' if index == 0 else None)
    axes[1].axhline(0, color='k', lw=0.8)
    axes[1].set_xticks(range(len(PROTOCOLS)), PROTOCOLS)
    axes[1].set_ylabel('dB (mean of 3 seeds)')
    axes[1].set_title('gap to null split on the fixed 0.1 regions: kept = metric mask inside the 0.1 support, cut = outside',
                      fontsize=9)
    axes[1].legend(fontsize=8, loc='lower left')
    fig.tight_layout()
    fig.savefig(FIGURES / 'criteria.png', dpi=100)
    plt.close(fig)


def gamma(image, vmax):
    return np.sqrt(np.clip(image / vmax, 0, 1))


def contours(ax, masks):
    for name, mask in masks.items():
        ax.contour(mask.astype(float), levels=[0.5], colors=[SUPPORT_COLOURS[name]], linewidths=0.8)


def median_slice(values, chosen):
    ordered = values[chosen].sort_values()
    return ordered.index[len(ordered) // 2]


def plot_recons(seed=42):
    reference = np.load(reference_file())
    keys = list(reference['keys'])
    outline = np.load(SUPPORTS)['outline']
    scores = {m: slices(arm(m, seed)) for m in METHODS}
    outputs = {}
    for m in METHODS:
        data = np.load(image_file(arm(m, seed)))
        assert list(data['keys']) == keys, m
        outputs[m] = data['output']
    gain = scores['outline'].trainer_psnr - scores['pre'].trainer_psnr
    chosen = [(f'{p}, median outline - pre', median_slice(gain, scores['null'].condition == p)) for p in PROTOCOLS]
    fig, axes = plt.subplots(2 * len(chosen), 4, figsize=(16, 8 * len(chosen)))
    for block, (title, key) in enumerate(chosen):
        index = keys.index(key)
        target = reference['target'][index].astype(float)
        metric = reference['trainer_mask'][index]
        masks = {'metric mask': metric, '0.1 support': reference['pre_support'][index], 'outline': outline[index]}
        vmax = np.percentile(target[metric], 99.5)
        top, bottom = axes[2 * block], axes[2 * block + 1]
        top[0].imshow(gamma(target, vmax), cmap='gray', vmin=0, vmax=1)
        contours(top[0], masks)
        top[0].set_title(f'{title}\n{key.replace("file_brain_", "").replace("file_", "")}\ntarget (sqrt display)', fontsize=8)
        bottom[0].imshow(metric.astype(float) + masks['0.1 support'] + masks['outline'], cmap='gray', vmin=0, vmax=3)
        contours(bottom[0], masks)
        bottom[0].set_title('yellow metric mask, red 0.1 support,\ngreen outline support', fontsize=8)
        for column, m in enumerate(METHODS, start=1):
            output = outputs[m][index].astype(float)
            top[column].imshow(gamma(output, vmax), cmap='gray', vmin=0, vmax=1)
            top[column].set_title(f'{m}: {LABELS[m]}\n{scores[m].trainer_psnr[key]:.2f} dB in metric mask, seed {seed}', fontsize=8)
            bottom[column].imshow(np.abs(output - target) * metric, cmap='inferno', vmin=0, vmax=vmax / 4)
            contours(bottom[column], {'0.1 support': masks['0.1 support'], 'outline': masks['outline']})
            bottom[column].set_title(f'{m}: |error| in metric mask (x4)', fontsize=8)
        for ax in list(top) + list(bottom):
            ax.axis('off')
    fig.tight_layout()
    fig.savefig(FIGURES / 'reconstructions.png', dpi=80)
    plt.close(fig)


def plot_supports():
    reference = np.load(reference_file())
    keys = list(reference['keys'])
    outline = np.load(SUPPORTS)['outline']
    screen = pd.read_csv(RESULTS / 'screen_slices.csv', keep_default_na=False)
    current = screen[screen.rule == CURRENT].set_index('key')
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for column, protocol in enumerate(PROTOCOLS):
        rows = current[current.condition == protocol]
        picks = (('median cut by the 0.1 support', rows.cut_cost_mean.sort_values().index[len(rows) // 2]),
                 ('largest cut by the 0.1 support', rows.cut_cost_mean.idxmin()))
        for row, (title, key) in enumerate(picks):
            index = keys.index(key)
            target = reference['target'][index].astype(float)
            metric = reference['trainer_mask'][index]
            ax = axes[row][column]
            ax.imshow(gamma(target, np.percentile(target[metric], 99.5)), cmap='gray', vmin=0, vmax=1)
            contours(ax, {'metric mask': metric, '0.1 support': reference['pre_support'][index], 'outline': outline[index]})
            ax.set_title(f'{protocol}: {title}\n{key.replace("file_brain_", "").replace("file_", "")}; '
                         f'screen cut cost {rows.cut_cost_mean[key]:+.2f} dB (0.1)', fontsize=8)
            ax.axis('off')
    fig.suptitle('supports on val targets (sqrt display): yellow = metric mask (needs the fully sampled data), '
                 'red = 0.1 threshold, green = outline (both from the 10 x 10 centre)', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / 'supports.png', dpi=80)
    plt.close(fig)


def plot_masks():
    maps = np.load(OUTLINE_EXP_DIR / 'scores' / 'probability_maps.npz')
    mean = {m: np.mean([maps[arm(m, seed)] for seed in SEEDS], axis=0) for m in METHODS}
    fig, axes = plt.subplots(1, 5, figsize=(24, 5))
    for ax, m in zip(axes, METHODS):
        image = ax.imshow(mean[m], cmap='viridis', vmin=0, vmax=1)
        ax.set_title(f'learned p, mean of 3 seeds:\n{LABELS[m]}', fontsize=9)
        fig.colorbar(image, ax=ax, fraction=0.046)
    for ax, other in zip(axes[3:], ('null', 'pre')):
        image = ax.imshow(mean['outline'] - mean[other], cmap='RdBu_r', vmin=-0.5, vmax=0.5)
        ax.set_title(f'p(outline) - p({other})', fontsize=9)
        fig.colorbar(image, ax=ax, fraction=0.046)
    for ax in axes:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(FIGURES / 'masks.png', dpi=80)
    plt.close(fig)


def plot_offset():
    offset = json.loads((RESULTS / 'offset.json').read_text())
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    for ax, protocol in zip(axes, PROTOCOLS):
        strata = pd.DataFrame(offset[protocol]['by_scanner'])
        x = np.arange(len(strata))
        for shift, m in enumerate(('pre', 'outline')):
            ax.bar(x + (shift - 0.5) * 0.38, 1e3 * strata[f'd_{m}'], 0.36, color=COLOURS[m], label=f'{m} - null')
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xticks(x, [f'{s}\n{n} sl, noise {1e3 * f:.1f}e-3' for s, n, f in
                          zip(strata.stratum, strata.slices, strata.noise_floor_median)], fontsize=7)
        ax.set_ylabel('kept-region offset change vs null (x 1e-3 of peak)')
        ax.set_title(f'{protocol}: brightness offset inside the 0.1 support, pooled seeds', fontsize=9)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / 'offset_by_scanner.png', dpi=100)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    plot_curves()
    plot_criteria()
    plot_recons()
    plot_supports()
    plot_masks()
    plot_offset()


if __name__ == '__main__':
    main()
