"""Figures: training curves and gradient norms, reconstructions with error maps, learned masks, the criteria.

Reads results/curves.csv (curves.py), results/contrasts.json and criteria.json (compare.py), the saved outputs of every
arm (score.py: <scores>/<arm>_images.npz), the parked report's reference images (targets, metric masks, supports) and
EXP_DIR/scores/probability_maps.npz (compare.py).

    python reports/sense_mask__loss_region_r8/analysis/figures.py
"""
import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import (COLOURS, EXP_DIR, FIGURES, LABELS, PARKED_EXP_DIR, PROTOCOLS, RESULTS, SEEDS,  # noqa: E402
                    image_file, slices)

CELLS = ('null_whole', 'pre_whole', 'null_region', 'pre_region')
BIOGRAPH = ('file_brain_AXFLAIR_209_6001370.h5', 'file_brain_AXFLAIR_209_6001399.h5')


def plot_curves():
    table = pd.read_csv(RESULTS / 'curves.csv', keep_default_na=False, na_values=[''])
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    panels = [('train_loss', 'training loss (L1; region arms: inside the metric mask)', False),
              ('val/PSNR_Masked', "val PSNR in metric mask (dB), trainer's val subset", True),
              ('val/SSIM_Masked', "val SSIM in metric mask, trainer's val subset", True),
              ('reconstructor_norm_median', 'median reconstructor gradient norm (before clip)', False),
              ('sensetivity_net_norm_median', 'median sensitivity-net gradient norm (before clip)', False),
              ('clipped_share', 'share of steps clipped (non-sampler norm > 1.0)', False)]
    for ax, (column, title, validated) in zip(axes.flat, panels):
        for arm, group in table.groupby('arm'):
            cell = arm.rsplit('_', 1)[0]
            data = group.dropna(subset=[column]) if validated else group
            ax.plot(data.epoch + 1, data[column], color=COLOURS[cell], marker='o' if validated else None, ms=3,
                    alpha=0.85, label=LABELS[cell] if arm.endswith('s42') else None)
        ax.axvspan(0, 12, color='0.92', zorder=0)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel('epoch')
    axes[0][0].set_yscale('log')
    axes[0][0].legend(fontsize=8)
    fig.suptitle('12 runs (3 seeds per arm); grey: random-mask warm-up epochs', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / 'training_curves.png', dpi=100)
    plt.close(fig)


def gamma(image, vmax):
    return np.sqrt(np.clip(image / vmax, 0, 1))


def median_slice(diff, frame, condition, exclude=()):
    chosen = frame[(frame.condition == condition) & ~frame.fname.isin(exclude)].index
    ordered = diff[chosen].sort_values()
    return ordered.index[len(ordered) // 2]


def plot_recons(seed=42):
    reference = np.load(PARKED_EXP_DIR / 'scores' / 'reference_images.npz')
    keys = list(reference['keys'])
    arms = {cell: f'{cell}_s{seed}' for cell in CELLS}
    scores = {cell: slices(arm) for cell, arm in arms.items()}
    outputs = {}
    for cell, arm in arms.items():
        data = np.load(image_file(arm))
        assert list(data['keys']) == keys, arm
        outputs[cell] = data['output']
    interaction = ((scores['pre_region'].trainer_psnr - scores['null_region'].trainer_psnr)
                   - (scores['pre_whole'].trainer_psnr - scores['null_whole'].trainer_psnr))
    base = scores['null_whole']
    chosen = [('brain, median interaction', median_slice(interaction, base, 'brain', BIOGRAPH)),
              ('brain, Biograph mMR', median_slice(interaction, base[base.fname.isin(BIOGRAPH)], 'brain')),
              ('knee-PD, median interaction', median_slice(interaction, base, 'knee-PD'))]
    fig, axes = plt.subplots(2 * len(chosen), 5, figsize=(17, 6.6 * len(chosen)))
    for block, (title, key) in enumerate(chosen):
        index = keys.index(key)
        target = reference['target'][index].astype(float)
        metric = reference['trainer_mask'][index]
        support = reference['pre_support'][index]
        vmax = np.percentile(target[metric], 99.5)
        top, bottom = axes[2 * block], axes[2 * block + 1]
        top[0].imshow(gamma(target, vmax), cmap='gray', vmin=0, vmax=1)
        top[0].set_title(f'{title}\n{key.replace("file_brain_", "").replace("file_", "")}\n'
                         'target (fully sampled RSS); top rows: sqrt display, shows background', fontsize=8)
        bottom[0].imshow(support.astype(float) + metric, cmap='gray', vmin=0, vmax=2)
        bottom[0].set_title('white: pre support; grey: metric mask only', fontsize=8)
        for column, cell in enumerate(CELLS, start=1):
            output = outputs[cell][index].astype(float)
            psnr = scores[cell].trainer_psnr[key]
            top[column].imshow(gamma(output, vmax), cmap='gray', vmin=0, vmax=1)
            top[column].set_title(f'{LABELS[cell]}\n{psnr:.1f} dB in metric mask',
                                  fontsize=8)
            bottom[column].imshow(np.abs(output - target) * metric, cmap='gray', vmin=0, vmax=vmax / 4)
            bottom[column].set_title(f'|error| in metric mask (x4): {cell}', fontsize=8)
        for ax in list(top) + list(bottom):
            ax.axis('off')
    fig.tight_layout()
    fig.savefig(FIGURES / 'reconstructions.png', dpi=80)
    plt.close(fig)


def plot_masks():
    maps = np.load(EXP_DIR / 'scores' / 'probability_maps.npz')
    mean = {cell: np.mean([maps[f'{cell}_s{seed}'] for seed in SEEDS], axis=0) for cell in CELLS}
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    for ax, cell in zip([axes[0][0], axes[0][1], axes[1][0], axes[1][1]], CELLS):
        image = ax.imshow(mean[cell], cmap='viridis', vmin=0, vmax=1)
        ax.set_title(f'learned p, mean of 3 seeds:\n{LABELS[cell]}', fontsize=9)
        fig.colorbar(image, ax=ax, fraction=0.046)
    for ax, loss in zip((axes[0][2], axes[1][2]), ('whole', 'region')):
        image = ax.imshow(mean[f'pre_{loss}'] - mean[f'null_{loss}'], cmap='RdBu_r', vmin=-0.5, vmax=0.5)
        ax.set_title(f'p(pre) - p(null), {loss} loss', fontsize=9)
        fig.colorbar(image, ax=ax, fraction=0.046)
    for ax in axes.flat:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(FIGURES / 'masks.png', dpi=80)
    plt.close(fig)


def plot_criteria():
    contrasts = json.loads((RESULTS / 'contrasts.json').read_text())
    criteria = json.loads((RESULTS / 'criteria.json').read_text())
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for index, protocol in enumerate(PROTOCOLS):
        per_seed = contrasts[protocol]['psnr_trainer']
        for shift, (name, label, colour) in enumerate((('pre_minus_null_whole', 'pre - null, whole loss', '#c05621'),
                                                       ('pre_minus_null_region', 'pre - null, region loss', '#f6ad55'),
                                                       ('region_minus_whole_null', 'null: region - whole loss',
                                                        '#2b6cb0'))):
            values = [per_seed[str(seed)][name] for seed in SEEDS]
            x = index + (shift - 1) * 0.27
            axes[0].bar(x, np.mean(values), 0.25, color=colour, alpha=0.7, label=label if index == 0 else None)
            axes[0].scatter([x] * 3, values, color='k', s=10, zorder=3)
    axes[0].axhline(0, color='k', lw=0.8)
    axes[0].set_xticks(range(len(PROTOCOLS)), PROTOCOLS)
    axes[0].set_ylabel('PSNR difference in metric mask (dB); dots = seeds')
    axes[0].legend(fontsize=8)
    axes[0].set_title('map cost under each loss, and the loss effect on the control', fontsize=9)

    s2 = criteria['S2']['per_seed']
    axes[1].bar([str(seed) for seed in SEEDS], [s2[str(seed)] for seed in SEEDS], color='#805ad5', alpha=0.8)
    axes[1].axhline(2.0, color='k', ls='--', lw=0.8)
    axes[1].set_title(f'S2: brain interaction per seed (bar +2.0 dB): {"met" if criteria["S2"]["met"] else "not met"}',
                      fontsize=9)
    axes[1].set_ylabel('(pre - null)_region - (pre - null)_whole (dB)')
    axes[1].set_xlabel('seed')

    leak = {cell: contrasts['brain']['cells_mean'][cell]['beyond_extent'] for cell in CELLS}
    s1 = criteria['S1']['per_seed']
    axes[2].bar(range(4), [100 * leak[cell] for cell in CELLS], color=[COLOURS[cell] for cell in CELLS])
    axes[2].scatter([3] * 3, [100 * s1[str(seed)] for seed in SEEDS], color='k', s=12, zorder=3)
    axes[2].axhline(1.0, color='k', ls='--', lw=0.8)
    axes[2].set_xticks(range(4), [cell.replace('_', '\n') for cell in CELLS])
    axes[2].set_ylabel('coil-image energy beyond acquired extent (%)')
    axes[2].set_title(f'S1: brain leak (bar 1%; dots = pre_region seeds): {"met" if criteria["S1"]["met"] else "not met"}',
                      fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / 'criteria.png', dpi=100)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    plot_curves()
    plot_recons()
    plot_masks()
    plot_criteria()


if __name__ == '__main__':
    main()
