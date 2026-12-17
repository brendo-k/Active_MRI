"""Figures for the diagnostics of why pre_network costs dB: error and brightness against distance to the support edge,
the mask swap, and one brain slice with a window that shows the background.

Reads results/edge_profile.csv (edge_profile.py), results/swap_s*_slices.json (swap.py) and the saved val images in
EXP_DIR/scores (score.py).

    python reports/sense_mask__support_maps_loupe_r8/analysis/diagnostic_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from figures import BIOGRAPH, COLOURS, EXP_DIR, FIGURES, LABELS, RESULTS, SEEDS  # noqa: E402

PANELS = (('brain', 'other', 'Brain FLAIR (Biograph mMR excluded)'), ('knee-PD', 'other', 'Knee PD'),
          ('knee-PDFS', 'other', 'Knee PDFS (Biograph mMR excluded)'))
EXAMPLE_SEED = 43
DECODES = (('null_net_null_mask', 'null network, null mask'), ('null_net_pre_mask', 'null network, pre mask'),
           ('pre_net_pre_mask', 'pre network, pre mask'), ('pre_net_null_mask', 'pre network, null mask'))


def bin_centres(frame):
    return np.clip((frame.bin_lo + frame.bin_hi) / 2, -32, 32)


def plot_edge_profile(profile):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True)
    for column, (protocol, scanner, title) in enumerate(PANELS):
        chosen = profile[(profile.region == 'image') & (profile.protocol == protocol) & (profile.scanner == scanner)]
        for method in ('null', 'pre'):
            for seed in SEEDS:
                line = chosen[(chosen.method == method) & (chosen.seed == seed)].sort_values('bin_lo')
                label = LABELS[method] if seed == SEEDS[0] else None
                axes[0, column].plot(bin_centres(line), line.abs_error, color=COLOURS[method], alpha=0.8, label=label)
                axes[1, column].plot(bin_centres(line), line.output, color=COLOURS[method], alpha=0.8, label=label)
        target = chosen[(chosen.method == 'null') & (chosen.seed == SEEDS[0])].sort_values('bin_lo')
        axes[1, column].plot(bin_centres(target), target.target, color='black', ls='--', label='target')
        axes[0, column].set_title(title)
        for row in range(2):
            axes[row, column].axvline(0, color='grey', lw=0.8)
            axes[row, column].grid(alpha=0.3)
        axes[1, column].set_xlabel('signed distance to the support edge (px; < 0 inside, > 0 outside)')
    axes[0, 0].set_ylabel('mean |output - target| (fraction of slice max)')
    axes[1, 0].set_ylabel('mean value (fraction of slice max)')
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=8)
    fig.suptitle('Error and brightness against distance to the pre_network support edge, all val slices, 3 seeds each')
    fig.tight_layout()
    fig.savefig(FIGURES / 'edge_profile.png', dpi=120)
    plt.close(fig)


def plot_swap():
    reference = pd.DataFrame(json.loads((RESULTS / 'null_s42_slices.json').read_text()))
    condition = dict(zip(reference.fname + ':' + reference.slice_id.astype(str), reference.condition))
    rows = []
    for seed in SEEDS:
        frame = pd.DataFrame(json.loads((RESULTS / f'swap_s{seed}_slices.json').read_text()))
        frame['condition'] = (frame.fname + ':' + frame.slice_id.astype(str)).map(condition)
        rows.append(frame.groupby('condition')[[f'{name}_kept_psnr' for name, _ in DECODES]].mean().assign(seed=seed))
    table = pd.concat(rows).reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for axis, protocol in zip(axes, ('brain', 'knee-PD', 'knee-PDFS')):
        chosen = table[table.condition == protocol]
        control = chosen['null_net_null_mask_kept_psnr'].values
        for index, (name, label) in enumerate(DECODES):
            values = chosen[f'{name}_kept_psnr'].values - control
            axis.bar(index, values.mean(), color=['#2b6cb0', '#90cdf4', '#c05621', '#fbd38d'][index])
            axis.scatter(np.full(len(values), index), values, color='black', s=12, zorder=3)
        axis.set_xticks(range(len(DECODES)), [label.replace(', ', ',\n') for _, label in DECODES], fontsize=8)
        axis.axhline(0, color='grey', lw=0.8)
        axis.set_title(protocol)
        axis.set_ylabel('kept-region PSNR minus null/null (dB)')
        axis.grid(axis='y', alpha=0.3)
    fig.suptitle('Mask swap: each trained model decodes both arms\' evaluation masks (bars: mean of 3 seeds; dots: seeds)')
    fig.tight_layout()
    fig.savefig(FIGURES / 'mask_swap.png', dpi=120)
    plt.close(fig)


def plot_example():
    reference = np.load(EXP_DIR / 'scores' / 'reference_images.npz')
    keys = list(reference['keys'])
    scores = {method: pd.DataFrame(json.loads((RESULTS / f'{method}_s{EXAMPLE_SEED}_slices.json').read_text()))
              for method in ('null', 'pre')}
    diff = scores['pre'].kept_psnr - scores['null'].kept_psnr
    brain = scores['null'][(scores['null'].condition == 'brain') & ~scores['null'].fname.isin(BIOGRAPH)]
    index = int((diff[brain.index] - diff[brain.index].median()).abs().idxmin())
    key = f'{scores["null"].fname[index]}:{scores["null"].slice_id[index]}'
    slice_index = keys.index(key)
    target = reference['target'][slice_index].astype(np.float32)
    support = reference['pre_support'][slice_index]
    peak = target.max()
    outputs = {method: np.load(EXP_DIR / 'scores' / f'{method}_s{EXAMPLE_SEED}_images.npz')['output'][slice_index]
               .astype(np.float32) for method in ('null', 'pre')}
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    for column, (name, image) in enumerate((('target', target), ('null output', outputs['null']),
                                            ('pre output', outputs['pre']))):
        axes[0, column].imshow(image / peak, cmap='gray', vmin=0, vmax=1)
        axes[0, column].set_title(f'{name} (window 0-1 of slice max)')
        axes[1, column].imshow(image / peak, cmap='gray', vmin=0, vmax=0.15)
        axes[1, column].contour(support, levels=[0.5], colors='yellow', linewidths=0.6)
        axes[1, column].set_title(f'{name} (window 0-0.15; yellow = support edge)')
    for axis in axes.ravel():
        axis.axis('off')
    fig.suptitle(f'{key}, seed {EXAMPLE_SEED}: the slice with the median pre - null kept-region PSNR among brain '
                 f'slices ({diff[index]:+.2f} dB)')
    fig.tight_layout()
    fig.savefig(FIGURES / 'background_leak_example.png', dpi=110)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    plot_edge_profile(pd.read_csv(RESULTS / 'edge_profile.csv', keep_default_na=False))
    plot_swap()
    plot_example()


if __name__ == '__main__':
    main()
