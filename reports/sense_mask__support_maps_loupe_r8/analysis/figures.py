"""Figures for the report: training curves, reconstructions with error maps, learned and evaluation masks, ring profiles.

Training curves come from wandb (project SeqMRI) and are cached in results/curves.csv; delete it to fetch again.
Images and masks come from EXP_DIR/scores (score.py, masks.py).

    python reports/sense_mask__support_maps_loupe_r8/analysis/figures.py
"""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EXP_DIR = Path(os.environ.get('EXP_DIR', '/export/scratch/bkadota/sense_mask__support_maps_loupe_r8'))
REPORT = Path(__file__).resolve().parent.parent
RESULTS = REPORT / 'results'
FIGURES = REPORT / 'figures'
SEEDS = (42, 43, 44)
WANDB_IDS = {'null_s42': 'o10zrz55', 'null_s43': 'bvo2db2s', 'null_s44': 'w7rejy97',
             'pre_s42': 'fyjxm9ag', 'pre_s43': 'wb0bhjz4', 'pre_s44': '9lcv80n5'}
COLOURS = {'null': '#2b6cb0', 'pre': '#c05621'}
LABELS = {'null': 'null: maps over the whole FOV (control)', 'pre': 'pre: maps zeroed outside the support'}
BIOGRAPH = ('file_brain_AXFLAIR_209_6001370.h5', 'file_brain_AXFLAIR_209_6001399.h5')
RINGS = ('0-32', '32-64', '64-96', '96-128', '128-inf')


def curves():
    cache = RESULTS / 'curves.csv'
    if cache.exists():
        return pd.read_csv(cache)
    import wandb
    api = wandb.Api(timeout=60)
    frames = []
    for arm, run_id in WANDB_IDS.items():
        run = api.run(f'{api.default_entity}/SeqMRI/{run_id}')
        train = pd.DataFrame(run.scan_history(keys=['train/loss', '_step'])).dropna()
        ends = pd.DataFrame(run.scan_history(keys=['epoch', '_step'])).dropna().sort_values('_step')
        train['epoch'] = ends.epoch.values[np.minimum(np.searchsorted(ends._step.values, train._step.values),
                                                      len(ends) - 1)]
        per_epoch = train.groupby('epoch')['train/loss'].mean().rename('train_loss').reset_index()
        val = pd.DataFrame(run.scan_history(keys=['epoch', 'val/PSNR_Masked', 'val/SSIM_Masked', 'val/brain/PSNR',
                                                  'val/knee/PSNR'])).dropna()
        merged = per_epoch.merge(val, on='epoch', how='left')
        merged.insert(0, 'arm', arm)
        frames.append(merged)
    table = pd.concat(frames)
    table.to_csv(cache, index=False)
    return table


def plot_curves(table):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for arm, group in table.groupby('arm'):
        method = arm.split('_')[0]
        kwargs = dict(color=COLOURS[method], alpha=0.8, label=LABELS[method] if arm.endswith('42') else None)
        axes[0].plot(group.epoch + 1, group.train_loss, **kwargs)
        val = group.dropna(subset=['val/PSNR_Masked'])
        axes[1].plot(val.epoch + 1, val['val/PSNR_Masked'], marker='o', **kwargs)
        axes[2].plot(val.epoch + 1, val['val/SSIM_Masked'], marker='o', **kwargs)
    for ax in axes:
        ax.axvspan(0, 12, color='0.9', zorder=0)
        ax.set_xlabel('epoch')
    axes[0].set_ylabel('training loss (L1 of RSS image, whole FOV)')
    axes[1].set_ylabel('PSNR in metric mask (dB)')
    axes[2].set_ylabel('SSIM in metric mask')
    axes[0].set_title('training loss (grey: random-mask warm-up)')
    axes[1].set_title("trainer's val subset (p20: 390 slices), every 5 epochs")
    axes[2].set_title("trainer's val subset, SSIM")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / 'training_curves.png', dpi=110)
    plt.close(fig)


def slices(arm):
    return pd.DataFrame(json.loads((RESULTS / f'{arm}_slices.json').read_text()))


def typical_slice(null, pre, condition, exclude=()):
    chosen = null[(null.condition == condition) & ~null.fname.isin(exclude)]
    diff = (pre.trainer_psnr - null.trainer_psnr)[chosen.index]
    return int(diff.index[np.argsort(diff.values)[len(diff) // 2]])


def plot_recons():
    reference = np.load(EXP_DIR / 'scores' / 'reference_images.npz')
    keys = list(reference['keys'])
    null, pre = slices('null_s42'), slices('pre_s42')
    rows = [('brain, median pre - null slice', typical_slice(null, pre, 'brain', BIOGRAPH), 'pre_s42'),
            ('knee-PD, median slice', typical_slice(null, pre, 'knee-PD'), 'pre_s42'),
            ('knee-PDFS, median slice', typical_slice(null, pre, 'knee-PDFS'), 'pre_s42'),
            ('brain, Biograph mMR failure (pre_s44)', keys.index(f'{BIOGRAPH[0]}:4'), 'pre_s44')]
    outputs = {arm: np.load(EXP_DIR / 'scores' / f'{arm}_images.npz')['output'] for arm in ('null_s42', 'pre_s42',
                                                                                             'pre_s44')}
    scores = {arm: slices(arm) for arm in outputs}
    fig, axes = plt.subplots(len(rows), 6, figsize=(18, 3.3 * len(rows)))
    for axis_row, (title, index, pre_arm) in zip(axes, rows):
        target = reference['target'][index].astype(float)
        metric = reference['trainer_mask'][index]
        support = reference['pre_support'][index]
        vmax = np.percentile(target[metric], 99.5)
        panels = [(target, 'target (fully sampled RSS)', vmax),
                  (outputs['null_s42'][index].astype(float), f'null_s42  {scores["null_s42"].trainer_psnr[index]:.1f} dB', vmax),
                  (outputs[pre_arm][index].astype(float), f'{pre_arm}  {scores[pre_arm].trainer_psnr[index]:.1f} dB', vmax),
                  (np.abs(outputs['null_s42'][index] - target) * metric, '|error| null_s42, in metric mask (x4)', vmax / 4),
                  (np.abs(outputs[pre_arm][index] - target) * metric, f'|error| {pre_arm}, in metric mask (x4)', vmax / 4),
                  (support.astype(float) + metric, 'white: pre support; grey: metric mask only', 2)]
        for ax, (image, label, top) in zip(axis_row, panels):
            ax.imshow(image, cmap='gray', vmin=0, vmax=top)
            ax.set_title(label, fontsize=8)
            ax.axis('off')
        axis_row[0].set_title(f'{title}\n{keys[index].replace("file_brain_", "")}\ntarget (fully sampled RSS)', fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / 'reconstructions.png', dpi=90)
    plt.close(fig)


def plot_masks():
    maps = np.load(EXP_DIR / 'scores' / 'probability_maps.npz')
    mean_map = {method: np.mean([maps[f'{method}_s{seed}'] for seed in SEEDS], axis=0) for method in ('null', 'pre')}
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for ax, method in zip(axes[0], ('null', 'pre')):
        image = ax.imshow(mean_map[method], cmap='viridis', vmin=0, vmax=1)
        ax.set_title(f'learned p, mean of 3 seeds: {method}', fontsize=9)
        fig.colorbar(image, ax=ax, fraction=0.046)
    difference = mean_map['pre'] - mean_map['null']
    image = axes[0][2].imshow(difference, cmap='RdBu_r', vmin=-0.5, vmax=0.5)
    axes[0][2].set_title('p(pre) - p(null), mean of 3 seeds', fontsize=9)
    fig.colorbar(image, ax=axes[0][2], fraction=0.046)

    evaluation = json.loads((RESULTS / 'masks.json').read_text())['evaluation_masks']
    width = 0.12
    for offset, (condition, ax) in enumerate((('brain', axes[0][3]), ('knee-PD', axes[1][3]))):
        for shift, method in enumerate(('null', 'pre')):
            shares = np.array([[evaluation[f'{method}_s{seed}'][condition]['ring_counts_per_slice'][ring] for ring in RINGS]
                               for seed in SEEDS])
            shares = shares / shares.sum(axis=1, keepdims=True)
            x = np.arange(len(RINGS)) + (shift - 0.5) * 2 * width
            ax.bar(x, shares.mean(axis=0), 2 * width, color=COLOURS[method], label=method,
                   yerr=[shares.mean(0) - shares.min(0), shares.max(0) - shares.mean(0)])
        ax.set_xticks(np.arange(len(RINGS)), [f'{ring} px' for ring in RINGS], fontsize=8)
        ax.set_ylabel('share of samples (evaluation masks)')
        ax.set_title(f'{condition}: samples by distance from DC (bar = seed range)', fontsize=9)
        ax.legend(fontsize=8)

    for ax, (arm, condition) in zip(axes[1][:3], (('null_s42', 'brain'), ('pre_s42', 'brain'), ('pre_s42', 'knee-PD'))):
        mean_mask = np.load(EXP_DIR / 'scores' / f'{arm}_mean_eval_mask_{condition}.npy')
        ax.imshow(mean_mask, cmap='gray', vmin=0, vmax=1)
        ax.set_title(f'{arm}: mean evaluation mask over {condition} val slices', fontsize=9)
    for ax in list(axes[0][:3]) + list(axes[1][:3]):
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(FIGURES / 'masks.png', dpi=90)
    plt.close(fig)


def plot_pre_minus_null():
    c3 = json.loads((RESULTS / 'c3.json').read_text())
    protocols = ('brain', 'knee-PD', 'knee-PDFS')
    fig, ax = plt.subplots(figsize=(8, 4))
    for shift, (metric, label, colour) in enumerate((('psnr_trainer', 'whole metric mask (C3)', '#444444'),
                                                     ('psnr_kept', 'kept: inside the support', '#2b6cb0'))):
        for index, protocol in enumerate(protocols):
            values = c3[protocol]['pre_minus_null_per_seed'][metric]
            x = index + (shift - 0.5) * 0.3
            ax.bar(x, np.mean(values), 0.28, color=colour, alpha=0.6, label=label if index == 0 else None)
            ax.scatter([x] * len(values), values, color=colour, zorder=3, s=14)
    ax.axhline(0, color='k', lw=0.8)
    ax.axhline(-0.10, color='k', lw=0.8, ls='--')
    ax.set_xticks(range(len(protocols)), protocols)
    ax.set_ylabel('pre - null PSNR (dB); dots = seeds')
    ax.set_title('cost of zeroing maps outside the support (dashed: C3 "worse" bar, -0.10 dB)', fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / 'pre_minus_null.png', dpi=110)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    plot_curves(curves())
    plot_recons()
    plot_masks()
    plot_pre_minus_null()


if __name__ == '__main__':
    main()
