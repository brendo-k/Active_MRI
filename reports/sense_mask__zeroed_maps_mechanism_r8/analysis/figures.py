"""Figures of sense_mask__zeroed_maps_mechanism_r8 (seed 42 example slices, all-seed curves).

  figures/maps_and_errors.png   per protocol (rows): target with the support (0.1, white) and the looser 0.02 support
                                (yellow) outlined; null and pre outputs (trainer-region PSNR printed); one coil of the ideal, null and pre raw maps (magnitude); pre vs null
                                map overlap; |error| of null and pre (own decode) and pre - null |error|, inside the
                                metric mask (the scored region; zero outside)
  figures/depth_profile.png     mean squared error (units of peak^2) against depth inside the support, null and pre,
                                per protocol, mean of 3 seeds; and each depth band's share of pre's extra kept error
  figures/probes.png            decode probes: change in trainer-region and kept-region PSNR (dB) against own decode,
                                per protocol, mean of 3 seeds with the seed range
  figures/masks.png             learned sampling masks (seed 42) of null and pre with their difference
  figures/offset_vs_noise.png   mean error inside the kept region (units of peak) of null and pre by the slice's
                                background noise floor quartile, per protocol, seeds 42-44 pooled

    python reports/sense_mask__zeroed_maps_mechanism_r8/analysis/figures.py
"""
import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import FIGURES, PROTOCOLS, RESULTS, SCRATCH, SEEDS, source_slices  # noqa: E402
from probes_table import PROBES, probe_table  # noqa: E402

COLOURS = {'null': '#2b6cb0', 'pre': '#dd6b20'}


def outline(ax, region, colour):
    ax.contour(region.numpy().astype(float), levels=[0.5], colors=colour, linewidths=0.6)


def maps_and_errors():
    entries = torch.load(SCRATCH / 'figure_slices_s42.pt')
    conditions = source_slices('null', 42).condition
    keys = sorted(entries, key=lambda key: PROTOCOLS.index(conditions[key]))
    titles = ['target, support 0.1 (white) / 0.02 (yellow)', 'null output', 'pre output',
              '|S| ideal, coil 0', '|S| null, coil 0', '|S| pre raw, coil 0',
              'overlap |S_pre^H S_null|', '|error| null (metric mask)', '|error| pre (metric mask)', 'pre - null |error|']
    fig, axes = plt.subplots(len(keys), len(titles), figsize=(2.6 * len(titles), 2.8 * len(keys)))
    for row, key in enumerate(keys):
        e = entries[key]
        target, peak = e['target'].float(), float(e['target'].max())
        coil = int(e['ideal'].abs().pow(2).flatten(1).sum(dim=1).argmax())
        overlap = (e['pre_raw'].conj() * e['null_raw']).sum(dim=0).abs()
        scored = e['trainer'].float()
        err_null = (e['null_own'] - target).abs() / peak * scored
        err_pre = (e['pre_own'] - target).abs() / peak * scored
        psnr = {m: -10 * np.log10(float(((e[f'{m}_own'] - target) / peak).pow(2)[e['trainer']].mean())) for m in ('null', 'pre')}
        panels = [(target / peak, 'gray', 0, 1), (e['null_own'] / peak, 'gray', 0, 1), (e['pre_own'] / peak, 'gray', 0, 1),
                  (e['ideal'][coil].abs(), 'viridis', 0, 1),
                  (e['null_raw'][coil].abs(), 'viridis', 0, 1), (e['pre_raw'][coil].abs(), 'viridis', 0, 1),
                  (overlap * e['trainer'], 'magma', 0.9, 1), (err_null, 'inferno', 0, 0.1), (err_pre, 'inferno', 0, 0.1),
                  (err_pre - err_null, 'RdBu_r', -0.05, 0.05)]
        for col, (image, cmap, vmin, vmax) in enumerate(panels):
            ax = axes[row, col]
            handle = ax.imshow(image.numpy(), cmap=cmap, vmin=vmin, vmax=vmax)
            if col in (0, 6, 9):
                outline(ax, e['support_0.1'], 'white' if col == 0 else 'black')
            if col in (1, 2):
                method = 'null' if col == 1 else 'pre'
                ax.text(0.03, 0.97, f'{psnr[method]:.2f} dB', transform=ax.transAxes, va='top', color='yellow', fontsize=8)
            if col == 0:
                outline(ax, e['support_0.02'], 'yellow')
                ax.set_ylabel(f'{conditions[key]}\n{key.split(":")[0][-14:]} sl {key.split(":")[1]}', fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[col], fontsize=8)
            if row == len(keys) - 1:
                fig.colorbar(handle, ax=ax, orientation='horizontal', fraction=0.05, pad=0.04)
    fig.suptitle('Seed 42 val slices at each protocol\'s 25th-percentile pre - null gap; outputs and errors in units of the '
                 'slice max; PSNR in the metric mask (dB)',
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / 'maps_and_errors.png', dpi=130)
    plt.close(fig)


def depth_profile():
    depth = pd.DataFrame(json.loads((RESULTS / 'output.json').read_text())['depth'])
    bands = list(dict.fromkeys(depth.band))
    fig, axes = plt.subplots(2, len(PROTOCOLS), figsize=(4.2 * len(PROTOCOLS), 6.4), sharex=True)
    for col, protocol in enumerate(PROTOCOLS):
        group = depth[depth.protocol == protocol].groupby('band', sort=False)
        means = group[['null_mse', 'pre_mse', 'gap_share']].mean().loc[bands]
        x = np.arange(len(bands))
        for method in ('null', 'pre'):
            axes[0, col].plot(x, means[f'{method}_mse'], 'o-', color=COLOURS[method], label=method)
        axes[0, col].set_yscale('log')
        axes[0, col].set_title(protocol)
        axes[0, col].set_ylabel('MSE (units of peak^2)')
        axes[0, col].legend(fontsize=8)
        low, high = group.gap_share.min().loc[bands], group.gap_share.max().loc[bands]
        axes[1, col].bar(x, means.gap_share, color='#718096', yerr=[means.gap_share - low, high - means.gap_share])
        axes[1, col].axhline(0, color='black', linewidth=0.6)
        axes[1, col].set_ylabel("share of pre's extra kept-region error")
        axes[1, col].set_xticks(x, bands, rotation=30, fontsize=8)
        axes[1, col].set_xlabel('depth inside the support')
    fig.suptitle('Error against depth inside the pre_network support (mean of seeds 42-44; bars: seed range)', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / 'depth_profile.png', dpi=130)
    plt.close(fig)


def probes():
    table = probe_table()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    names = list(PROBES)
    y = np.arange(len(names))
    for ax, region in zip(axes, ('trainer', 'kept')):
        for offset, protocol in zip((-0.25, 0, 0.25), PROTOCOLS):
            rows = table[(table.protocol == protocol) & (table.region == region)].set_index('probe').loc[names]
            ax.errorbar(rows['mean'], y + offset, xerr=[rows['mean'] - rows['min'], rows['max'] - rows['mean']],
                        fmt='o', label=protocol, capsize=2)
        ax.axvline(0, color='black', linewidth=0.6)
        ax.set_xscale('symlog', linthresh=0.5)
        ax.set_xlabel(f'{region}-region PSNR change vs own decode (dB)')
        ax.set_yticks(y, [PROBES[name] for name in names], fontsize=8)
    axes[0].legend(fontsize=8)
    fig.suptitle('Decode probes (out of distribution); mean of seeds 42-44, bars: seed range', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / 'probes.png', dpi=130)
    plt.close(fig)


def masks():
    entries = torch.load(SCRATCH / 'figure_slices_s42.pt')
    key = next(iter(entries))
    params = {m: torch.load(f'/export/scratch/bkadota/sense_mask__loss_region_r8/scores/{m}_region_s42_mask_param.pt')
              for m in ('null', 'pre')}
    probs = {m: torch.sigmoid(p['slope'] * p['mask_param']).squeeze().numpy() for m, p in params.items()}
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, m in zip(axes[:2], ('null', 'pre')):
        handle = ax.imshow(probs[m], cmap='viridis', vmin=0, vmax=1)
        ax.set_title(f'p(k) {m} (seed 42)')
        fig.colorbar(handle, ax=ax, fraction=0.046)
    handle = axes[2].imshow(probs['pre'] - probs['null'], cmap='RdBu_r', vmin=-0.3, vmax=0.3)
    axes[2].set_title('pre - null p(k)')
    fig.colorbar(handle, ax=axes[2], fraction=0.046)
    axes[3].imshow(entries[key]['null_mask'].numpy(), cmap='gray')
    axes[3].set_title(f'null evaluation mask, {key.split(":")[0][-14:]}')
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIGURES / 'masks.png', dpi=130)
    plt.close(fig)


def offset_vs_noise():
    summary = json.loads((RESULTS / 'offset.json').read_text())['summary']
    fig, axes = plt.subplots(1, len(PROTOCOLS), figsize=(4.2 * len(PROTOCOLS), 3.6), sharey=True)
    for ax, protocol in zip(axes, PROTOCOLS):
        rows = pd.DataFrame(summary[protocol]['by_noise_quartile'])
        x = np.arange(len(rows))
        for shift, method in ((-0.2, 'null'), (0.2, 'pre')):
            ax.bar(x + shift, rows[f'{method}_offset'], width=0.4, color=COLOURS[method], label=method)
        ax.axhline(0, color='black', linewidth=0.6)
        ax.set_xticks(x, [f'{q}\nfloor {f:.3f}' for q, f in zip(rows.quartile, rows.noise_floor)], fontsize=8)
        rho = summary[protocol]['spearman_d_offset_vs_noise_floor']
        ax.set_title(f'{protocol}: Spearman(pre - null offset, floor) {rho:.2f}', fontsize=9)
        ax.set_xlabel('background noise floor quartile (floor in units of peak)')
    axes[0].set_ylabel('mean error in kept region (units of peak)')
    axes[0].legend(fontsize=8)
    fig.suptitle('Per-slice brightness offset inside the support grows with the noise level, more for pre', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / 'offset_vs_noise.png', dpi=130)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    maps_and_errors()
    depth_profile()
    probes()
    masks()
    offset_vs_noise()


if __name__ == '__main__':
    main()
