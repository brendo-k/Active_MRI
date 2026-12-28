"""Compare the authors' code with our port: tables, frozen criterion and figures.

    python scripts/seqmri_original/summarize.py --port <port checkout> --port-run <run dir> --report <report folder>

Reads <report>/results/{orig_L_s42_up.npz (their tester), rescore.npz (our scorer on both weights), curves.json}, the
port's stored scores and strata in the port checkout, and the port's log.jsonl. Writes <report>/summary/summary.{json,md}
and <report>/figures/. Intervals: the replication's own volume-cluster bootstrap (49 volumes, 10,000 draws, 95%).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

TOLERANCE = 0.3
NEAR_EMPTY_NMSE = 0.5
STORED = 'reports/multistep_adaptivity__seqmri_paper_replication/results'
STYLE = {'authors': dict(color='#257de0', ls='-'), 'ours': dict(color='#f47230', ls='--')}
LABEL = {'authors': "authors' code (orig_L_s42_up)", 'ours': 'our port (L_s42_up)'}
OUTSIDE = np.ones((128, 128), dtype=bool)
OUTSIDE[56:72, 56:72] = False


def level(ssim, psnr):
    return {'ssim': 100 * float(ssim.mean()), 'psnr': float(psnr.mean())}


def maps_block(a, o):
    y, x = np.mgrid[:128, :128]
    radius = np.hypot(y - 64, x - 64)
    rings = [(r, r + 8) for r in range(8, 64, 8)]
    out = {'correlation': float(np.corrcoef(a[OUTSIDE], o[OUTSIDE])[0, 1]),
           'correlation_smoothed_sigma2': float(np.corrcoef(gaussian_filter(a, 2)[OUTSIDE],
                                                            gaussian_filter(o, 2)[OUTSIDE])[0, 1]), 'rings_px': rings}
    for name, p in (('authors', a), ('ours', o)):
        q = p * OUTSIDE
        out[name] = {'mean_probability_per_ring': [float(p[(radius >= lo) & (radius < hi) & OUTSIDE].mean())
                                                   for lo, hi in rings],
                     'left_half_share': float(q[:, :64].sum() / q.sum()), 'top_half_share': float(q[:64].sum() / q.sum())}
    return out


def curves_figure(authors, ours, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, key, title in ((axes[0], 'val_loss', 'Validation (48 volumes)'), (axes[1], 'train_loss', 'Training')):
        for name, rows in (('authors', authors), ('ours', ours)):
            ax.plot([r['epoch'] for r in rows], [-100 * r[key] for r in rows], lw=1.8, label=LABEL[name], **STYLE[name])
        ax.set(xlabel='epoch', title=title, ylim=(85.5, 95.5))
        ax.grid(color='#e6e6e6')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('SSIM x100 (= -loss, whole image)')
    axes[0].legend(frameon=False, loc='lower right')
    fig.tight_layout()
    fig.savefig(out / 'training_curves.png', dpi=150)
    plt.close(fig)


def recon_figure(r, out):
    fig, axes = plt.subplots(3, 7, figsize=(17, 9.2), layout='constrained')
    for row, i in enumerate(r['example_index']):
        target = r['example_target'][row]
        vmax = target.max()
        axes[row, 0].imshow(target, cmap='gray', vmin=0, vmax=vmax)
        axes[row, 0].set_title(f"target\n{r['files'][i]} slice {r['slices'][i]}", fontsize=8)
        for c, name in enumerate(('authors', 'ours')):
            recon = r[f'{name}_example_recon'][row]
            short = "authors'" if name == 'authors' else 'our port'
            axes[row, 1 + c].imshow(recon, cmap='gray', vmin=0, vmax=vmax)
            axes[row, 1 + c].set_title(f"{short} recon\nSSIM x100 {100 * r[f'{name}_ssim'][0, i]:.2f}, "
                                       f"{r[f'{name}_psnr'][0, i]:.2f} dB", fontsize=8)
            axes[row, 3 + c].imshow(np.abs(recon - target), cmap='magma', vmin=0, vmax=vmax / 5)
            axes[row, 3 + c].set_title(f'{short} |error| (x5)', fontsize=8)
            axes[row, 5 + c].imshow(r[f'{name}_example_mask'][row], cmap='gray')
            axes[row, 5 + c].set_title(f'{short} mask (one draw)', fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Test slices at the 25th, 50th and 75th percentile of the port's SSIM, our scorer, draw seed 1234. "
                 'Masks: k-space with DC in the middle, 12.5% sampled', fontsize=9)
    fig.savefig(out / 'recons.png', dpi=120)
    plt.close(fig)


def maps_figure(r, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, name in zip(axes, ('authors', 'ours')):
        image = ax.imshow(np.where(OUTSIDE, r[f'{name}_prob'], 1), cmap='gray', vmin=0, vmax=1)
        ax.set_title(LABEL[name], fontsize=9)
    fig.colorbar(image, ax=axes[:2], label='probability of sampling', shrink=0.85)
    diff = axes[2].imshow(gaussian_filter(r['authors_prob'] - r['ours_prob'], 2), cmap='RdBu_r', vmin=-0.3, vmax=0.3)
    axes[2].set_title("authors' - ours, blurred (sigma 2 px)", fontsize=9)
    fig.colorbar(diff, ax=axes[2], shrink=0.85)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(out / 'sampling_maps.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=Path, required=True)
    p.add_argument('--port-run', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.port / 'scripts' / 'seqmri_paper'))
    from summarize import cluster_bootstrap, fmt, strata_labels

    tester = np.load(args.report / 'results/orig_L_s42_up.npz')
    r = np.load(args.report / 'results/rescore.npz')
    stored = np.load(args.port / STORED / 'L_s42_up__test_upright.npz', allow_pickle=True)
    files = tester['files']
    for other in (r, stored):
        assert (other['files'] == files).all() and (other['slices'] == tester['slices']).all()
    assert (r['ours_ssim'][0] == stored['ssim']).all(), 'our scorer no longer reproduces the stored port scores'
    labels = strata_labels(args.port / STORED / 'strata_test.csv', files, np.zeros(len(files)))
    del labels['abs_angle']
    labels = {'pooled': np.full(len(files), 'all'), **labels}

    near_empty = np.maximum(r['authors_nmse'].mean(0), r['ours_nmse'].mean(0)) > NEAR_EMPTY_NMSE
    contrasts = {
        "each code's own scorer (frozen comparison)": {'ssim': 100 * (tester['ssim'] - stored['ssim']),
                                                       'psnr': tester['psnr'] - stored['psnr']},
        'our scorer on both, mean of 3 shared draw seeds': {
            'ssim': 100 * (r['authors_ssim'] - r['ours_ssim']).mean(0), 'psnr': (r['authors_psnr'] - r['ours_psnr']).mean(0)},
        "scorers alone: their tester - ours, authors' weights": {
            'ssim': 100 * (tester['ssim'] - r['authors_ssim'].mean(0)), 'psnr': tester['psnr'] - r['authors_psnr'].mean(0)}}
    summary = {
        'levels': {"authors' weights, their tester": level(tester['ssim'], tester['psnr']),
                   'port weights, our scorer (stored)': level(stored['ssim'], stored['psnr']),
                   **{f"{'authors' + chr(39) if n == 'authors' else 'port'} weights, our scorer, draw seed {s}":
                      level(r[f'{n}_ssim'][d], r[f'{n}_psnr'][d])
                      for n in ('authors', 'ours') for d, s in enumerate(r['draw_seeds'])}},
        'contrasts': {name: {key: {str(v): {**{m: cluster_bootstrap(diff[m][lab == v], files[lab == v]) for m in diff},
                                            'authors': level(tester['ssim'][lab == v], tester['psnr'][lab == v]),
                                            'port': level(stored['ssim'][lab == v], stored['psnr'][lab == v])}
                                   for v in sorted(set(lab))} for key, lab in labels.items()}
                      for name, diff in contrasts.items()},
        'per_slice_sd_ssim': {name: float(diff['ssim'].std()) for name, diff in contrasts.items()},
        'redraw_sd_ssim': float((100 * (r['authors_ssim'][1] - r['authors_ssim'][0])).std()),
        'nmse': {n: {'mean': float(r[f'{n}_nmse'].mean()), 'median': float(np.median(r[f'{n}_nmse'].mean(0))),
                     'mean_without_near_empty': float(r[f'{n}_nmse'].mean(0)[~near_empty].mean())}
                 for n in ('authors', 'ours')},
        'near_empty_slices': int(near_empty.sum()),
        'maps': maps_block(r['authors_prob'], r['ours_prob']),
        'best_epoch': {n: int(r[f'{n}_epoch']) for n in ('authors', 'ours')}}
    gap = summary['levels']["authors' weights, their tester"]['ssim'] - 100 * float(stored['ssim'].mean())
    summary['criterion'] = {'gap_ssim_x100': gap, 'tolerance': TOLERANCE, 'met': abs(gap) <= TOLERANCE}

    lines = ['# Summary tables (generated by scripts/seqmri_original/summarize.py)', '',
             'Test split: 49 volumes, 1,851 slices, upright; whole-image SSIM x100 and PSNR (dB), mean over slices.',
             'Brackets: 95% interval from resampling the 49 volumes.', '', '## Levels', '',
             '| Weights and scorer | SSIM x100 | PSNR (dB) |', '|---|---|---|']
    lines += [f"| {k} | {v['ssim']:.3f} | {v['psnr']:.3f} |" for k, v in summary['levels'].items()]
    lines += ['', "## Paired differences per slice (authors' - ours unless named otherwise)", '',
              '| Comparison | Stratum | Volumes / slices | SSIM x100 | PSNR (dB) |', '|---|---|---|---|---|']
    lines += [f"| {name} | {v} | {g['ssim']['volumes']} / {g['ssim']['slices']} | {fmt(g['ssim'], 3)} | "
              f"{fmt(g['psnr'], 3)} |" for name, block in summary['contrasts'].items()
              for groups in block.values() for v, g in groups.items()]
    lines += ['', "## Levels per stratum (each code's own scorer)", '',
              "| Stratum | Authors' SSIM x100 | Port SSIM x100 | Authors' PSNR (dB) | Port PSNR (dB) |", '|---|---|---|---|---|']
    lines += [f"| {v} | {g['authors']['ssim']:.2f} | {g['port']['ssim']:.2f} | {g['authors']['psnr']:.2f} | "
              f"{g['port']['psnr']:.2f} |" for groups in next(iter(summary['contrasts'].values())).values()
              for v, g in groups.items()]
    lines += ['', '## NMSE (our scorer, mean of 3 draws)', '',
              f"| Weights | Mean | Median | Mean without the {summary['near_empty_slices']} near-empty slices |", '|---|---|---|---|']
    lines += [f"| {LABEL[n]} | {v['mean']:.4f} | {v['median']:.4f} | {v['mean_without_near_empty']:.4f} |"
              for n, v in summary['nmse'].items()]
    m = summary['maps']
    lines += ['', '## Learned sampling maps (outside the 16 x 16 centre)', '',
              f"Pixel correlation {m['correlation']:.3f}; after a 2 px blur {m['correlation_smoothed_sigma2']:.3f}.", '',
              '| Mean probability at radius (px) | ' + ' | '.join(f'{lo}-{hi}' for lo, hi in m['rings_px']) + ' | left half share | top half share |',
              '|---' * (len(m['rings_px']) + 3) + '|']
    lines += [f'| {LABEL[n]} | ' + ' | '.join(f'{x:.3f}' for x in m[n]['mean_probability_per_ring'])
              + f" | {m[n]['left_half_share']:.3f} | {m[n]['top_half_share']:.3f} |" for n in ('authors', 'ours')]
    lines += ['', '## Frozen criterion', '',
              f"Authors' code within {TOLERANCE} SSIM x100 of the port: difference {gap:+.3f}, "
              f"{'met' if summary['criterion']['met'] else 'not met'}."]
    for name in ('summary', 'figures'):
        (args.report / name).mkdir(parents=True, exist_ok=True)
    (args.report / 'summary/summary.json').write_text(json.dumps(summary, indent=1))
    (args.report / 'summary/summary.md').write_text('\n'.join(lines) + '\n')
    curves = json.loads((args.report / 'results/curves.json').read_text())['epochs']
    port_log = [json.loads(line) for line in (args.port_run / 'log.jsonl').read_text().splitlines() if line.strip()]
    curves_figure(curves, port_log, args.report / 'figures')
    recon_figure(r, args.report / 'figures')
    maps_figure(r, args.report / 'figures')
    print('\n'.join(lines))
    print('per-slice SD of the SSIM differences', summary['per_slice_sd_ssim'], 'one redraw', summary['redraw_sd_ssim'])


if __name__ == '__main__':
    main()
