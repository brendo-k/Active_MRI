"""Figures for reports/multistep_adaptivity__seqmri_paper_replication/.

    python scripts/seqmri_paper/figures.py --runs <runs> --data-root <esc> --results <report>/results \
        --summary <report>/summary/summary.json --out <report>/figures

training_curves.png   val SSIM (trainer's whole-image SSIM, x100) and train loss per epoch, every run
recon_<k>.png         three tilted test slices (25/50/75th percentile of F_s42_rot's SSIM): target, F / Fb / L
                      (seed 42, tilted training) recons, |error| x5, and each arm's cumulative mask per step
probe.png             rotation probe w per step, F vs Fb (3 seeds), turned and fixed thresholds, with w_anti
ceiling.png           turning-ceiling contrasts of L_s42_up by |angle| bin
Recon slices use the probe's deterministic draws (evaluate.thresholds), so masks match evaluate.py probe, not the
score run's torch draws.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402

ARM_COLOUR = {'F': '#257de0', 'Fb': '#f47230', 'L': '#00b894'}
ARM_LABEL = {'F': 'F: 4-step sampler, reads data (paper method)',
             'Fb': 'Fb: same 4-step sampler, data-blind twin',
             'L': 'L: LOUPE, one learned mask'}
SEEDS = (42, 43, 44)
TEXT = '#191919'
plt.rcParams.update({'axes.edgecolor': '#999999', 'axes.labelcolor': TEXT, 'xtick.color': '#666666',
                     'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e6e6e6', 'axes.spines.top': False,
                     'axes.spines.right': False, 'font.size': 9})


def read_log(run):
    return [json.loads(line) for line in (run / 'log.jsonl').read_text().splitlines() if line.strip()]


def training_curves(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for arm in ('F', 'Fb', 'L'):
        for k, seed in enumerate(SEEDS):
            log = read_log(runs / f'{arm}_s{seed}_rot')
            ep = [r['epoch'] for r in log]
            kw = dict(color=ARM_COLOUR[arm], lw=2 if k == 0 else 1, alpha=1 if k == 0 else 0.55,
                      label=ARM_LABEL[arm] + ', tilted, seeds 42-44' if k == 0 else None)
            axes[0].plot(ep, [100 * r['val_ssim'] for r in log], **kw)
            axes[1].plot(ep, [-100 * r['train_loss'] for r in log], **kw)
    for arm in ('F', 'L'):
        log = read_log(runs / f'{arm}_s42_up')
        ep = [r['epoch'] for r in log]
        kw = dict(color=ARM_COLOUR[arm], lw=1.5, ls='--', label=f'{arm}_s42_up: upright anchor')
        axes[0].plot(ep, [100 * r['val_ssim'] for r in log], **kw)
        axes[1].plot(ep, [-100 * r['train_loss'] for r in log], **kw)
    axes[0].set(xlabel='epoch', ylabel='val SSIM x100 (trainer, whole image)', title='Validation (48 volumes)')
    axes[1].set(xlabel='epoch', ylabel='train SSIM x100 (= -loss)', title='Training')
    for ax in axes:
        ax.set_ylim(90, 96)
    axes[0].legend(fontsize=7, loc='lower right', frameon=False)
    fig.tight_layout()
    fig.savefig(out / 'training_curves.png', dpi=150)
    plt.close(fig)


@torch.no_grad()
def recon_figures(runs, data_root, results, out, device):
    picks = np.load(results / 'F_s42_rot__test_tilted.npz', allow_pickle=True)['example_index']
    args = argparse.Namespace(data_root=data_root, split='test')
    ds = ev.dataset(args, 'paper')
    models = {arm: ev.load(runs / f'{arm}_s42_rot', 'best_model.pt', device)[0] for arm in ('F', 'Fb', 'L')}
    for k, i in enumerate(picks):
        kspace, target, _ = ds[int(i)]
        file, sl, angle = ds.meta(int(i))
        t = target[0].numpy()
        outs = {}
        for arm, model in models.items():
            steps = 1 if isinstance(model, ev.LOUPE) else model.num_step
            recon, masks, _ = ev.rollout(model, kspace[None].to(device), ev.thresholds(int(i), steps))
            r = recon.cpu().numpy()
            outs[arm] = (r, [ev.centred(m.cpu().numpy()) for m in masks], ev.paper_metrics(t, r))
        fig, axes = plt.subplots(3, 5, figsize=(13, 8))
        vmax = t.max()
        axes[0, 0].imshow(t, cmap='gray', vmin=0, vmax=vmax)
        axes[0, 0].set_title(f'target\n{file} slice {sl}, {angle:+.1f} deg', fontsize=8)
        for c, arm in enumerate(('F', 'Fb', 'L'), start=1):
            r, masks, (ssim, psnr, _) = outs[arm]
            axes[0, c].imshow(r, cmap='gray', vmin=0, vmax=vmax)
            axes[0, c].set_title(f'{arm} recon\nSSIM x100 {100 * ssim:.2f}, {psnr:.2f} dB', fontsize=8)
            axes[1, c].imshow(np.abs(r - t), cmap='magma', vmin=0, vmax=vmax / 5)
            axes[1, c].set_title(f'{arm} |error| (x5)', fontsize=8)
        axes[1, 0].axis('off')
        axes[0, 4].axis('off')
        axes[1, 4].imshow(outs['L'][1][0], cmap='gray')
        axes[1, 4].set_title('L mask (one draw)', fontsize=8)
        for s in range(4):
            fm, bm = outs['F'][1][s], outs['Fb'][1][s]
            rgb = np.ones(fm.shape + (3,))
            rgb[fm > 0] = np.array([0x25, 0x7d, 0xe0]) / 255
            rgb[bm > 0] = np.array([0xf4, 0x72, 0x30]) / 255
            rgb[(fm > 0) & (bm > 0)] = 0.2
            axes[2, s].imshow(rgb)
            axes[2, s].set_title(f'masks after step {s + 1}\nF {fm.mean():.3f}, Fb {bm.mean():.3f} of k-space',
                                 fontsize=8)
        axes[2, 4].axis('off')
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
        fig.suptitle('Seed 42, tilted training. Bottom row: cumulative k-space masks, DC in the middle; '
                     'blue = F only, orange = Fb only, dark = both', fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f'recon_{k + 1}.png', dpi=130)
        plt.close(fig)


def probe_figure(summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, mode, title in ((axes[0], 'turned', 'Frozen probe: thresholds turned with the slice'),
                            (axes[1], 'fixed', 'Added probe: thresholds unturned')):
        for arm, offset in (('F', -0.12), ('Fb', 0.12)):
            for k, seed in enumerate(SEEDS):
                block = summary['probe'][mode].get(f'{arm}_s{seed}')
                if block is None:
                    continue
                steps = np.arange(1, len(block['aligned']) + 1) + offset + (k - 1) * 0.04
                w = [b['mean'] for b in block['aligned']]
                ax.plot(steps, w, 'o-', color=ARM_COLOUR[arm], ms=5, lw=1.5,
                        label=f'{arm} w (turns with tilt)' if k == 0 else None)
                if block['anti']:
                    ax.plot(steps, [b['mean'] for b in block['anti']], 'o', mfc='white', mec=ARM_COLOUR[arm],
                            ms=5, label=f'{arm} w_anti (wrong-way control)' if k == 0 else None)
        ax.axhline(0, color='#999999', lw=1)
        ax.set(xlabel='sampling step', xticks=[1, 2, 3, 4], title=title)
    axes[0].set_ylabel('w: 0 = mask stays put, 1 = turns fully')
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / 'probe.png', dpi=150)
    plt.close(fig)


def ceiling_figure(summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    names = {'aligned-anti': 'aligned - anti (following the tilt)', 'aligned-fixed': 'aligned - fixed (any turn)'}
    for ax, metric, unit in ((axes[0], 'ssim', 'SSIM x100'), (axes[1], 'psnr', 'PSNR (dB)')):
        for j, (name, label) in enumerate(names.items()):
            groups = summary['ceiling'][name]['abs_angle']
            bins = list(groups)
            x = np.arange(len(bins)) + (j - 0.5) * 0.36
            m = np.array([groups[b][metric]['mean'] for b in bins])
            err = np.array([[m[i] - groups[b][metric]['lo'], groups[b][metric]['hi'] - m[i]]
                            for i, b in enumerate(bins)]).T
            ax.bar(x, m, 0.34, color=['#257de0', '#999999'][j], label=label)
            ax.errorbar(x, m, err, fmt='none', ecolor=TEXT, lw=1, capsize=2)
            ax.set_xticks(np.arange(len(bins)), bins)
        ax.axhline(0, color='#666666', lw=1)
        ax.set(xlabel='|tilt| of the test slice', ylabel=unit)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle('Turning ceiling: L_s42_up (upright-trained LOUPE) on tilted test slices, 95% volume intervals',
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'ceiling.png', dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--summary', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = json.loads(args.summary.read_text())
    training_curves(args.runs, args.out)
    probe_figure(summary, args.out)
    ceiling_figure(summary, args.out)
    recon_figures(args.runs, args.data_root, args.results, args.out, args.device)


if __name__ == '__main__':
    main()
