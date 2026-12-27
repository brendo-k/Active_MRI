"""Figures for reports/multistep_adaptivity__mask_turning_value/.

    python scripts/seqmri_paper/figures_turning.py --runs <T/An runs> --parked-runs <F/Fb/L runs> --data-root <esc> \
        --results <report>/results --summary <report>/summary --out <report>/figures

training_curves.png  val SSIM and training SSIM per epoch: T, An (new) and L (existing), seeds 42-44
contrasts.png        left: right-way minus wrong-way turn, PSNR, by how the map was turned; right: part B contrasts
densities.png        one strongly tilted slice: Fb's density at each step and L's map, unturned and under each kind of turn
recon_<k>.png        three test slices (25/50/75th percentile of L_s42_rot's SSIM): target, L / T / An recons, |error| x5,
                     and each arm's one mask. Draws use evaluate.thresholds, not the score run's torch draws.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import evaluate as ev
from figures import SEEDS, TEXT, read_log
from turning import turn_with_empty_centre, turned_rollout
from turning_costs import filled_turn

ARMS = {'L': ('#00b894', 'L: one unturned LOUPE map'), 'T': ('#257de0', 'T: map turned with the tilt (+θ)'),
        'An': ('#f47230', 'An: map turned the wrong way (−θ)')}
TURNS = {'centre emptied, bilinear\n(frozen part A)': 'direction, holed bilinear (frozen part A)',
         'centre filled, bilinear': 'direction, filled bilinear', 'centre filled, nearest\n(no blur)': 'direction, filled nearest'}


def training_curves(folders, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for arm, (colour, label) in ARMS.items():
        for k, seed in enumerate(SEEDS):
            log = read_log(folders[arm] / f'{arm}_s{seed}_rot')
            epochs = [r['epoch'] for r in log]
            style = dict(color=colour, lw=2 if k == 0 else 1, alpha=1 if k == 0 else 0.5, label=label if k == 0 else None)
            axes[0].plot(epochs, [100 * r['val_ssim'] for r in log], **style)
            axes[1].plot(epochs, [-100 * r['train_loss'] for r in log], **style)
    axes[0].set(xlabel='epoch', ylabel='SSIM x100 (whole image)', title='Validation (48 volumes)', ylim=(90, 95.5))
    axes[1].set(xlabel='epoch', title='Training (= −loss)')
    axes[0].legend(fontsize=8, loc='lower right', frameon=False)
    fig.tight_layout()
    fig.savefig(out / 'training_curves.png', dpi=150)
    plt.close(fig)


def dots(ax, x, block, colour, label=None):
    pooled = block['seed_mean']['pooled']['psnr']
    ax.errorbar(x, pooled['mean'], [[pooled['mean'] - pooled['lo']], [pooled['hi'] - pooled['mean']]], fmt='o', ms=8,
                color=colour, ecolor=colour, capsize=3, lw=2, label=label)
    ax.plot([x + 0.1] * 3, [block[f's{s}']['psnr']['mean'] for s in SEEDS], 'o', ms=4, mfc='white', mec=colour)


def contrasts(summary, costs, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={'width_ratios': [1.6, 1]})
    for j, (label, key) in enumerate(TURNS.items()):
        for i, arm in enumerate(('Fb', 'F', 'L')):
            dots(axes[0], i + (j - 1) * 0.27, costs[f'{arm}: {key}'], ('#666666', '#257de0', '#b8860b')[j], label if i == 0 else None)
    axes[0].set_xticks(range(3), ['Fb: 4-step, data-blind\n(the frozen criterion)', 'F: 4-step, reads data', 'L: LOUPE'])
    axes[0].set(title='A. Existing masks: right-way minus wrong-way turn', ylabel='PSNR difference (dB)', xlim=(-0.5, 2.5))
    names = {'T-L': 'T − L\n(the frozen criterion)', 'An-L': 'An − L', 'T-An': 'T − An\n(right − wrong way)'}
    for i, key in enumerate(names):
        dots(axes[1], i, summary['B'][key], '#666666')
    axes[1].set_xticks(range(3), names.values())
    axes[1].set(title='B. Models trained with turned masks', xlim=(-0.5, 2.5))
    for ax in axes:
        ax.axhline(0, color='#666666', lw=1)
        ax.axhline(0.10, color='#c0392b', lw=1, ls='--')
        ax.text(-0.45, 0.105, 'success bar +0.10 dB', color=TEXT, fontsize=7, va='bottom')
    axes[0].legend(fontsize=7, frameon=False, loc='upper center')
    axes[0].set_ylim(-0.1, 0.36)
    fig.text(0.5, 0.005, 'filled: mean of seeds with 95% volume-bootstrap interval; open: seeds 42, 43, 44', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / 'contrasts.png', dpi=150)
    plt.close(fig)


def recorded_densities(model, kspace, index, angle, turn):
    steps = 1 if isinstance(model, ev.LOUPE) else model.num_step
    seen = []

    def record(density, centre, a):
        turned = turn(density, centre, a)
        seen.append(ev.centred(turned.masked_fill(centre, 0)[0].cpu().numpy()))
        return turned

    turned_rollout(model, kspace, ev.thresholds(index, steps), angle, record)
    return seen


def densities(models, ds, out, device):
    index = int(np.argmax([abs(ds.meta(i)[2]) for i in range(len(ds))]))
    kspace, (file, sl, angle) = ds[index][0][None].to(device), ds.meta(index)
    rows = {'unturned': lambda density, centre, a: density, 'emptied, bilinear': turn_with_empty_centre,
            'filled, bilinear': filled_turn('bilinear'), 'filled, nearest': filled_turn('nearest')}
    fig, axes = plt.subplots(len(rows), 5, figsize=(11, 9))
    for r, (name, turn) in enumerate(rows.items()):
        maps = recorded_densities(models['Fb'], kspace, index, angle, turn) + recorded_densities(models['L'], kspace, index, angle, turn)
        for c, m in enumerate(maps):
            ax = axes[r, c]
            ax.imshow(m[32:96, 32:96], cmap='magma', vmin=0, vmax=np.percentile(m, 99.5))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if r == 0:
                ax.set_title(f'Fb, step {c + 1}' if c < 4 else 'L (one step)', fontsize=9)
            if c == 0:
                ax.set_ylabel(name, fontsize=9)
    fig.suptitle(f'Sampling density, central 64 x 64 of k-space, DC in the middle. {file} slice {sl}, tilt {angle:+.1f}°. '
                 'The black square is the always-sampled centre', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'densities.png', dpi=130)
    plt.close(fig)


@torch.no_grad()
def recons(models, ds, picks, out, device):
    for k, i in enumerate(map(int, picks)):
        kspace, target, _ = ds[i]
        file, sl, angle = ds.meta(i)
        t = target[0].numpy()
        fig, axes = plt.subplots(3, 4, figsize=(10.5, 8.2))
        axes[0, 0].imshow(t, cmap='gray', vmin=0, vmax=t.max())
        axes[0, 0].set_title(f'target\n{file} slice {sl}, {angle:+.1f}°', fontsize=8)
        for c, arm in enumerate(ARMS, start=1):
            model = models[arm]
            prob = model.turned_prob_map(torch.tensor([angle], device=device)) if arm != 'L' else None
            recon, masks, _ = ev.rollout(model, kspace[None].to(device), ev.thresholds(i, 1), prob)
            recon, mask = recon.cpu().numpy(), ev.centred(masks[0].cpu().numpy())
            ssim, psnr, _ = ev.paper_metrics(t, recon)
            axes[0, c].imshow(recon, cmap='gray', vmin=0, vmax=t.max())
            axes[0, c].set_title(f'{ARMS[arm][1]}\nSSIM x100 {100 * ssim:.2f}, {psnr:.2f} dB', fontsize=8)
            axes[1, c].imshow(np.abs(recon - t), cmap='magma', vmin=0, vmax=t.max() / 5)
            axes[1, c].set_title(f'{arm} |error| (x5)', fontsize=8)
            axes[2, c].imshow(mask, cmap='gray')
            axes[2, c].set_title(f'{arm} mask, {mask.mean():.3f} of k-space', fontsize=8)
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
        for ax in axes[1:, 0]:
            ax.axis('off')
        fig.suptitle('Seed 42. All three arms draw their mask in one step; DC in the middle', fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f'recon_{k + 1}.png', dpi=130)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--parked-runs', type=Path, required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--summary', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    folders = {'T': args.runs, 'An': args.runs, 'L': args.parked_runs, 'Fb': args.parked_runs}
    training_curves(folders, args.out)
    contrasts(json.loads((args.summary / 'summary.json').read_text()),
              json.loads((args.summary / 'turning_costs.json').read_text()), args.out)
    ds = ev.dataset(argparse.Namespace(data_root=args.data_root, split='test'), 'paper')
    models = {arm: ev.load(folder / f'{arm}_s42_rot', 'best_model.pt', args.device)[0] for arm, folder in folders.items()}
    densities(models, ds, args.out, args.device)
    picks = np.load(args.results / 'L_s42_rot__test_tilted.npz', allow_pickle=True)['example_index']
    recons(models, ds, picks, args.out, args.device)


if __name__ == '__main__':
    main()
