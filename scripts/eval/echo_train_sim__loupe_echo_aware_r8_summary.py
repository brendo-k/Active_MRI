"""Summary of echo_train_sim__loupe_echo_aware_r8: the frozen criteria, the secondary readouts and the mask figure.

Reads the scores of scripts/launch/local/echo_train_sim__loupe_echo_aware_r8.sh score (E_s<seed>: the aware run;
U_s<seed>_echo: the unaware run in E_s<seed>'s echo-train acquisition; U_s<seed>_off: the unaware run echo-off) and the
runs' learned LOUPE probabilities.

    python scripts/eval/echo_train_sim__loupe_echo_aware_r8_summary.py \
        --runs /export/scratch/bkadota/echo_train_sim__loupe_echo_aware_r8/runs \
        --scores /export/scratch/bkadota/echo_train_sim__loupe_echo_aware_r8/scores \
        --report reports/echo_train_sim__loupe_echo_aware_r8
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import _path  # noqa: F401
from activemri.samplers.loupe import ProbMask

SEEDS = (42, 43, 44)
PASS_MEAN_DB = 0.10
METRICS = ('psnr', 'ssim', 'nmse')


def scores(folder, name):
    summary = json.loads((folder / f'{name}.json').read_text())
    arrays = np.load(folder / f'{name}.npz')
    return summary, {metric: arrays[metric].mean(axis=1) for metric in METRICS}, arrays['dataset_index']


def logits(run):
    return torch.load(run / 'last_model.pt', map_location='cpu', weights_only=False)['model'][
        'sampler.mask_net.mask'].float()


def probability(run):
    checkpoint = torch.load(run / 'last_model.pt', map_location='cpu', weights_only=False)
    values = checkpoint['model']['sampler.mask_net.mask'].float()
    mask_net = ProbMask(tuple(values.shape[1:3]), checkpoint['options'].slope)
    with torch.no_grad():
        mask_net.mask.copy_(values)
        return mask_net(torch.zeros(1, *values.shape[1:3], 2)).squeeze().numpy()


def trained_locations(runs, seeds):
    """[H, W] bool: locations whose logits moved in training. U_s and E_s start from the same seeded logits, so a
    location both runs of every seed pair still hold bit for bit is one no FLAIR slice ever acquired (no gradient)."""
    untouched = np.all([(logits(runs / f'U_s{s}') == logits(runs / f'E_s{s}')).squeeze().numpy() for s in seeds], axis=0)
    return ~untouched


def ky_statistics(p, trained):
    """Columns are ky. Centre of mass of p along ky (columns from the centre) and the share left of the centre column,
    over the trained locations only (the untrained ones sit at p ~ 0.5 in both arms)."""
    profile = (p * trained).sum(axis=0)
    centre = p.shape[1] // 2
    columns = np.arange(p.shape[1]) - centre
    return {'ky_centre_of_mass': float((profile * columns).sum() / profile.sum()),
            'share_left_of_centre': float(profile[:centre].sum() / profile.sum())}


def mean_sd(values):
    values = np.asarray(values, dtype=float)
    return {'mean': float(values.mean()), 'sd': float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            'values': [float(v) for v in values]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    args = parser.parse_args()

    per_seed, guards = {}, {}
    for seed in args.seeds:
        aware_summary, aware, aware_slices = scores(args.scores, f'E_s{seed}')
        echo_summary, unaware_echo, echo_slices = scores(args.scores, f'U_s{seed}_echo')
        off_summary, unaware_off, off_slices = scores(args.scores, f'U_s{seed}_off')
        if not (np.array_equal(aware_slices, echo_slices) and np.array_equal(aware_slices, off_slices)):
            raise SystemExit(f'seed {seed}: the three scores cover different slices')
        if echo_summary['echo_world'] is None or not echo_summary['echo_train']['enabled']:
            raise SystemExit(f'U_s{seed}_echo was not scored in an echo-train world')
        difference = aware['psnr'] - unaware_echo['psnr']
        per_seed[seed] = {
            'E_echo': {m: float(aware[m].mean()) for m in METRICS},
            'U_echo': {m: float(unaware_echo[m].mean()) for m in METRICS},
            'U_off': {m: float(unaware_off[m].mean()) for m in METRICS},
            'delta_psnr_db': float(difference.mean()),
            'delta_psnr_slices_positive': float((difference > 0).mean()),
            'delta_ssim': float((aware['ssim'] - unaware_echo['ssim']).mean()),
            'echo_train_cost_db': float((unaware_off['psnr'] - aware['psnr']).mean()),
            'ignoring_cost_db': float((unaware_off['psnr'] - unaware_echo['psnr']).mean()),
            'slices': int(len(aware_slices)),
        }
        guards[seed] = {name: summary['guards']['ssim_pooled']
                        for name, summary in (('E_echo', aware_summary), ('U_echo', echo_summary),
                                              ('U_off', off_summary))}

    deltas = [per_seed[s]['delta_psnr_db'] for s in args.seeds]
    mean_delta = float(np.mean(deltas))
    verdict = ('pass' if mean_delta >= PASS_MEAN_DB and all(d > 0 for d in deltas)
               else 'fail' if mean_delta <= 0 else 'inconclusive')
    lowest_ssim = min(v for g in guards.values() for v in g.values())

    trained = trained_locations(args.runs, args.seeds)
    maps, masks = {}, {}
    for arm in ('U', 'E'):
        for seed in args.seeds:
            name = f'{arm}_s{seed}'
            maps[name] = probability(args.runs / name)
            masks[name] = {**ky_statistics(maps[name], trained), 'mean_p_trained': float(maps[name][trained].mean())}
    mask_summary = {arm: {key: mean_sd([masks[f'{arm}_s{s}'][key] for s in args.seeds])
                          for key in masks[f'{arm}_s{args.seeds[0]}']} for arm in ('U', 'E')}
    mean_maps = {arm: np.mean([maps[f'{arm}_s{s}'] for s in args.seeds], axis=0) for arm in ('U', 'E')}
    seed_corr = {f'{a}_s{s}~{b}_s{t}': float(np.corrcoef(maps[f'{a}_s{s}'][trained], maps[f'{b}_s{t}'][trained])[0, 1])
                 for a, b in (('U', 'U'), ('E', 'E'), ('U', 'E')) for s in args.seeds for t in args.seeds
                 if (a, s) < (b, t) or (a != b and s == t)}

    summary = {
        'criteria': {'readout': 'delta = PSNR(E_s) - PSNR(U_s), both in the echo world, dB',
                     'pass': f'mean >= {PASS_MEAN_DB} dB and every seed > 0', 'fail': 'mean <= 0 dB',
                     'mean_delta_psnr_db': mean_delta, 'per_seed_delta_psnr_db': deltas, 'verdict': verdict,
                     'lowest_ssim': float(lowest_ssim), 'ssim_at_least_0.80': bool(lowest_ssim >= 0.80)},
        'per_seed': per_seed,
        'secondary': {
            'echo_train_cost_db (U_off - E_echo)': mean_sd([per_seed[s]['echo_train_cost_db'] for s in args.seeds]),
            'ignoring_cost_db (U_off - U_echo)': mean_sd([per_seed[s]['ignoring_cost_db'] for s in args.seeds]),
            'masks': mask_summary, 'mask_correlations (over trained locations)': seed_corr,
            'trained_locations': {'share_of_grid': float(trained.mean()),
                                  'untrained_columns': int((~trained).all(axis=0).sum())},
        },
        'mask_per_run': masks,
        'ssim_guards': guards,
    }
    args.report.mkdir(parents=True, exist_ok=True)
    (args.report / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    figure, axes = plt.subplots(2, len(args.seeds) + 2, figsize=(4 * (len(args.seeds) + 2), 8), layout='constrained')
    for row, arm in enumerate(('U', 'E')):
        for column, seed in enumerate(args.seeds):
            axes[row, column].imshow(maps[f'{arm}_s{seed}'], cmap='gray', vmin=0, vmax=1)
            axes[row, column].set_title(f'{arm}_s{seed} ({"unaware" if arm == "U" else "aware"}) p')
            axes[row, column].axis('off')
        axes[row, -2].imshow(mean_maps[arm], cmap='gray', vmin=0, vmax=1)
        axes[row, -2].set_title(f'{arm} mean over seeds')
        axes[row, -2].axis('off')
    difference = mean_maps['E'] - mean_maps['U']
    limit = np.abs(difference).max()
    image = axes[0, -1].imshow(difference, cmap='RdBu_r', vmin=-limit, vmax=limit)
    axes[0, -1].set_title('E mean - U mean (p)')
    axes[0, -1].axis('off')
    figure.colorbar(image, ax=axes[0, -1], shrink=0.7)
    columns = np.arange(mean_maps['U'].shape[1]) - mean_maps['U'].shape[1] // 2
    for arm, colour in (('U', '#5b8def'), ('E', '#e8833a')):
        for seed in args.seeds:
            axes[1, -1].plot(columns, maps[f'{arm}_s{seed}'].mean(axis=0), color=colour, alpha=0.5, lw=1)
        axes[1, -1].plot([], [], color=colour, label={'U': 'unaware', 'E': 'aware'}[arm])
    axes[1, -1].set_xlabel('ky column from centre (px); echoes run left (first) to right (last)')
    axes[1, -1].set_ylabel('mean p over kz rows')
    axes[1, -1].legend()
    figures = args.report / 'figures'
    figures.mkdir(exist_ok=True)
    figure.savefig(figures / 'masks.png', dpi=110)
    print(json.dumps(summary['criteria'], indent=1))
    print(json.dumps(summary['secondary']['masks'], indent=1))


if __name__ == '__main__':
    main()
