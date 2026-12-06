"""Tables, maps, curves, reconstructions and figures for loss_domain__loupe_sense_phase_knee_r8.

Stages (run from the repo root):
    maps     the learned LOUPE maps p(k) = sigmoid(slope * w), tied when point-symmetric -> analysis/maps.npz (checkpoints)
    recons   seed-42 reconstructions on the median slice of each condition, draw seed 1234 -> analysis/recons.npz (GPU)
    tables   per-run scores, whole-map right-of-DC share, paired free - sym and interaction with a volume bootstrap
             -> summary.json (needs scores/, analysis/maps.npz, analysis/layout.json, analysis/realness.json)
    curves   validation PSNR and losses per epoch from logs/<run>.train.log -> curves.json
    figures  figures/*.png from the files above

    python reports/loss_domain__loupe_sense_phase_knee_r8/analysis/summarise.py <stage> [...] [--runs-dir DIR]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
REPORT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'scripts' / 'eval')]

ARMS = [f'{c}{m}_{s}_s{seed}' for c, seeds in (('K', (42, 43)), ('T', (42,))) for seed in seeds
        for m in ('c', 'cvc') for s in ('free', 'sym')]
CENTRE, CALIBRATION_HALF_WIDTH = 160, 5
BOOTSTRAP_DRAWS = 10_000
MAPS = {'c': 'old maps', 'cvc': 'virtual-coil maps'}
MASK = {'free': 'free map', 'sym': 'point-symmetric map'}


def parts(arm):
    contrast, maps, mask, seed = re.fullmatch(r'(K|T)(c|cvc)_(free|sym)_s(\d+)', arm).groups()
    return contrast, maps, mask, int(seed)


def label(arm):
    contrast, maps, mask, _ = parts(arm)
    return f"{'knee' if contrast == 'K' else 'T2'}, {MAPS[maps]}, {MASK[mask]}"


def point_reflected(array):
    return np.roll(np.flip(array, axis=(0, 1)), shift=(1, 1), axis=(0, 1))


def outside_calibration():
    rows, columns = np.indices((320, 320))
    return ~((np.abs(rows - CENTRE) <= CALIBRATION_HALF_WIDTH) & (np.abs(columns - CENTRE) <= CALIBRATION_HALF_WIDTH))


def stage_maps(args):
    import torch
    maps = {}
    for arm in ARMS:
        checkpoint = torch.load(args.runs_dir / arm / 'last_model.pt', map_location='cpu', weights_only=False)
        options = checkpoint['options']
        logits = checkpoint['model']['sampler.mask_net.mask'][0, :, :, 0].float().numpy()
        if getattr(options, 'loupe_point_symmetric', False):
            logits = (logits + point_reflected(logits)) / 2
        maps[arm] = (1 / (1 + np.exp(-float(options.slope) * logits))).astype(np.float32)
    np.savez_compressed(REPORT / 'analysis' / 'maps.npz', **maps)


def stage_recons(args):
    import types
    import torch
    from eval_multistep_adaptivity import labelled, load_run, val_data
    from activemri.utils.multistep import step_thresholds
    device = torch.device('cuda')
    data_args = types.SimpleNamespace(workers=4, val_half='dev', data_root=[])
    out = {}
    for contrast, reference, conditions in (('K', 'Kc_free_s42', ('knee-PD', 'knee-PDFS')), ('T', 'Tc_free_s42', ('T2',))):
        scores = np.load(REPORT / 'scores' / f'{reference}.npz', allow_pickle=True)
        psnr = scores['psnr'].mean(1)
        picks = {}
        for condition in conditions:
            rows = np.arange(len(psnr)) if condition == 'T2' else np.flatnonzero(scores['condition'] == condition)
            picks[condition] = int(rows[np.argsort(psnr[rows])][len(rows) // 2])
        dataset = collate = None
        for arm in [f'{contrast}{m}_{s}_s42' for m in ('c', 'cvc') for s in ('free', 'sym')]:
            model, checkpoint = load_run(args.runs_dir / arm, 'last_model.pt', device)
            if dataset is None:
                dataset, collate = val_data(args.runs_dir / arm, data_args)
            arm_scores = np.load(REPORT / 'scores' / f'{arm}.npz', allow_pickle=True)
            for condition, row in picks.items():
                index = int(scores['dataset_index'][row])
                part = labelled(collate([dataset[index]]), checkpoint['options'], device)
                with torch.no_grad():
                    maps, _ = model.sense_maps_for(part['kspace'])
                    thresholds = step_thresholds(1234, np.array([index]), model.num_step, model.shape, device)
                    masks, _ = model.sample_trajectory(part['kspace'], part['labels'], thresholds)
                    image = model.reconstruct_from_mask(part['kspace'], masks[-1], maps, part['labels'])
                key = condition.replace('-', '_')
                out.setdefault(f'{key}__target', part['target'][0, 0].float().cpu().numpy())
                out.setdefault(f'{key}__metric_mask', part['metric_mask'][0, 0].cpu().numpy())
                out.setdefault(f'{key}__where', np.array([str(scores['volume'][row]), str(scores['slice_id'][row])]))
                out[f'{key}__{arm}'] = image.abs().reshape(image.shape[-2:]).float().cpu().numpy()
                out[f'{key}__{arm}__mask'] = masks[-1].reshape(masks[-1].shape[-2:]).float().cpu().numpy()
                out[f'{key}__{arm}__psnr'] = np.array(arm_scores['psnr'][row, 0])
            del model
            torch.cuda.empty_cache()
    np.savez_compressed(REPORT / 'analysis' / 'recons.npz', **out)


def load_scores(arm):
    z = np.load(REPORT / 'scores' / f'{arm}.npz', allow_pickle=True)
    return {'psnr': z['psnr'].mean(1), 'ssim': z['ssim'].mean(1), 'volume': z['volume'], 'slice_id': z['slice_id'],
            'condition': z['condition']}


def bootstrap(delta, volume, rng):
    """Mean of a per-slice difference and its 95% CI from resampling volumes with replacement."""
    volumes = np.unique(volume)
    members = [np.flatnonzero(volume == v) for v in volumes]
    sums, counts = np.array([delta[m].sum() for m in members]), np.array([len(m) for m in members])
    pick = rng.integers(0, len(volumes), (BOOTSTRAP_DRAWS, len(volumes)))
    resampled = sums[pick].sum(1) / counts[pick].sum(1)
    return {'mean': float(delta.mean()), 'ci95': [float(np.percentile(resampled, 2.5)), float(np.percentile(resampled, 97.5))]}


def paired(a, b):
    first, second = load_scores(a), load_scores(b)
    if not ((first['volume'] == second['volume']).all() and (first['slice_id'] == second['slice_id']).all()):
        raise ValueError(f'{a} and {b} were scored on different slices')
    return first['psnr'] - second['psnr'], first['volume'], first['condition']


def stage_tables(args):
    rng = np.random.default_rng(0)
    maps = np.load(REPORT / 'analysis' / 'maps.npz')
    layout = json.loads((REPORT / 'analysis' / 'layout.json').read_text())
    realness = json.loads((REPORT / 'analysis' / 'realness.json').read_text())
    keep = outside_calibration()
    columns = np.indices((320, 320))[1]
    runs = {}
    for arm in ARMS:
        s, scored = load_scores(arm), json.loads((REPORT / 'scores' / f'{arm}.json').read_text())
        p = maps[arm]
        runs[arm] = {
            'label': label(arm), 'psnr_dB': float(s['psnr'].mean()), 'ssim': float(s['ssim'].mean()),
            **{f'psnr_{c}_dB': float(s['psnr'][s['condition'] == c].mean()) for c in np.unique(s['condition'])},
            'right_of_dc_share_whole_map': float(p[keep & (columns > CENTRE)].sum() / p[keep & (columns != CENTRE)].sum()),
            'right_of_dc_share_by_band': layout[arm]['right_share_by_band'],
            'conjugate_overlap': layout[arm]['conjugate_overlap'],
            'imaginary_share_target_pct': 100 * realness[arm]['target_median'],
            'imaginary_share_recon_pct': 100 * realness[arm]['recon_median'],
            'realised_fraction': scored['means']['realised_fraction']['all'],
            'guards': {k: scored['guards'][k] for k in ('ssim_at_least_0.80', 'realised_fraction_within_0.002')},
            'failed_reconstructions_below_20dB': len(scored['guards']['failed_reconstructions_below_20dB']),
            'trained_at': scored['training_code']['commit'], 'slices': scored['slices']['count'],
        }
    pairs = {}
    for contrast, seeds in (('K', (42, 43)), ('T', (42,))):
        for seed in seeds:
            old, volume, condition = paired(f'{contrast}c_free_s{seed}', f'{contrast}c_sym_s{seed}')
            vc, _, _ = paired(f'{contrast}cvc_free_s{seed}', f'{contrast}cvc_sym_s{seed}')
            vc_free, _, _ = paired(f'{contrast}cvc_free_s{seed}', f'{contrast}c_free_s{seed}')
            vc_sym, _, _ = paired(f'{contrast}cvc_sym_s{seed}', f'{contrast}c_sym_s{seed}')
            row = {'free_minus_sym_old_maps': bootstrap(old, volume, rng), 'free_minus_sym_vc_maps': bootstrap(vc, volume, rng),
                   'interaction': bootstrap(old - vc, volume, rng), 'vc_minus_old_free': bootstrap(vc_free, volume, rng),
                   'vc_minus_old_sym': bootstrap(vc_sym, volume, rng)}
            if contrast == 'K':
                for c in np.unique(condition):
                    m = condition == c
                    row[f'free_minus_sym_old_maps_{c}'] = bootstrap(old[m], volume[m], rng)
                    row[f'free_minus_sym_vc_maps_{c}'] = bootstrap(vc[m], volume[m], rng)
                    row[f'interaction_{c}'] = bootstrap((old - vc)[m], volume[m], rng)
            pairs[f'{contrast}_s{seed}'] = row
    verdicts = {}
    for seed in (42, 43):
        old, vc = runs[f'Kc_free_s{seed}']['right_of_dc_share_whole_map'], runs[f'Kcvc_free_s{seed}']['right_of_dc_share_whole_map']
        interaction = pairs[f'K_s{seed}']['interaction']
        maps_cause = old <= 0.20 and vc >= 0.40 and interaction['mean'] >= 0.10 and interaction['ci95'][0] > 0
        not_maps = abs(vc - old) <= 0.08 and interaction['ci95'][0] <= 0 <= interaction['ci95'][1]
        verdicts[f's{seed}'] = 'maps cause it' if maps_cause else 'not the maps' if not_maps else 'partly'
    valid = all(runs[a]['imaginary_share_target_pct'] >= 10 if 'cvc' in a else runs[a]['imaginary_share_target_pct'] <= 5
                for a in ARMS) and all(all(r['guards'].values()) for r in runs.values())
    verdict = 'inconclusive' if not valid or len(set(verdicts.values())) > 1 else verdicts['s42']
    summary = {'runs': runs, 'pairs': pairs, 'verdict_by_seed': verdicts, 'valid': valid, 'verdict': verdict,
               'bootstrap': f'{BOOTSTRAP_DRAWS} volume resamples, seed 0'}
    (REPORT / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    for arm, r in runs.items():
        print(f"{arm:14s} {r['psnr_dB']:.2f} dB SSIM {r['ssim']:.3f} right {r['right_of_dc_share_whole_map']:.3f} "
              f"imag {r['imaginary_share_target_pct']:.1f}%")
    for key, row in pairs.items():
        print(key, {k: f"{v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for k, v in row.items()})
    print('verdict', verdicts, valid, verdict)


def stage_curves(args):
    curves = {}
    for arm in ARMS:
        psnr, train, val = [], [], []
        for line in (REPORT / 'logs' / f'{arm}.train.log').read_text().splitlines():
            if m := re.search(r'\] - \[(?:knee|brain)\] .*PSNR=([\d.]+)', line):
                psnr.append(float(m.group(1)))
            if m := re.search(r'TrainLoss = ([\d.]+) ValLoss = ([\d.]+)', line):
                train.append(float(m.group(1)))
                val.append(float(m.group(2)))
        if not len(psnr) == len(train) == 100:
            raise ValueError(f'{arm}: {len(psnr)} validation and {len(train)} epoch lines, expected 100')
        curves[arm] = {'val_psnr_trainer_dB': psnr, 'train_loss': train, 'val_loss': val}
    (REPORT / 'curves.json').write_text(json.dumps(curves) + '\n')


def stage_figures(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = REPORT / 'figures'
    maps = np.load(REPORT / 'analysis' / 'maps.npz')
    summary = json.loads((REPORT / 'summary.json').read_text())
    curves = json.loads((REPORT / 'curves.json').read_text())
    recons = np.load(REPORT / 'analysis' / 'recons.npz')
    colour = {'c': '#2a6fdb', 'cvc': '#1aa37a'}

    groups = (('K', 42), ('K', 43), ('T', 42))
    fig, axes = plt.subplots(3, 4, figsize=(12, 9.4))
    for row, (contrast, seed) in enumerate(groups):
        for col, (m, s) in enumerate((m, s) for m in ('c', 'cvc') for s in ('free', 'sym')):
            arm = f'{contrast}{m}_{s}_s{seed}'
            ax = axes[row, col]
            ax.imshow(maps[arm], cmap='magma', vmin=0, vmax=1)
            ax.set_title(f"{'knee' if contrast == 'K' else 'T2'} s{seed}: {MAPS[m]}, {MASK[s]}\n"
                         f"right of DC {summary['runs'][arm]['right_of_dc_share_whole_map']:.3f}", fontsize=8.5)
            ax.axis('off')
    fig.suptitle('Learned LOUPE maps p(k), phase-encode left to right, DC at centre, scale 0-1', fontsize=10)
    fig.tight_layout()
    fig.savefig(figures / 'loupe_maps.png', dpi=110)
    plt.close(fig)

    keep = outside_calibration()
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=False)
    for ax, (contrast, seed) in zip(axes, groups):
        for m in ('c', 'cvc'):
            for s in ('free', 'sym'):
                arm = f'{contrast}{m}_{s}_s{seed}'
                ax.plot(np.arange(320) - CENTRE, (maps[arm] * keep).sum(0), color=colour[m], ls='-' if s == 'free' else '--',
                        lw=1.2, label=f'{MAPS[m]}, {MASK[s]}')
        ax.set_title(f"{'knee' if contrast == 'K' else 'T2'}, seed {seed}", fontsize=9)
        ax.set_xlabel('phase-encode column from DC')
        ax.set_ylabel('sum of p(k) over readout')
    axes[0].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(figures / 'column_profiles.png', dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    epochs = np.arange(1, 101)
    for ax, (contrast, seed) in zip(axes, groups):
        finals = []
        for m in ('c', 'cvc'):
            for s in ('free', 'sym'):
                arm = f'{contrast}{m}_{s}_s{seed}'
                y = np.array(curves[arm]['val_psnr_trainer_dB'])
                finals.append(y[-1])
                ax.plot(epochs, y, color=colour[m], ls='-' if s == 'free' else '--', lw=1.1, label=f'{MAPS[m]}, {MASK[s]}')
        ax.set_ylim(min(finals) - 1.5, max(finals) + 0.4)
        ax.axvline(90, color='0.6', lw=0.8, ls=':')
        ax.set_title(f"{'knee' if contrast == 'K' else 'T2'}, seed {seed}: trainer val PSNR (dB)", fontsize=9)
        ax.set_xlabel('epoch')
    axes[0].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(figures / 'curves.png', dpi=110)
    plt.close(fig)

    for condition in ('knee_PD', 'knee_PDFS', 'T2'):
        contrast = 'T' if condition == 'T2' else 'K'
        arms = [f'{contrast}{m}_{s}_s42' for m in ('c', 'cvc') for s in ('free', 'sym')]
        target, mm = recons[f'{condition}__target'], recons[f'{condition}__metric_mask']
        ys, xs = np.nonzero(mm)
        crop = (slice(max(ys.min() - 4, 0), ys.max() + 5), slice(max(xs.min() - 4, 0), xs.max() + 5))
        top = np.percentile(target[mm > 0], 99.5)
        fig, axes = plt.subplots(3, 5, figsize=(13, 8.4))
        axes[0, 0].imshow(target[crop], cmap='gray', vmin=0, vmax=top)
        axes[0, 0].set_title('target (RSS)', fontsize=8.5)
        for i, arm in enumerate(arms, start=1):
            image = recons[f'{condition}__{arm}']
            _, m, s, _ = parts(arm)
            axes[0, i].imshow(image[crop], cmap='gray', vmin=0, vmax=top)
            axes[0, i].set_title(f"{MAPS[m]}, {MASK[s]}\n{float(recons[f'{condition}__{arm}__psnr']):.2f} dB", fontsize=8.5)
            axes[1, i].imshow((np.abs(image - target) * (mm > 0))[crop], cmap='inferno', vmin=0, vmax=0.2 * top)
            axes[2, i].imshow(recons[f'{condition}__{arm}__mask'], cmap='gray', vmin=0, vmax=1)
        axes[1, 0].text(0.5, 0.5, '|output - target|\n0 to 20% of peak', ha='center', va='center', fontsize=8.5)
        axes[2, 0].text(0.5, 0.5, 'mask drawn\n(draw seed 1234)', ha='center', va='center', fontsize=8.5)
        for ax in axes.flat:
            ax.axis('off')
        volume, slice_id = recons[f'{condition}__where']
        fig.suptitle(f'{condition.replace("_", " ")}, median slice by old-maps free-map PSNR: {volume}, slice {slice_id}, seed 42',
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(figures / f'recons_{condition}.png', dpi=100)
        plt.close(fig)


STAGES = {'maps': stage_maps, 'recons': stage_recons, 'tables': stage_tables, 'curves': stage_curves,
          'figures': stage_figures}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stages', nargs='+', choices=list(STAGES))
    parser.add_argument('--runs-dir', type=Path, default=Path('/export/scratch/bkadota/loss_domain__loupe_sense_phase_knee_r8/runs'))
    arguments = parser.parse_args()
    for stage in arguments.stages:
        STAGES[stage](arguments)
