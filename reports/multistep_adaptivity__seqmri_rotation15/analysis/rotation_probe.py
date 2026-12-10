"""Readout b of reports/multistep_adaptivity__seqmri_rotation15/proposal.md: does a run's sampling density turn by the
angle its slice is turned?

Every dev slice is loaded upright (0°) and turned by each angle in ANGLES with the training loader's own rotation
(`activemri.utils.rotation.rotate_kspace`, through `datasets.rotation_angle_deg`): the same fixed k-space region at every
angle, rotated-in image corners filled with the slice's noise. Each run draws its trajectory for every version, with the
draw thresholds turned by the same angle (nearest-neighbour, `rotate_map`), so an exactly equivariant sampler would draw
turned masks.

Density: each step's sampling scores before the budget rescaling (`unscaled`; LOUPE's sigmoid map, seqmri_2d's
softplus over its slice maximum), per step and summed over steps. With p the density on the upright slice, q on the
slice turned by θ, R_θ p the upright density turned by bilinear interpolation (`rotate_map`), and z standardising
(mean 0, SD 1) over Ω, the k-space acquired in both orientations outside both calibration centres:

    d = z(R_θ p) - z(p),    w = <z(q) - z(p), d> / <d, d>     0: the density stays put; 1: it turns with the head.

Pooled w = sum of numerators over the sum of denominators, over slices (and over angles for the pooled-over-angles
value); 95% CI from 2,000 resamples of whole volumes. <d, d> per slice at |θ| = 15° is reported as well: a density that
is nearly rotation-symmetric has a small <d, d>, and its w is noise (criterion 1's guard compares F's with F_lrs's).

Also PSNR (trainer convention, in each version's own metric mask) at every angle.

    python reports/multistep_adaptivity__seqmri_rotation15/analysis/rotation_probe.py score \\
        --runs-dir /export/scratch/bkadota/seqmri_rotation15_sync/runs \\
        --lr-bias-runs-dir /export/scratch/bkadota/lrb_r8_sync/runs \\
        --fscr1-runs-dir /export/scratch/bkadota/multistep_adaptivity_sync/runs \\
        --data-root 'hpc=/export/scratch/bkadota/fastmri_raw/{anatomy}' --train-tier S
    python reports/multistep_adaptivity__seqmri_rotation15/analysis/rotation_probe.py summarise
    python reports/multistep_adaptivity__seqmri_rotation15/analysis/rotation_probe.py figure
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / 'scripts'), str(REPO / 'scripts' / 'eval')]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import eval_multistep_adaptivity as ema  # noqa: E402
from activemri.utils.multistep import masked_slice_metrics, step_thresholds  # noqa: E402
from activemri.utils.rotation import rotate_map  # noqa: E402

REPORT = Path(__file__).resolve().parents[1]
OUT = REPORT / 'rotation'
MAX_DEG = 15.0
ANGLES = (-15.0, -7.5, 7.5, 15.0)
DRAW_SEED = 1234
BOOTSTRAP = 2000
RUNS = [  # (short name, run directory name, which runs folder)
    ('F', 'F_4_s42_rot15_tF', 'runs'), ('Fb', 'Fb_4_s42_rot15_tF', 'runs'), ('L', 'L_1_s42_rot15_tF', 'runs'),
    ('F_lrs', 'F_4_s42_lrs_tF', 'lr_bias'), ('Fb_lrs', 'Fb_4_s42_lrs_tF', 'lr_bias'),
    ('L_fscr1', 'L_1_s42_fscr1_tF', 'fscr1'),
    ('F_1e5', 'F_4_s42_rot15_lrs1e5', 'runs'),
]
PAIRS = [('F', 'Fb'), ('F_lrs', 'Fb_lrs'), ('F_1e5', 'Fb')]  # F_1e5 has no own twin: Fb at 1e-4 stands in


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    scoring = commands.add_parser('score')
    scoring.add_argument('--runs-dir', type=Path, required=True, help="this experiment's runs")
    scoring.add_argument('--lr-bias-runs-dir', type=Path, required=True, help='F_lrs / Fb_lrs (upright references)')
    scoring.add_argument('--fscr1-runs-dir', type=Path, required=True, help='L_fscr1 (upright reference)')
    scoring.add_argument('--data-root', action='append', default=[], metavar='SOURCE=DIR')
    scoring.add_argument('--train-tier', default=None, help='load this train tier (the val set does not depend on it)')
    scoring.add_argument('--runs', nargs='*', default=None, help='short names; default all')
    scoring.add_argument('--chunk', type=int, default=4)
    scoring.add_argument('--workers', type=int, default=8)
    scoring.add_argument('--limit', type=int, default=None, help='first N dev slices only (smoke tests)')
    scoring.add_argument('--device', default='cuda')
    scoring.add_argument('--out', type=Path, default=OUT)
    summarising = commands.add_parser('summarise')
    summarising.add_argument('--out', type=Path, default=OUT)
    drawing = commands.add_parser('figure')
    drawing.add_argument('--out', type=Path, default=OUT)
    drawing.add_argument('--figure', type=Path, default=REPORT / 'figures' / 'rotation_probe.png')
    return parser.parse_args()


def densities(details):
    """[steps, B, H, W] sampling scores of each step before the budget rescaling."""
    return torch.stack([d['unscaled'][:, 0].float() for d in details])


def standardised(x, region):
    """z-scores of x [..., B, H, W] over `region` [B, H, W], zero outside it."""
    count = region.flatten(-2).sum(-1).clamp(min=1)[..., None, None]
    mean = (x * region).flatten(-2).sum(-1)[..., None, None] / count
    std = ((((x - mean) * region) ** 2).flatten(-2).sum(-1)[..., None, None] / count).sqrt().clamp(min=1e-12)
    return (x - mean) / std * region


def projections(p, q, angle, region):
    """(numerator, denominator) of w for densities p (upright) and q (turned by `angle`), [..., B, H, W]."""
    zp, zq, zt = standardised(p, region), standardised(q, region), standardised(rotate_map(p, angle), region)
    d = zt - zp
    return (zq - zp).mul(d).flatten(-2).sum(-1), d.mul(d).flatten(-2).sum(-1)


def comparison_region(valid, centre, angle):
    """Ω for one angle, [B, H, W]: acquired in both orientations, outside both calibration centres."""
    turned_valid = rotate_map(valid, angle, mode='nearest')
    turned_centre = rotate_map(centre, angle, mode='nearest')
    return valid * turned_valid * (1 - centre) * (1 - turned_centre)


def angle_data_args(args, angle):
    return SimpleNamespace(workers=args.workers, val_half='dev', data_root=args.data_root, chunk=args.chunk,
                           rotation_max_deg=MAX_DEG, rotation_angle=angle)


@torch.no_grad()
def score_run(run, args):
    model, checkpoint = ema.load_run(run, 'last_model.pt', args.device)
    options = checkpoint['options']
    versions = {}
    for angle in (0.0, *ANGLES):
        dataset, collate = ema.val_data(run, angle_data_args(args, angle))
        versions[angle] = (dataset, collate)
    count = len(versions[0.0][0]) if args.limit is None else min(args.limit, len(versions[0.0][0]))
    indices = np.arange(count)
    loaders = {angle: ema.loader(dataset, indices, collate, args) for angle, (dataset, collate) in versions.items()}
    rows = {key: [] for key in ('volume', 'slice_id', 'num', 'den', 'num_steps', 'den_steps', 'psnr')}
    example = None
    start = 0
    for batches in zip(*(loaders[angle] for angle in (0.0, *ANGLES))):
        batches = dict(zip((0.0, *ANGLES), batches))
        upright = batches[0.0]
        chunk = indices[start:start + len(upright['fname'])]
        start += len(chunk)
        for angle, batch in batches.items():
            if list(batch['fname']) != list(upright['fname']) or batch['slice_id'].tolist() != upright['slice_id'].tolist():
                raise RuntimeError(f'the {angle}° loader is out of step with the upright one')
        thresholds = step_thresholds(DRAW_SEED, chunk, model.num_step, model.shape, args.device)
        part = ema.labelled(upright, options, args.device)
        masks, details = model.sample_trajectory(part['kspace'], part['labels'], thresholds)
        p = densities(details)
        centre, valid = (m[:, 0].float() for m in model._initial_masks(part['kspace']))
        num, den, num_steps, den_steps, psnr = [], [], [], [], [psnr_of(model, part, masks[-1])]
        for angle in ANGLES:
            turned = ema.labelled(batches[angle], options, args.device)
            turned_thresholds = [rotate_map(t, angle, mode='nearest', padding_mode='border') for t in thresholds]
            masks_t, details_t = model.sample_trajectory(turned['kspace'], turned['labels'], turned_thresholds)
            q = densities(details_t)
            region = comparison_region(valid, centre, angle)
            n_steps, d_steps = projections(p, q, angle, region)
            n_sum, d_sum = projections(p.sum(0), q.sum(0), angle, region)
            num.append(n_sum)
            den.append(d_sum)
            num_steps.append(n_steps.T)
            den_steps.append(d_steps.T)
            psnr.append(psnr_of(model, turned, masks_t[-1]))
            if example is None and angle == ANGLES[-1]:
                example = {'p': p.sum(0)[0].cpu().numpy(), 'q': q.sum(0)[0].cpu().numpy(),
                           'p_turned': rotate_map(p.sum(0)[:1], angle)[0].cpu().numpy(),
                           'region': region[0].cpu().numpy(), 'angle': angle, 'volume': str(upright['fname'][0])}
        rows['volume'] += [str(v) for v in upright['fname']]
        rows['slice_id'] += upright['slice_id'].tolist()
        rows['num'] += torch.stack(num, 1).tolist()                 # [B, angles]
        rows['den'] += torch.stack(den, 1).tolist()
        rows['num_steps'] += torch.stack(num_steps, 1).tolist()     # [B, angles, steps]
        rows['den_steps'] += torch.stack(den_steps, 1).tolist()
        rows['psnr'] += torch.stack(psnr, 1).tolist()               # [B, 1 + angles], 0° first
    del model
    torch.cuda.empty_cache()
    return {key: np.array(value) for key, value in rows.items()}, example


def psnr_of(model, part, mask):
    maps = model.sense_maps_for(part['kspace'])[0]
    output = model.reconstruct_from_mask(part['kspace'], mask, maps, part['labels'])
    return masked_slice_metrics(output, part['target'], part['metric_mask'])['psnr'].float()


def volume_groups(volumes):
    return [np.flatnonzero(volumes == v) for v in np.unique(volumes)]


def bootstrap(statistic, volumes, rng):
    """(estimate, 2.5%, 97.5%) of statistic(rows) over resamples of whole volumes."""
    groups = volume_groups(volumes)
    draws = [statistic(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
             for _ in range(BOOTSTRAP)]
    low, high = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    return statistic(np.arange(len(volumes))), low, high


def triple(estimate, low, high):
    return [np.asarray(estimate).tolist(), np.asarray(low).tolist(), np.asarray(high).tolist()]


def w_statistics(rows):
    """Pooled w: over angles (summed steps and final step), per angle (summed and final step), per step over angles."""
    num, den, num_steps, den_steps = rows['num'], rows['den'], rows['num_steps'], rows['den_steps']
    return {
        'summed_over_angles': lambda r: num[r].sum() / den[r].sum(),
        'final_step_over_angles': lambda r: num_steps[r, :, -1].sum() / den_steps[r, :, -1].sum(),
        'summed_by_angle': lambda r: num[r].sum(0) / den[r].sum(0),
        'final_step_by_angle': lambda r: num_steps[r, :, -1].sum(0) / den_steps[r, :, -1].sum(0),
        'by_step_over_angles': lambda r: num_steps[r].sum((0, 1)) / den_steps[r].sum((0, 1)),
    }


def summarise(out):
    rng = np.random.default_rng(20261203)
    summary = {'angles_deg': list(ANGLES), 'runs': {}, 'adaptive_minus_twin': {}}
    loaded = {short: np.load(out / f'{short}.npz') for short, _, _ in RUNS if (out / f'{short}.npz').exists()}
    for short, rows in loaded.items():
        entry = {name: triple(*bootstrap(statistic, rows['volume'], rng))
                 for name, statistic in w_statistics(rows).items()}
        at_15 = [ANGLES.index(a) for a in ANGLES if abs(a) == MAX_DEG]
        entry['final_step_dd_at_15_mean'] = float(rows['den_steps'][:, at_15, -1].mean())
        entry['summed_dd_at_15_mean'] = float(rows['den'][:, at_15].mean())
        entry['psnr_by_angle'] = dict(zip(['0.0', *map(str, ANGLES)], rows['psnr'].mean(0).tolist()))
        entry['n_slices'], entry['n_volumes'] = int(len(rows['volume'])), int(len(np.unique(rows['volume'])))
        summary['runs'][short] = entry
        w, low, high = entry['final_step_over_angles']
        by_step = '  '.join(f'{v:+.3f}' for v in entry['by_step_over_angles'][0])
        print(f"{short:8s} final-step w {w:+.3f} [{low:+.3f}, {high:+.3f}]  summed "
              f"{entry['summed_over_angles'][0]:+.3f}  by step {by_step}  <d,d> final step at 15° "
              f"{entry['final_step_dd_at_15_mean']:.1f}  PSNR 0°/15° {entry['psnr_by_angle']['0.0']:.2f}/"
              f"{entry['psnr_by_angle']['15.0']:.2f}")
    for adaptive, twin in PAIRS:
        if adaptive not in loaded or twin not in loaded:
            continue
        a, b = loaded[adaptive], loaded[twin]
        if not (np.array_equal(a['volume'], b['volume']) and np.array_equal(a['slice_id'], b['slice_id'])):
            raise ValueError(f'{adaptive} and {twin} were scored on different slices')
        sa, sb = w_statistics(a), w_statistics(b)
        gaps = {name: triple(*bootstrap(lambda r, name=name: sa[name](r) - sb[name](r), a['volume'], rng))
                for name in ('final_step_over_angles', 'summed_over_angles', 'final_step_by_angle')}
        summary['adaptive_minus_twin'][f'{adaptive} - {twin}'] = gaps
        w, low, high = gaps['final_step_over_angles']
        print(f'{adaptive} - {twin}: final-step w gap {w:+.3f} [{low:+.3f}, {high:+.3f}]')
    if 'F' in summary['runs'] and 'F_lrs' in summary['runs']:
        ratio = summary['runs']['F']['final_step_dd_at_15_mean'] / summary['runs']['F_lrs']['final_step_dd_at_15_mean']
        summary['criterion_1_guard'] = {'F_dd_over_F_lrs_dd_at_15': ratio, 'w_readable': bool(ratio >= 0.25)}
        print(f"criterion 1 guard: F's final-step <d,d> at 15° is {ratio:.2f} x F_lrs's (read w if >= 0.25)")
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')


def figure(out, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary = json.loads((out / 'summary.json').read_text())
    runs = summary['runs']
    colours = {'F': '#2563c9', 'Fb': '#d4761f', 'L': '#1f9a6b'}
    family = lambda name: 'Fb' if name.startswith('Fb') else 'F' if name.startswith('F') else 'L'
    labels = {'F': 'F_4_s42_rot15_tF', 'Fb': 'Fb_4_s42_rot15_tF', 'L': 'L_1_s42_rot15_tF',
              'F_lrs': 'F_4_s42_lrs_tF (upright)', 'Fb_lrs': 'Fb_4_s42_lrs_tF (upright)',
              'L_fscr1': 'L_1_s42_fscr1_tF (upright)'}
    figure_ = plt.figure(figsize=(17, 10), dpi=110)
    grid = figure_.add_gridspec(2, 6, height_ratios=[1, 0.8], hspace=0.35, wspace=0.3)

    by_angle = figure_.add_subplot(grid[0, 0:3])
    for name, entry in runs.items():
        estimate, low, high = (np.array(v) for v in entry['final_step_by_angle'])
        style = '-' if name in ('F', 'Fb', 'L') else ':'
        by_angle.errorbar(ANGLES, estimate, yerr=[estimate - low, high - estimate], fmt='o', ls=style, capsize=2,
                          color=colours[family(name)], label=labels.get(name, name))
    by_angle.axhline(0, color='0.5', lw=0.8)
    by_angle.axhline(1, color='0.5', lw=0.8, ls='--')
    by_angle.set_xticks(ANGLES)
    by_angle.set_xlabel('angle the slice is turned by, degrees (counter-clockwise +)')
    by_angle.set_ylabel('final-step rotation index w\n(0 = mask stays put, 1 = turns with the head)')
    by_angle.set_title('Final step, per angle (95% CI, whole volumes)', fontsize=11)
    by_angle.legend(fontsize=8, frameon=False)

    by_step = figure_.add_subplot(grid[0, 3:6])
    for name, entry in runs.items():
        estimate = entry['by_step_over_angles'][0]
        style = '-' if name in ('F', 'Fb', 'L') else ':'
        by_step.plot(range(len(estimate)), estimate, marker='o', ls=style, color=colours[family(name)],
                     label=labels.get(name, name))
    by_step.axhline(0, color='0.5', lw=0.8)
    by_step.set_xticks(range(4), [f'step {i}' for i in range(4)])
    by_step.set_ylabel('w, pooled over the four angles')
    by_step.set_title('By step (L has one step)', fontsize=11)
    by_step.legend(fontsize=8, frameon=False)

    shown = ('F', 'Fb') if (out / 'F_example.npz').exists() else ('F_lrs', 'Fb_lrs')
    for c, name in enumerate(shown):
        example_path = out / f'{name}_example.npz'
        if not example_path.exists():
            continue
        example = np.load(example_path)
        region = example['region']
        panels = [('p: upright slice', example['p']), (f"q: slice turned {float(example['angle']):+.0f}°", example['q']),
                  (f"R·p: p turned {float(example['angle']):+.0f}°", example['p_turned'])]
        for k, (title, image) in enumerate(panels):
            axis = figure_.add_subplot(grid[1, 3 * c + k])
            inside = image[region > 0]
            axis.imshow(image, cmap='magma', vmin=np.percentile(inside, 1), vmax=np.percentile(inside, 99))
            axis.contour(region, levels=[0.5], colors='cyan', linewidths=0.6)
            axis.set_title(f'{labels[name]}\n{title}', fontsize=9, color=colours[family(name)])
            axis.set_xticks([])
            axis.set_yticks([])
    figure_.suptitle('Rotation probe: each dev slice turned by ±7.5° and ±15° with the training rotation; sampling '
                     'scores before budget rescaling, compared on Ω (cyan; bottom: summed over steps, first dev slice)',
                     fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure_.savefig(path, bbox_inches='tight')
    print(path)


def main():
    args = parse_args()
    if args.command == 'summarise':
        summarise(args.out)
        return
    if args.command == 'figure':
        figure(args.out, args.figure)
        return
    run_config = ema.datasets_config

    def local_config(run, namespace):
        cfg = run_config(run, namespace)
        if args.train_tier:
            cfg.datasets.train_tier = args.train_tier
        return cfg

    ema.datasets_config = local_config
    folders = {'runs': args.runs_dir, 'lr_bias': args.lr_bias_runs_dir, 'fscr1': args.fscr1_runs_dir}
    args.out.mkdir(parents=True, exist_ok=True)
    for short, name, folder in RUNS:
        if args.runs and short not in args.runs:
            continue
        rows, example = score_run(folders[folder] / name, args)
        np.savez(args.out / f'{short}.npz', **rows)
        np.savez(args.out / f'{short}_example.npz', **example)
        final = rows['num_steps'][:, :, -1].sum() / rows['den_steps'][:, :, -1].sum()
        print(f"{short}: final-step w {final:+.3f}, PSNR by angle {np.round(rows['psnr'].mean(0), 3).tolist()}",
              flush=True)
    summarise(args.out)


if __name__ == '__main__':
    main()
