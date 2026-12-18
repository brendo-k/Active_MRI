"""K-step adaptivity eval for exp/multistep_adaptivity (reports/multistep_adaptivity/proposal.md, section 5).

`score` evaluates one run's checkpoint on every val slice. Every draw comes from a map keyed by (draw seed, slice, step)
(activemri.utils.multistep.step_thresholds), so all runs scored on the same slices share their random numbers. It
writes <out>/<name>.npz (per slice) and <name>.json (summary), and logs both to a wandb eval run:
  - PSNR_Masked, SSIM_Masked and NMSE as the trainer scores them; realised fraction; new samples at every step.
  - Trajectory swap cost. Each slice gets a donor: another volume's slice with the same condition, acquired-location
    mask and coil count. The run's whole trajectory is drawn on the donor with the target's thresholds, and its final
    mask is reconstructed on the target. Own minus donor is the cost. A data-blind twin reads nothing that differs
    between the two, so its donor mask must equal its own bit for bit (the null that tests this code).
  - Per-step data-swap sensitivity (seq_adapt_2d): the share of step i's new samples that move when only the data
    channels are the donor's, M_i, header, budget and thresholds held. Exactly 0 for the twin. For seqmri_2d also the
    share that moves when its four data channels are zeros (fscr1's zero-data probe).
  - Guards: pooled SSIM_Masked, the realised fraction against 1/R, slices below 20 dB, final-mask locations outside
    the acquired region.
  - Step-grid figures, one row per step (activemri.utils.multistep.step_grid_figure), for fixed mid-volume slices
    of each condition. `--gradients` adds the training loss's gradient on each step's probabilities.
`cross` decodes runs' masks with other runs' VarNets (kscr2's leak check, reports/multistep_adaptivity/kscr2/leak/).
Each mask run draws its trajectories as `score` does, on the slice and on its donor; every decoder reconstructs both
final masks with its own sensitivity net and VarNet. It writes <mask>__via__<decoder>.{npz,json} per pair, in `score`'s
format, so `contrast` pairs them; with --reference it first checks the slices, draw seeds and donors against the runs'
own scores, and each run decoded by itself must then reproduce its own score.
`contrast` gives paired per-slice differences between scored runs, e.g. G_K = A_K - T_K, the twin floor T_K - T_K',
T_K - T_1 and U_K = A_K - T_1, or with --quantity swap_cost the difference of their swap costs. `(A-B)-(C-D)` is a
difference of two paired differences, e.g. fscr1's tier-F gap minus its tier-S gap. CIs are 95%
volume-cluster bootstraps of the slice-weighted mean, volumes resampled within each condition. It refuses runs scored
on different slices or draw seeds.

    CUDA_VISIBLE_DEVICES=0 python scripts/eval/eval_multistep_adaptivity.py score --run <run dir> --name A_4_s42 \
        --out reports/multistep_adaptivity/scores
    python scripts/eval/eval_multistep_adaptivity.py contrast --scores reports/multistep_adaptivity/scores \
        --pair G_4_s42=A_4_s42-T_4_s42 --pair F_16=T_16_s42-T_16b_s42 --out reports/multistep_adaptivity/contrasts.json
"""
import argparse
import contextlib
import hashlib
import json
import os
import subprocess
from pathlib import Path

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import _path  # noqa: F401,E402
from activemri.physics.echo_train import slice_contrast  # noqa: E402
from activemri.samplers.seqmri import DATA_CHANNELS as SEQMRI_DATA_CHANNELS  # noqa: E402
from activemri.training.builders import build_dataloaders  # noqa: E402
from activemri.training.trainer import build_model  # noqa: E402
from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402
from activemri.utils.multistep import (StepRecorder, cluster_bootstrap, cross_decode, header_signature,  # noqa: E402
                                       masked_slice_metrics, match_donors, step_grid_figure, step_panels, selection_thresholds)

DRAW_SEEDS = (1234, 4321)
DIAGONAL_TOLERANCE_DB = 0.01
METRICS = ('psnr', 'ssim', 'nmse')
FAILED_RECON_DB = 20.0
SSIM_GUARD = 0.80
REALISED_TOLERANCE = 0.002
FIGURE_VOLUME_QUANTILES = (0.25, 0.5, 0.75)
LOSS_META = {'recon_weight': 1.0, 'kspace_weight': 0.0, 'uncertainty_weight': 0.0, 'anatomy_weight': 0.0}
REPO = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    scoring = commands.add_parser('score', help="score one run's checkpoint on the val set")
    scoring.add_argument('--run', type=Path, required=True, help='run directory (checkpoint, .hydra/config.yaml)')
    scoring.add_argument('--name', required=True, help='name of this run in the scores folder, e.g. A_4_s42')
    scoring.add_argument('--out', type=Path, required=True, help='scores folder')
    scoring.add_argument('--checkpoint', default='last_model.pt')
    scoring.add_argument('--echo-world', type=Path, default=None, metavar='RUN',
                         help="score in RUN's echo-train acquisition (its echo_train settings replace the run's own), "
                              'e.g. an echo-unaware run on echo-train data')
    scoring.add_argument('--draw-seeds', type=int, nargs='+', default=list(DRAW_SEEDS),
                         help='draw seed 0 = the fixed mask of a blue_noise / capped sampler (selection_thresholds)')
    scoring.add_argument('--selection', default=None, choices=('bernoulli', 'blue_noise', 'capped', 'capped_pair'),
                         help="swap the run's selection rule at evaluation only (default: the run's own)")
    scoring.add_argument('--val-half', choices=('all', 'dev', 'holdout'), default=None,
                         help="score this half of the val volumes instead of the run's own datasets.val_half")
    scoring.add_argument('--chunk', type=int, default=8)
    scoring.add_argument('--workers', type=int, default=4)
    scoring.add_argument('--limit', type=int, default=None, help='N evenly spaced val slices only (smoke tests)')
    scoring.add_argument('--rotation-max-deg', type=float, default=None,
                         help="rotate each val slice by its fixed angle in ±this (activemri.utils.rotation), "
                              "replacing the run's own datasets.rotation_max_deg")
    scoring.add_argument('--rotation-angle', type=float, default=None,
                         help='rotate every val slice by this one angle instead (needs a rotation_max_deg, from the '
                              'run or --rotation-max-deg, which sets the fixed k-space region)')
    scoring.add_argument('--no-swap', action='store_true', help='skip the trajectory swap cost')
    scoring.add_argument('--no-sensitivity', action='store_true', help='skip the per-step data-swap sensitivity')
    scoring.add_argument('--figures', type=int, default=len(FIGURE_VOLUME_QUANTILES),
                         help='step-grid figures per condition (0 = none)')
    scoring.add_argument('--gradients', action='store_true', help="figures: add the loss gradient on each step's draw")
    scoring.add_argument('--no-wandb', action='store_true', help='write files only (smoke tests)')
    scoring.add_argument('--device', default='cuda')
    crossing = commands.add_parser('cross', help="decode runs' masks with other runs' VarNets (the leak check)")
    crossing.add_argument('--masks', action='append', required=True, metavar='NAME=RUN',
                          help="a run whose sampler draws the masks, named as in its own scores (repeatable)")
    crossing.add_argument('--decoders', action='append', required=True, metavar='NAME=RUN',
                          help='a run whose sensitivity net and VarNet reconstruct every mask (repeatable)')
    crossing.add_argument('--name', required=True, help='name of this check in its summary and on wandb')
    crossing.add_argument('--out', type=Path, required=True, help='folder for <mask>__via__<decoder>.{npz,json}')
    crossing.add_argument('--reference', type=Path, default=None,
                          help="the runs' own scores folder: slices, draw seeds and donors must match, and each run "
                               f"decoded by itself must reproduce its pooled PSNR to {DIAGONAL_TOLERANCE_DB} dB")
    crossing.add_argument('--data-root', action='append', default=[], metavar='SOURCE=DIR',
                          help="replace a manifest source's data root, e.g. to read CoreHPC runs' data elsewhere")
    crossing.add_argument('--echo-world', type=Path, default=None, metavar='RUN',
                          help="decode every run in RUN's echo-train acquisition (as score --echo-world), e.g. to cross "
                               'an echo-unaware run with an echo-aware one')
    crossing.add_argument('--checkpoint', default='last_model.pt')
    crossing.add_argument('--draw-seeds', type=int, nargs='+', default=list(DRAW_SEEDS))
    crossing.add_argument('--val-half', choices=('all', 'dev', 'holdout'), default=None,
                          help="decode this half of the val volumes instead of the runs' own datasets.val_half")
    crossing.add_argument('--chunk', type=int, default=8)
    crossing.add_argument('--workers', type=int, default=4)
    crossing.add_argument('--limit', type=int, default=None, help='N evenly spaced val slices only (smoke tests)')
    crossing.add_argument('--no-swap', action='store_true', help="skip decoding the donors' masks")
    crossing.add_argument('--no-wandb', action='store_true', help='write files only (smoke tests)')
    crossing.add_argument('--device', default='cuda')
    contrasting = commands.add_parser('contrast', help='paired differences between scored runs')
    contrasting.add_argument('--scores', type=Path, required=True, help='scores folder')
    contrasting.add_argument('--pair', action='append', required=True, metavar='LABEL=A-B',
                             help='per-slice A minus B, e.g. G_4_s42=A_4_s42-T_4_s42, or LABEL=(A-B)-(C-D) (repeatable)')
    contrasting.add_argument('--quantity', choices=('metric', 'swap_cost'), default='metric',
                             help="pair the metrics, or each run's swap cost (its own mask's metric minus its donor's)")
    contrasting.add_argument('--out', type=Path, required=True, help='contrasts .json')
    return parser.parse_args()


def git_state(path):
    def git(*args):
        return subprocess.run(['git', *args], cwd=path, capture_output=True, text=True).stdout.strip()
    return {'commit': git('rev-parse', 'HEAD'), 'branch': git('branch', '--show-current'),
            'dirty_tracked_files': git('status', '--short', '--untracked-files=no').splitlines()}


SELECTION_STATE = ('sampler.selection_temperature', 'sampler.pair_kernel')


def load_run(run, checkpoint_name, device, echo_world=None, selection=None):
    """(model in eval mode with every weight frozen, checkpoint). With `echo_world` (a run directory) the model reads
    that run's echo-train acquisition instead of its own; the simulator holds no weights, so the checkpoint still loads.
    `selection` swaps the sampler's selection rule at evaluation only (a capped or capped_pair swap starts its
    temperature and a zero kernel, as a run that never trained them)."""
    checkpoint = torch.load(run / checkpoint_name, map_location='cpu', weights_only=False)
    options = checkpoint['options']
    if echo_world is not None:
        options.echo_train = OmegaConf.to_container(OmegaConf.load(echo_world / '.hydra' / 'config.yaml').echo_train,
                                                    resolve=True)
    if getattr(options, 'pseudo_target', False) or getattr(options, 'phase_scramble_std', 0.0) > 0:
        raise ValueError(f"{run} trains on pseudo targets or scrambled phase; this eval scores the dataset's targets")
    if getattr(options, 'budget_over', 'grid') != 'acquired':
        raise ValueError(f"{run} counts R over the grid; the realised-fraction guard counts it over acquired k-space")
    if selection is not None:
        options.selection = selection
    model = build_model(options)
    missing, unexpected = model.load_state_dict(checkpoint['model'], strict=selection is None)
    if set(missing) - set(SELECTION_STATE) or unexpected:
        raise ValueError(f"{run}: the {selection} swap leaves weights unloaded: missing {missing}, unexpected {unexpected}")
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model, checkpoint


def named_runs(specs, flag):
    """{name: run directory} from NAME=RUN arguments."""
    runs = {}
    for spec in specs:
        name, _, run = spec.partition('=')
        if not (name and run):
            raise SystemExit(f'{flag} {spec!r}: expected NAME=RUN')
        runs[name] = Path(run)
    return runs


def datasets_config(run, args):
    """The run's config, its datasets set by this eval's --workers, --val-half and any --data-root."""
    cfg = OmegaConf.load(run / '.hydra' / 'config.yaml')
    cfg.datasets.num_workers = args.workers
    if args.val_half is not None:
        cfg.datasets.val_half = args.val_half
    if getattr(args, 'rotation_max_deg', None) is not None:
        cfg.datasets.rotation_max_deg = args.rotation_max_deg
    if getattr(args, 'rotation_angle', None) is not None:
        cfg.datasets.rotation_angle_deg = args.rotation_angle
    for spec in getattr(args, 'data_root', []):
        source, _, root = spec.partition('=')
        if not (source and root):
            raise SystemExit(f'--data-root {spec!r}: expected SOURCE=DIR')
        cfg.datasets.roots[source] = root
    return cfg


def val_data(run, args):
    """(val dataset, its collate function) of the run's datasets config, as `datasets_config` sets it."""
    _, val_loader = build_dataloaders(datasets_config(run, args))
    return val_loader.dataset, val_loader.collate_fn


def labelled(batch, options, device):
    kspace = batch['kspace'].to(device)
    target = batch['target'].to(device)
    classes = list(options.label_classes)
    echo = (getattr(options, 'echo_train', None) or {}).get('enabled')
    return {'kspace': kspace, 'target': target if target.dim() == 4 else target.unsqueeze(1),
            'metric_mask': metric_mask_from_real_kspace(kspace, batch['anatomy']).bool().float(),
            'labels': torch.as_tensor([classes.index(name) for name in batch[options.label_key]], device=device),
            'contrasts': [slice_contrast(c, f) for c, f in zip(batch['condition'], batch['fname'])] if echo else None,
            'slices': [(f, int(s)) for f, s in zip(batch['fname'], batch['slice_id'])] if echo else None}


def echo_acquisition(model, part, step_masks, calibration):
    """{'echo_acquisition'} for `reconstruct_from_mask` of `step_masks` read on `part`'s slices by `model`; empty
    without echo trains. The noise is the trainer's validation draw for these slices."""
    if model.echo_train is None:
        return {}
    return {'echo_acquisition': model.echo_acquisition_for(part['kspace'], step_masks, calibration, part['contrasts'],
                                                           part['slices'])}


def echo_inputs(model, part):
    """The echo-train keywords of `model`'s forward / sample_trajectory for `part`; empty without echo trains."""
    if model.echo_train is None:
        return {}
    return {'echo_contrasts': part['contrasts'], 'echo_slices': part['slices']}


def loader(dataset, indices, collate, args):
    return torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, [int(i) for i in indices]),
                                       batch_size=args.chunk, shuffle=False, num_workers=args.workers,
                                       collate_fn=collate)


def scored_indices(dataset, args):
    """Every val slice, or --limit evenly spaced ones."""
    return np.arange(len(dataset)) if args.limit is None else \
        np.unique(np.linspace(0, len(dataset) - 1, args.limit).astype(int))


def header_pass(dataset, indices, collate, args):
    """Per scored slice: condition, anatomy, volume, slice id and header signature (one pass over the data)."""
    meta = {'condition': [], 'anatomy': [], 'volume': [], 'slice_id': [], 'signature': []}
    for batch in loader(dataset, indices, collate, args):
        meta['condition'] += list(batch['condition'])
        meta['anatomy'] += list(batch['anatomy'])
        meta['volume'] += list(batch['fname'])
        meta['slice_id'] += batch['slice_id'].tolist()
        meta['signature'] += header_signature(batch['kspace'])
    return {key: np.array(value) if key != 'signature' else value for key, value in meta.items()}


def slices_hash(meta, indices):
    keys = '\n'.join(f'{i}:{v}:{s}' for i, v, s in zip(indices, meta['volume'], meta['slice_id']))
    return hashlib.sha1(keys.encode()).hexdigest()


def per_slice_mean(values):
    """Mean over draw seeds (the last axis), NaN only where every seed is NaN."""
    finite = np.isfinite(values)
    total = np.where(finite, values, 0.0).sum(axis=-1)
    count = finite.sum(axis=-1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


@contextlib.contextmanager
def zeroed_data_channels(sampler):
    """seqmri_2d's network reads zeros in place of its four data channels; the mask channel is kept."""
    real_inputs = sampler.inputs

    def inputs(old_mask, context):
        values = real_inputs(old_mask, context)
        return torch.cat([torch.zeros_like(values[:, :SEQMRI_DATA_CHANNELS]), values[:, SEQMRI_DATA_CHANNELS:]], dim=1)

    sampler.inputs = inputs
    try:
        yield
    finally:
        del sampler.inputs


def moved_fraction(own_new, other_new):
    """[B]: the share of a step's own new locations that `other_new` does not draw, NaN where the step drew none."""
    kept = (own_new & (other_new > 0)).flatten(1).sum(1).double()
    total = own_new.flatten(1).sum(1).double()
    return torch.where(total > 0, 1 - kept / total.clamp(min=1), torch.nan)


@torch.no_grad()
def score_slices(model, options, dataset, collate, indices, donors, args):
    """The per-slice arrays, [slices, draw seeds] or [slices, steps, draw seeds]."""
    count, steps, seeds = len(indices), model.num_step, len(args.draw_seeds)
    has_donor = donors >= 0
    arrays = {key: np.full((count, seeds), np.nan) for key in (*METRICS, 'realised_fraction', 'outside_acquired',
                                                              *(f'swap_{m}' for m in METRICS))}
    arrays['swap_mask_equal'] = np.zeros((count, seeds), dtype=bool)
    arrays.update({key: np.full((count, steps, seeds), np.nan)
                   for key in ('step_new', 'step_budget', 'residual_rms', 'moved', 'residual_swap_rms', 'zero_moved')})
    sensitivity = model.sampler.reads_context and not args.no_sensitivity
    if sensitivity and model.echo_train is not None:
        print('  sensitivity probes skipped: counterfactual steps do not simulate echo trains yet', flush=True)
        sensitivity = False
    zero_probe = sensitivity and model.sampler_type == 'seqmri_2d' and not model.sampler.data_blind
    self_check = None
    donor_indices = indices[np.where(has_donor, donors, np.arange(count))]
    start = 0
    for batch, donor_batch in zip(loader(dataset, indices, collate, args), loader(dataset, donor_indices, collate, args)):
        part, donor = labelled(batch, options, args.device), labelled(donor_batch, options, args.device)
        rows = np.arange(start, start + len(part['kspace']))
        start += len(rows)
        matched = has_donor[rows]
        sense_maps, _ = model.sense_maps_for(part['kspace'],
                                             model.start_echo_acquisition(part['kspace'], part['contrasts'],
                                                                          part['slices']))
        calibration, valid = model._initial_masks(part['kspace'])
        budget = (model.mask_budget(calibration, valid) / steps).float()
        for s, seed in enumerate(args.draw_seeds):
            thresholds = selection_thresholds(model.sampler, seed, indices[rows], steps, model.shape, args.device)
            masks, details = model.sample_trajectory(part['kspace'], part['labels'], thresholds,
                                                     **echo_inputs(model, part))
            previous = [calibration] + masks[:-1]
            scores = masked_slice_metrics(model.reconstruct_from_mask(part['kspace'], masks[-1], sense_maps,
                                                                      part['labels'],
                                                                      **echo_acquisition(model, part, masks, calibration)),
                                          part['target'], part['metric_mask'])
            for metric in METRICS:
                arrays[metric][rows, s] = scores[metric].cpu().numpy()
            arrays['realised_fraction'][rows, s] = (
                (masks[-1] * valid).flatten(1).sum(1) / valid.flatten(1).sum(1)).cpu().numpy()
            arrays['outside_acquired'][rows, s] = (masks[-1] * (1 - valid)).flatten(1).sum(1).cpu().numpy()
            arrays['step_new'][rows, :, s] = torch.stack(
                [(after - before).flatten(1).sum(1) for before, after in zip(previous, masks)], dim=1).cpu().numpy()
            arrays['step_budget'][rows, :, s] = budget.cpu().numpy()[:, None]
            if details[0].get('residual') is not None:
                arrays['residual_rms'][rows, :, s] = torch.stack(
                    [d['residual'].pow(2).flatten(1).mean(1).sqrt() for d in details], dim=1).cpu().numpy()
            if not args.no_swap:
                donor_masks, _ = model.sample_trajectory(donor['kspace'], donor['labels'], thresholds,
                                                         **echo_inputs(model, donor))
                donor_masks = [mask * valid for mask in donor_masks]
                donor_final = donor_masks[-1]
                swapped = masked_slice_metrics(model.reconstruct_from_mask(
                    part['kspace'], donor_final, sense_maps, part['labels'],
                    **echo_acquisition(model, part, donor_masks, calibration)),
                    part['target'], part['metric_mask'])
                for metric in METRICS:
                    arrays[f'swap_{metric}'][rows, s] = np.where(matched, swapped[metric].cpu().numpy(), np.nan)
                arrays['swap_mask_equal'][rows, s] = (donor_final == masks[-1]).flatten(1).all(1).cpu().numpy() & matched
            if sensitivity:
                def recon_mask(step):
                    latest = model.latest_recon_step(step)
                    return None if latest is None else previous[latest]

                for step in range(steps):
                    swap = model.counterfactual_step(part['kspace'], previous[step], step, donor['kspace'],
                                                     details[step].get('threshold'), part['labels'], recon_mask=recon_mask(step))
                    own_new = (masks[step] - previous[step]) > 0
                    moved = moved_fraction(own_new, swap['new'])
                    arrays['moved'][rows, step, s] = np.where(matched, moved.cpu().numpy(), np.nan)
                    if zero_probe:
                        with zeroed_data_channels(model.sampler.mask_net):
                            zeroed = model.counterfactual_step(part['kspace'], previous[step], step, part['kspace'],
                                                               details[step].get('threshold'), part['labels'],
                                                               recon_mask=recon_mask(step))
                        arrays['zero_moved'][rows, step, s] = moved_fraction(own_new, zeroed['new']).cpu().numpy()
                    if 'residual' in details[step]:
                        change = (swap['residual'] - details[step]['residual']).pow(2).flatten(1).mean(1).sqrt()
                        arrays['residual_swap_rms'][rows, step, s] = np.where(matched, change.cpu().numpy(), np.nan)
                if self_check is None:
                    self_check = all(torch.equal(
                        model.counterfactual_step(part['kspace'], previous[step], step, part['kspace'],
                                                  details[step].get('threshold'), part['labels'], recon_mask=recon_mask(step))['new'],
                        masks[step] - previous[step]) for step in range(steps))
        print(f'  scored {start}/{count} slices', flush=True)
    return arrays, self_check


def summarise(arrays, meta, options, has_donor, self_check, args):
    conditions, volumes = meta['condition'], meta['volume']
    groups = {**{c: conditions == c for c in np.unique(conditions)}, 'all': np.ones(len(conditions), dtype=bool)}
    slice_means = {key: per_slice_mean(value) for key, value in arrays.items() if key != 'swap_mask_equal'}
    target_fraction = 1.0 / options.accelerations[0]
    summary = {
        'means': {key: {g: float(np.nanmean(slice_means[key][k])) for g, k in groups.items()}
                  for key in (*METRICS, 'realised_fraction')},
        'by_step': {key: {g: np.nanmean(slice_means[key][k], axis=0).tolist() for g, k in groups.items()}
                    for key in ('step_new', 'step_budget', 'residual_rms') if np.isfinite(slice_means[key]).any()},
        'donors': {'matched': int(has_donor.sum()),
                   'unmatched': {c: int((~has_donor & (conditions == c)).sum()) for c in np.unique(conditions)}},
    }
    pooled_ssim, realised = summary['means']['ssim']['all'], summary['means']['realised_fraction']['all']
    failed = np.flatnonzero(slice_means['psnr'] < FAILED_RECON_DB)
    outside = int(np.nanmax(arrays['outside_acquired']))
    summary['guards'] = {
        'ssim_pooled': pooled_ssim, 'ssim_at_least_0.80': bool(pooled_ssim >= SSIM_GUARD),
        'realised_fraction_target': target_fraction,
        'realised_fraction_within_0.002': bool(abs(realised - target_fraction) <= REALISED_TOLERANCE),
        'most_draws_outside_the_acquired_region': outside, 'no_draws_outside_the_acquired_region': outside == 0,
        'failed_reconstructions_below_20dB': [
            {'volume': str(volumes[i]), 'slice_id': int(meta['slice_id'][i]), 'condition': str(conditions[i]),
             'psnr': float(slice_means['psnr'][i])} for i in failed],
    }
    if not args.no_swap:
        summary['swap_cost'] = {
            metric: {g: cluster_bootstrap((slice_means[metric] - slice_means[f'swap_{metric}'])[k], volumes[k],
                                          conditions[k]) for g, k in groups.items()} for metric in METRICS}
        equal = arrays['swap_mask_equal'][has_donor]
        summary['swap_null'] = {'donor_final_mask_equals_own': float(equal.mean()) if equal.size else float('nan'),
                                'must_be_1_for_a_data_blind_twin': bool(getattr(options, 'data_blind', False))}
    if self_check is not None:
        summary['counterfactual_with_own_data_reproduces_every_step'] = self_check
    if np.isfinite(slice_means['moved']).any():
        summary['data_swap'] = {
            'moved_by_step': {g: np.nanmean(slice_means['moved'][k], axis=0).tolist() for g, k in groups.items()}}
        if np.isfinite(slice_means['zero_moved']).any():
            summary['data_swap']['zero_data_moved_by_step'] = {
                g: np.nanmean(slice_means['zero_moved'][k], axis=0).tolist() for g, k in groups.items()}
        if np.isfinite(slice_means['residual_swap_rms']).any():
            summary['data_swap']['residual_change_rms_by_step'] = {
                g: np.nanmean(slice_means['residual_swap_rms'][k], axis=0).tolist() for g, k in groups.items()}
    return summary


def figure_positions(meta, per_condition):
    """Positions (in score order) of the mid-volume slice of volumes at fixed quantiles of each condition's volumes,
    the same slices for every run scored on this val set."""
    positions = {}
    quantiles = FIGURE_VOLUME_QUANTILES[:per_condition] if per_condition <= len(FIGURE_VOLUME_QUANTILES) else \
        np.linspace(0.1, 0.9, per_condition)
    for condition in np.unique(meta['condition']):
        names = sorted(set(meta['volume'][meta['condition'] == condition]))
        for quantile in quantiles:
            volume = names[min(int(quantile * len(names)), len(names) - 1)]
            slices = np.flatnonzero(meta['volume'] == volume)
            slices = slices[np.argsort(meta['slice_id'][slices])]
            positions[f'{condition}_q{int(round(100 * quantile)):02d}'] = int(slices[len(slices) // 2])
    return positions


def render_figures(model, options, dataset, collate, indices, meta, args, out_dir):
    """Step-grid figures, {label: (path, figure)}, for `figure_positions`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {}
    blind = getattr(options, 'data_blind', False)
    for label, position in figure_positions(meta, args.figures).items():
        part = labelled(collate([dataset[int(indices[position])]]), options, args.device)
        thresholds = selection_thresholds(model.sampler, args.draw_seeds[0], [indices[position]], model.num_step, model.shape,
                                          args.device)
        recorder = StepRecorder(slices=[0])
        with torch.set_grad_enabled(args.gradients):
            model.sampler.requires_grad_(args.gradients)
            model.step_recorder = recorder
            pred = model(part['target'], part['kspace'], anatomy_labels=part['labels'], thresholds=thresholds,
                         **echo_inputs(model, part))
            model.step_recorder = None
            if args.gradients:
                loss, _ = model.loss(pred, {'target': part['target'], 'kspace': part['kspace']}, LOSS_META,
                                     options.loss_type)
                loss.backward()
            model.sampler.requires_grad_(False)
            model.zero_grad(set_to_none=True)
        panels = step_panels(model, part['kspace'], part['target'], pred['sense_maps'].detach(), pred['masks'], 0,
                             part['labels'], part['metric_mask'], recorder,
                             echo_acquisition=pred.get('echo_acquisition'))
        title = (f"{args.name} ({'data-blind twin' if blind else options.sampler_type}, K={model.num_step}), "
                 f"{meta['condition'][position]} {meta['volume'][position]} slice {meta['slice_id'][position]}, "
                 f"draw seed {args.draw_seeds[0]}. Rows before the last reconstruct masks the reconstructor never "
                 "trained on")
        figure = step_grid_figure(panels, title)
        path = out_dir / f'{label}.png'
        figure.savefig(path)
        figures[label] = (path, figure)
    return figures


def flat_scalars(tree, prefix):
    """{'prefix/a/b': number} for every number in a nested dict, lists by index, a CI as _lo/_hi."""
    flat = {}
    for key, value in tree.items():
        name = f'{prefix}/{key}'
        if isinstance(value, dict):
            flat.update(flat_scalars(value, name))
        elif isinstance(value, (bool, int, float)) and not isinstance(value, str):
            flat[name] = float(value)
        elif isinstance(value, list) and value and all(isinstance(v, (int, float)) for v in value):
            if key == 'ci95':
                flat[f'{prefix}/ci95_lo'], flat[f'{prefix}/ci95_hi'] = value
            else:
                flat.update({f'{name}/{i}': float(v) for i, v in enumerate(value)})
    return flat


def score(args):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, checkpoint = load_run(args.run, args.checkpoint, args.device, args.echo_world, args.selection)
    options = checkpoint['options']
    dataset, collate = val_data(args.echo_world or args.run, args)
    indices = scored_indices(dataset, args)
    print(f"{args.name}: {args.run / args.checkpoint} epoch {checkpoint['epoch']}, {options.sampler_type}, "
          f"K={model.num_step}, data_blind={getattr(options, 'data_blind', False)}, {len(indices)} slices", flush=True)
    meta = header_pass(dataset, indices, collate, args)
    donors = match_donors(meta['condition'], meta['volume'], meta['signature'])
    arrays, self_check = score_slices(model, options, dataset, collate, indices, donors, args)
    summary = summarise(arrays, meta, options, donors >= 0, self_check, args)
    run_info_path = args.run / 'run_info.json'
    summary = {
        'name': args.name, 'run': str(args.run), 'checkpoint': args.checkpoint, 'selection': model.sampler.selection, 'epoch': int(checkpoint['epoch']),
        'training_code': json.loads(run_info_path.read_text()) if run_info_path.exists() else None,
        'eval_code': git_state(REPO),
        'echo_world': str(args.echo_world) if args.echo_world else None,
        'echo_train': getattr(options, 'echo_train', None),
        'options': {key: getattr(options, key, None) for key in (
            'sampler_type', 'num_step', 'data_blind', 'accelerations', 'budget_over', 'seed', 'residual_chans',
            'residual_depth', 'residual_limit', 'residual_lr', 'anatomy_conditioning', 'loss_type')},
        'draw_seeds': list(args.draw_seeds), 'slices': {'count': len(indices), 'hash': slices_hash(meta, indices)},
        'rotation': {key: datasets_config(args.run, args).datasets.get(key, None)
                     for key in ('rotation_max_deg', 'rotation_angle_deg')},
        **summary,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f'{args.name}.json').write_text(json.dumps(summary, indent=2) + '\n')
    np.savez_compressed(args.out / f'{args.name}.npz', dataset_index=indices, donor=donors,
                        draw_seeds=np.array(args.draw_seeds), **{k: v for k, v in meta.items() if k != 'signature'},
                        **arrays)
    psnr = summary['means']['psnr']
    print('  PSNR_Masked ' + '  '.join(f'{g} {v:.3f}' for g, v in psnr.items()), flush=True)
    for key in ('donors', 'swap_null', 'counterfactual_with_own_data_reproduces_every_step', 'guards'):
        if key in summary:
            value = summary[key]
            print(f'  {key}: ' + json.dumps({k: v for k, v in value.items() if k != 'failed_reconstructions_below_20dB'}
                                            if isinstance(value, dict) else value), flush=True)
    if 'data_swap' in summary:
        print('  data-swap moved by step (all): ' + ' '.join(
            f'{v:.3f}' for v in summary['data_swap']['moved_by_step']['all']), flush=True)
    figures = render_figures(model, options, dataset, collate, indices, meta, args, args.out / 'figures' / args.name) \
        if args.figures > 0 else {}
    if not args.no_wandb:
        import wandb
        wandb.init(project='SeqMRI', name=f'eval_{args.name}', job_type='eval', group='multistep_adaptivity',
                   config={'run': str(args.run), 'checkpoint': args.checkpoint, **summary['options']},
                   dir=str(args.out))
        wandb.log({**flat_scalars({key: summary[key] for key in ('means', 'guards', 'swap_cost', 'swap_null',
                                                                   'data_swap', 'by_step', 'donors') if key in summary},
                                  'eval'),
                   **{f'eval/figures/{label}': wandb.Image(str(path)) for label, (path, _) in figures.items()}})
        wandb.finish()
    for _, figure in figures.values():
        plt.close(figure)


def pair_name(mask_name, decoder_name):
    return f'{mask_name}__via__{decoder_name}'


@torch.no_grad()
def cross_slices(mask_runs, decoders, options, dataset, collate, indices, donors, args):
    """Per (mask run, decoder): the metric arrays [slices, draw seeds] of the mask run's final masks, and of the masks it
    draws on each slice's donor with the slice's thresholds (the swap), each decoded by the decoder; and the mask run's
    realised fraction. The draws are `score_slices`' own."""
    count, seeds = len(indices), len(args.draw_seeds)
    has_donor = donors >= 0
    keys = (*METRICS, 'realised_fraction', *(f'swap_{m}' for m in METRICS))
    arrays = {(m, d): {key: np.full((count, seeds), np.nan) for key in keys} for m in mask_runs for d in decoders}
    donor_indices = indices[np.where(has_donor, donors, np.arange(count))]
    start = 0
    for batch, donor_batch in zip(loader(dataset, indices, collate, args), loader(dataset, donor_indices, collate, args)):
        part, donor = labelled(batch, options, args.device), labelled(donor_batch, options, args.device)
        rows = np.arange(start, start + len(part['kspace']))
        start += len(rows)
        matched = has_donor[rows]
        calibration, valid = next(iter(mask_runs.values()))._initial_masks(part['kspace'])
        echo_runs = [run for run in (*mask_runs.values(), *decoders.values()) if run.echo_train is not None]
        if echo_runs and len(echo_runs) != len(mask_runs) + len(decoders):
            raise ValueError("cross-decoding mixes runs with and without echo trains; their acquisitions differ")
        if len({(run.echo_train.ordering, run.echo_train.dc, run.echo_train.noise_scale,
                 run.echo_train.tissue_signals is None) for run in echo_runs}) > 1:
            raise ValueError("cross-decoding runs whose echo trains are simulated differently")
        # With noise each mask gets maps from its own noisy calibration (cross_decode); without, the shared maps.
        noisy = any(run.echo_train.noise_scale is not None for run in echo_runs)
        maps = None if noisy else {name: decoder.sense_maps_for(part['kspace'])[0] for name, decoder in decoders.items()}
        for s, seed in enumerate(args.draw_seeds):
            own, swapped, echo = {}, {}, {'': {}, 'swap_': {}}
            for name, run in mask_runs.items():
                thresholds = selection_thresholds(run.sampler, seed, indices[rows], run.num_step, run.shape, args.device)
                own_steps = run.sample_trajectory(part['kspace'], part['labels'], thresholds,
                                                  **echo_inputs(run, part))[0]
                own[name] = own_steps[-1]
                echo[''][name] = echo_acquisition(run, part, own_steps, calibration)
                fraction = ((own[name] * valid).flatten(1).sum(1) / valid.flatten(1).sum(1)).cpu().numpy()
                for decoder_name in decoders:
                    arrays[name, decoder_name]['realised_fraction'][rows, s] = fraction
                if not args.no_swap:
                    donor_steps = [mask * valid for mask in run.sample_trajectory(
                        donor['kspace'], donor['labels'], thresholds, **echo_inputs(run, donor))[0]]
                    swapped[name] = donor_steps[-1]
                    echo['swap_'][name] = echo_acquisition(run, part, donor_steps, calibration)
            for prefix, masks in (('', own), ('swap_', swapped)):
                acquisitions = echo[prefix]
                echo_kwargs = {} if not echo_runs else {
                    'echo_acquisitions': {name: acquisitions[name]['echo_acquisition'] for name in masks}}
                for pair, image in cross_decode(decoders, part['kspace'], masks, part['labels'], maps,
                                                **echo_kwargs).items():
                    scores = masked_slice_metrics(image, part['target'], part['metric_mask'])
                    for metric in METRICS:
                        values = scores[metric].cpu().numpy()
                        arrays[pair][prefix + metric][rows, s] = np.where(matched, values, np.nan) if prefix else values
        print(f'  decoded {start}/{count} slices', flush=True)
    return arrays


def pair_summary(arrays, meta, args):
    conditions, volumes = meta['condition'], meta['volume']
    groups = {**{c: conditions == c for c in np.unique(conditions)}, 'all': np.ones(len(conditions), dtype=bool)}
    slice_means = {key: per_slice_mean(value) for key, value in arrays.items()}
    summary = {'means': {key: {g: float(np.nanmean(slice_means[key][k])) for g, k in groups.items()}
                         for key in (*METRICS, 'realised_fraction')}}
    if not args.no_swap:
        summary['swap_cost'] = {
            metric: {g: cluster_bootstrap((slice_means[metric] - slice_means[f'swap_{metric}'])[k], volumes[k],
                                          conditions[k]) for g, k in groups.items()} for metric in METRICS}
    return summary


def check_reference(reference, names, slices, donors, args):
    """Stop unless every mask run's own score was made on these slices, draw seeds and donors."""
    for name in names:
        summary = json.loads((reference / f'{name}.json').read_text())
        if summary['slices'] != slices or summary['draw_seeds'] != list(args.draw_seeds):
            raise SystemExit(f"{name}'s own score used slices {summary['slices']} and draw seeds {summary['draw_seeds']}, "
                             f"this check {slices} and {list(args.draw_seeds)}: the draws would not be the same")
        if not np.array_equal(np.load(reference / f'{name}.npz')['donor'], donors):
            raise SystemExit(f"{name}'s own score matched other donors than this check")


def diagonal_check(arrays, reference, names, args):
    """Each run decoded by itself against its own score: the pooled PSNR (and swap cost) difference and the largest
    per-slice PSNR difference. Within DIAGONAL_TOLERANCE_DB pooled, the cross scores reproduce the platform's."""
    checks = {}
    for name in names:
        stored, mine = np.load(reference / f'{name}.npz'), arrays[name, name]
        own, theirs = per_slice_mean(mine['psnr']), per_slice_mean(stored['psnr'])
        check = {'pooled_psnr_difference': float(np.nanmean(own) - np.nanmean(theirs)),
                 'largest_slice_psnr_difference': float(np.nanmax(np.abs(own - theirs)))}
        if not args.no_swap and 'swap_psnr' in stored.files:
            check['pooled_swap_cost_difference'] = float(np.nanmean(own - per_slice_mean(mine['swap_psnr']))
                                                         - np.nanmean(theirs - per_slice_mean(stored['swap_psnr'])))
        check['within_tolerance'] = abs(check['pooled_psnr_difference']) <= DIAGONAL_TOLERANCE_DB
        checks[name] = check
    return checks


def cross(args):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    mask_paths, decoder_paths = named_runs(args.masks, '--masks'), named_runs(args.decoders, '--decoders')
    for name in mask_paths.keys() & decoder_paths.keys():
        if mask_paths[name] != decoder_paths[name]:
            raise SystemExit(f'{name} names two runs: {mask_paths[name]} and {decoder_paths[name]}')
    paths = {**mask_paths, **decoder_paths}
    loaded = {name: load_run(path, args.checkpoint, args.device, args.echo_world) for name, path in paths.items()}
    first = next(iter(mask_paths))
    datasets = {name: OmegaConf.to_container(datasets_config(path, args).datasets) for name, path in paths.items()}
    for name, config in datasets.items():
        if {k: v for k, v in config.items() if k != 'roots'} != {k: v for k, v in datasets[first].items() if k != 'roots'}:
            raise SystemExit(f'{name} was trained on another dataset config than {first}; their val slices may differ')
    options = {name: checkpoint['options'] for name, (_, checkpoint) in loaded.items()}
    if len({(tuple(o.label_classes), o.label_key) for o in options.values()}) != 1:
        raise SystemExit('the runs label their slices differently')
    mask_runs = {name: loaded[name][0] for name in mask_paths}
    decoders = {name: loaded[name][0] for name in decoder_paths}
    dataset, collate = val_data(mask_paths[first], args)
    indices = scored_indices(dataset, args)
    print(f"{args.name}: masks of {', '.join(mask_runs)} decoded by {', '.join(decoders)}, {len(indices)} slices, "
          f"{torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'}", flush=True)
    meta = header_pass(dataset, indices, collate, args)
    donors = match_donors(meta['condition'], meta['volume'], meta['signature'])
    slices = {'count': len(indices), 'hash': slices_hash(meta, indices)}
    checked = args.reference is not None and args.limit is None
    if checked:
        check_reference(args.reference, mask_runs, slices, donors, args)
    elif args.reference is not None:
        print('  --limit: the reference gate and the diagonal check are skipped', flush=True)
    arrays = cross_slices(mask_runs, decoders, options[first], dataset, collate, indices, donors, args)
    args.out.mkdir(parents=True, exist_ok=True)
    platform = {'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
                'torch': torch.__version__}
    pairs = {}
    for (mask_name, decoder_name), pair_arrays in arrays.items():
        name = pair_name(mask_name, decoder_name)
        mask_options = options[mask_name]
        summary = {
            'name': name, 'check': args.name, 'checkpoint': args.checkpoint, 'platform': platform,
            'masks': {'name': mask_name, 'run': str(paths[mask_name]), 'epoch': int(loaded[mask_name][1]['epoch'])},
            'decoder': {'name': decoder_name, 'run': str(paths[decoder_name]),
                        'epoch': int(loaded[decoder_name][1]['epoch'])},
            'eval_code': git_state(REPO),
            'options': {key: getattr(mask_options, key, None) for key in (
                'sampler_type', 'num_step', 'data_blind', 'accelerations', 'budget_over', 'seed', 'sampler_input')},
            'draw_seeds': list(args.draw_seeds), 'slices': slices,
            **pair_summary(pair_arrays, meta, args),
        }
        (args.out / f'{name}.json').write_text(json.dumps(summary, indent=2) + '\n')
        np.savez_compressed(args.out / f'{name}.npz', dataset_index=indices, donor=donors,
                            draw_seeds=np.array(args.draw_seeds),
                            **{k: v for k, v in meta.items() if k != 'signature'}, **pair_arrays)
        pairs[name] = {key: summary[key] for key in ('means', 'swap_cost') if key in summary}
        swap = summary.get('swap_cost', {}).get('psnr', {}).get('all', {}).get('mean', float('nan'))
        print(f"  {name}: PSNR {summary['means']['psnr']['all']:.3f}, swap cost {swap:+.3f}", flush=True)
    diagonal = diagonal_check(arrays, args.reference, [n for n in mask_runs if n in decoders], args) if checked else {}
    for name, check in diagonal.items():
        print(f'  diagonal {name}: ' + json.dumps(check), flush=True)
    (args.out / f'{args.name}_summary.json').write_text(json.dumps({
        'name': args.name, 'platform': platform, 'eval_code': git_state(REPO), 'slices': slices,
        'draw_seeds': list(args.draw_seeds), 'echo_world': None if args.echo_world is None else str(args.echo_world),
        'masks': {n: str(p) for n, p in mask_paths.items()},
        'decoders': {n: str(p) for n, p in decoder_paths.items()}, 'reference': str(args.reference),
        'diagonal_tolerance_db': DIAGONAL_TOLERANCE_DB, 'diagonal': diagonal, 'pairs': pairs}, indent=2) + '\n')
    if not args.no_wandb:
        import wandb
        wandb.init(project='SeqMRI', name=f'eval_{args.name}', job_type='eval', group='multistep_adaptivity',
                   config={'masks': {n: str(p) for n, p in mask_paths.items()},
                           'decoders': {n: str(p) for n, p in decoder_paths.items()}, **platform},
                   dir=str(args.out))
        wandb.log({**flat_scalars(pairs, 'cross'), **flat_scalars(diagonal, 'cross/diagonal')})
        wandb.finish()


def per_slice_quantity(scores, name, metric, quantity):
    """[slices]: the metric, or with quantity 'swap_cost' the metric minus its donor-mask counterpart."""
    value = per_slice_mean(scores[name][metric])
    if quantity == 'metric':
        return value
    if f'swap_{metric}' not in scores[name].files:
        raise SystemExit(f'{name} was scored without the swap, so it has no swap cost')
    return value - per_slice_mean(scores[name][f'swap_{metric}'])


def contrast_terms(spec):
    """(label, [(sign, run), ...]) of `--pair LABEL=A-B`, or of a difference of two paired differences
    `LABEL=(A-B)-(C-D)`, which is A - B - C + D per slice."""
    label, _, difference = spec.partition('=')
    if difference.startswith('('):
        first, _, second = difference.partition(')-(')
        halves = [half.strip('()').partition('-') for half in (first, second)]
        if label and second and all(a and b and '-' not in b for a, _, b in halves):
            (a, _, b), (c, _, d) = halves
            return label, [(1, a), (-1, b), (-1, c), (1, d)]
        raise SystemExit(f'--pair {spec!r}: expected LABEL=(A-B)-(C-D)')
    minuend, _, subtrahend = difference.partition('-')
    if not (label and minuend and subtrahend) or '-' in subtrahend:
        raise SystemExit(f'--pair {spec!r}: expected LABEL=A-B or LABEL=(A-B)-(C-D)')
    return label, [(1, minuend), (-1, subtrahend)]


def contrast(args):
    pairs = [contrast_terms(spec) for spec in args.pair]
    names = sorted({name for _, terms in pairs for _, name in terms})
    scores = {name: np.load(args.scores / f'{name}.npz', allow_pickle=False) for name in names}
    summaries = {name: json.loads((args.scores / f'{name}.json').read_text()) for name in names}
    reference = summaries[names[0]]
    for name in names[1:]:
        if summaries[name]['slices'] != reference['slices'] or summaries[name]['draw_seeds'] != reference['draw_seeds']:
            raise SystemExit(f'{name} was scored on other slices or draw seeds than {names[0]}; they cannot be paired')
    conditions, volumes = scores[names[0]]['condition'], scores[names[0]]['volume']
    groups = {**{c: conditions == c for c in np.unique(conditions)}, 'all': np.ones(len(conditions), dtype=bool)}
    results = {}
    for label, terms in pairs:
        result = {'difference': ' '.join(f"{'+' if sign > 0 else '-'} {name}" for sign, name in terms).lstrip('+ '),
                  'quantity': args.quantity,
                  'num_step': [summaries[name]['options']['num_step'] for _, name in terms],
                  'data_blind': [summaries[name]['options']['data_blind'] for _, name in terms]}
        for metric in METRICS:
            delta = sum(sign * per_slice_quantity(scores, name, metric, args.quantity) for sign, name in terms)
            result[metric] = {g: cluster_bootstrap(delta[k], volumes[k], conditions[k]) for g, k in groups.items()}
        results[label] = result
        print(f'{label:16s} PSNR ' + '  '.join(
            f"{g} {r['mean']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]" for g, r in result['psnr'].items()),
            flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'scores': str(args.scores), 'slices': reference['slices'],
                                    'draw_seeds': reference['draw_seeds'], 'eval_code': git_state(REPO),
                                    'contrasts': results}, indent=2) + '\n')


if __name__ == '__main__':
    parsed = parse_args()
    {'score': score, 'cross': cross, 'contrast': contrast}[parsed.command](parsed)
