"""Score one LOUPE + VarNet run along a ladder of nested k-space budgets, with the reference-free hold-out readouts a
stopping rule could use (reports/adaptivity_levers__variable_budget_stopping/proposal.md, "Stopping test").

The ladder is 16 masks of one slice, 6.25% to 25% of its acquired k-space in 1.25-point steps. All are cut from the run's
learned map with the same blue-noise thresholds (draw seed 0, the sampler's fixed mask), and each keeps every sample of
the one before it: moving up the ladder is acquiring more k-space. Step 6 is R=8, step 16 is R=4. Below the learned map's
own mean the sampler's masks already nest; above it the rescale 1 - (1 - p) r can swap a few samples, and keeping them adds
at most MAX_CARRIED of a mask (asserted).

Per slice and step, <out>/<name>__<split>.npz holds
  psnr, ssim, nmse        against the fully sampled reference, as the trainer scores them (dB, 0-1, fraction)
  sampled_fraction        share of the slice's acquired k-space the mask holds, 10x10 centre included
  image_snr_db            median output magnitude inside the metric mask over the RSS noise floor (dB)
  outer_{error,energy,count}   [slices, steps, splits]: the acquired samples outside the 10x10 centre are cut into 4
                          folds, each predicted from the other samples; summed squared error, measured energy and number
                          of the held-out samples. error / energy = the hold-out energy missed.
  centre_fit_error        summed squared error of the reconstruction on the centre samples it was given
and per slice
  centre_{error,energy,count}  [slices, splits]: the same for the fully sampled centre's own samples, held out a fold at a
                          time from the first step's mask. The sensitivity maps still read the whole centre.
                          Two floors for the outer readout follow: centre_error / centre_energy (the energy missed when
                          neighbours are all sampled, but the VarNet never trained with a hole in its centre), and
                          centre_fit_error / centre_energy (what it misses of samples it holds).
  noise_per_sample        expected noise energy of one k-space sample summed over coils, from image rows with no head
A split gives every k-space location a fold label once per slice, so a sample keeps its fold at every step.
<name>__<split>.json records the run, code and settings. `--no-holdout` scores quality only.

    CUDA_VISIBLE_DEVICES=0 python scripts/eval/score_budget_ladder.py --run <run dir> --name L_range_s42 --split val \
        --out <scores folder>
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import _path  # noqa: F401
from eval_multistep_adaptivity import REPO, datasets_config, git_state, labelled, load_run, loader, scored_indices
from activemri.training.builders import build_dataloaders
from activemri.utils.image_processing import fft_2d_img, ifft_2d_img
from activemri.utils.multistep import masked_slice_metrics, selection_thresholds

BUDGETS = tuple(round(0.0625 + 0.0125 * step, 4) for step in range(16))
FOLDS, SPLITS = 4, 4
FIXED_DRAW_SEED = 0
AIR_MARGIN_PX = 20
MIN_HEAD_FREE_PX = 2000
MAX_CARRIED = 0.001
METRICS = ('psnr', 'ssim', 'nmse')
HELD_OUT = ('error', 'energy', 'count')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True, help='run directory (checkpoint, .hydra/config.yaml)')
    parser.add_argument('--name', required=True, help='arm name, e.g. L_range_s42')
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoint', default='last_model.pt')
    parser.add_argument('--data-root', action='append', default=[], metavar='SOURCE=DIR',
                        help="replace a manifest source's data root, e.g. to read a CoreHPC run's data elsewhere")
    parser.add_argument('--no-holdout', action='store_true', help='quality only: skip the hold-out reconstructions')
    parser.add_argument('--keep-images', nargs='*', default=[], metavar='VOLUME:SLICE',
                        help='store these slices\' outputs at every step in <name>__<split>__images.npz')
    parser.add_argument('--chunk', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, default=None, help='N evenly spaced slices only (smoke tests)')
    parser.add_argument('--no-wandb', action='store_true', help='write files only (smoke tests)')
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def split_dataset(args):
    """(dataset, collate function) of every `args.split` slice of the run's classes. The training rows are never read, so
    the smallest tier stands in for the run's own, which may not be on this machine."""
    cfg = datasets_config(args.run, argparse.Namespace(workers=args.workers, val_half='all', data_root=args.data_root))
    cfg.datasets.val_split = args.split
    cfg.datasets.train_tier = 'S'
    _, split_loader = build_dataloaders(cfg)
    return split_loader.dataset, split_loader.collate_fn


def fold_labels(dataset_indices, shape, device):
    """[SPLITS, B, 1, H, W] integers in [0, FOLDS): each location's fold, fixed by (split, dataset index)."""
    return torch.stack([torch.stack([
        torch.randint(FOLDS, shape, generator=torch.Generator().manual_seed(int(index) * SPLITS + split))
        for index in dataset_indices]) for split in range(SPLITS)]).unsqueeze(2).to(device)


def noise_per_sample(coil_images, metric_mask, valid):
    """[B]: expected noise energy of one acquired k-space sample, summed over coils, from the image rows that hold no head
    (motion ghosts spread along the columns, so those rows hold thermal noise only), or from all air if they are few."""
    head = F.max_pool2d(metric_mask, 2 * AIR_MARGIN_PX + 1, stride=1, padding=AIR_MARGIN_PX)[:, 0] > 0
    head_free = ~head & ~head.any(dim=2, keepdim=True)
    power = coil_images.abs().pow(2).sum(1)
    per_pixel = torch.stack([p[free].mean() if int(free.sum()) >= MIN_HEAD_FREE_PX else p[~h].mean()
                             for p, free, h in zip(power, head_free, head)])
    return per_pixel * valid[0].numel() / valid.flatten(1).sum(1)


class SliceBatch:
    """One batch's fixed quantities and its two kinds of reconstruction: the output image, and predicted coil k-space."""

    def __init__(self, model, part):
        self.model, self.kspace, self.labels = model, part['kspace'], part['labels']
        self.measured = torch.view_as_complex(part['kspace'].contiguous())
        self.sense_maps, _ = model.sense_maps_for(part['kspace'])
        self.calibration, self.valid = model._initial_masks(part['kspace'])
        self.extent = model._kspace_extent(part['kspace'])

    def reconstruct(self, mask):
        image, _, _ = self.model._run_reconstructor(self.kspace.contiguous(), mask * self.valid, self.sense_maps,
                                                    self.labels, self.model._recon_support(None, self.extent))
        return image

    def output(self, image):
        return self.model._output_image(image, self.sense_maps, self.extent, self.valid)

    def squared_error(self, image, region):
        """[B]: squared error of the coil k-space `image` predicts, summed over coils and the samples of `region`."""
        return ((fft_2d_img(image * self.sense_maps) - self.measured).abs().pow(2) * region).flatten(1).sum(1)

    def held_out(self, mask, region, labels):
        """{error, energy, count}: [B, SPLITS] sums over the samples of `mask` inside `region`, each held out once per
        split and predicted from the rest of `mask`."""
        candidates = mask * self.valid * region
        sums = {key: [] for key in HELD_OUT}
        for split_labels in labels:
            totals = {key: 0 for key in HELD_OUT}
            for fold in range(FOLDS):
                held = candidates * (split_labels == fold)
                totals['error'] = totals['error'] + self.squared_error(self.reconstruct(mask - held), held)
                totals['energy'] = totals['energy'] + (self.measured.abs().pow(2) * held).flatten(1).sum(1)
                totals['count'] = totals['count'] + held.flatten(1).sum(1)
            for key in HELD_OUT:
                sums[key].append(totals[key])
        return {key: torch.stack(values, dim=1) for key, values in sums.items()}


def carried_forward(masks):
    """`masks` with every step also holding all samples of the steps before it."""
    nested = [masks[0]]
    for mask in masks[1:]:
        nested.append(torch.maximum(nested[-1], mask))
        carried = ((nested[-1] - mask).flatten(1).sum(1) / mask.flatten(1).sum(1)).max()
        if carried > MAX_CARRIED:
            raise AssertionError(f'step {len(nested)} carries {100 * carried:.2f}% of its samples from earlier steps')
    return nested


@torch.no_grad()
def nested_masks(model, part, dataset_indices):
    """The ladder's masks [B, 1, H, W], one per budget; the model's own budget is restored afterwards."""
    thresholds = selection_thresholds(model.sampler, FIXED_DRAW_SEED, dataset_indices, model.num_step, model.shape,
                                      part['kspace'].device)
    trained_sparsity, masks = model.sparsity, []
    try:
        for budget in BUDGETS:
            model.sparsity = budget
            masks.append(model.sample_trajectory(part['kspace'], part['labels'], thresholds)[0][-1])
    finally:
        model.sparsity = trained_sparsity
    return carried_forward(masks)


@torch.no_grad()
def score_batch(model, part, dataset_indices, holdout=True):
    """({name: array over the batch}, outputs [B, steps, H, W])."""
    batch = SliceBatch(model, part)
    noise = noise_per_sample(ifft_2d_img(batch.measured), part['metric_mask'], batch.valid)
    noise_floor = (noise * batch.valid.flatten(1).sum(1) / batch.valid[0].numel()).sqrt()
    masks = nested_masks(model, part, dataset_indices)
    labels = fold_labels(dataset_indices, model.shape, part['kspace'].device)
    steps, outputs = [], []
    for mask in masks:
        image = batch.reconstruct(mask)
        output = batch.output(image)
        scores = masked_slice_metrics(output, part['target'], part['metric_mask'])
        row = {metric: scores[metric] for metric in METRICS}
        row['sampled_fraction'] = (mask * batch.valid).flatten(1).sum(1) / batch.valid.flatten(1).sum(1)
        signal = torch.stack([o[m > 0].median() for o, m in zip(output, part['metric_mask'])])
        row['image_snr_db'] = 20 * torch.log10(signal / noise_floor)
        if holdout:
            row['centre_fit_error'] = batch.squared_error(image, batch.calibration * batch.valid)
            row |= {f'outer_{k}': v for k, v in batch.held_out(mask, 1 - batch.calibration, labels).items()}
        steps.append(row)
        outputs.append(output[:, 0])
    values = {key: torch.stack([row[key] for row in steps], dim=1) for key in steps[0]}
    values['noise_per_sample'] = noise
    if holdout:
        values |= {f'centre_{k}': v for k, v in batch.held_out(masks[0], batch.calibration, labels).items()}
    return {k: v.double().cpu().numpy() for k, v in values.items()}, torch.stack(outputs, dim=1)


def log_to_wandb(args, arrays):
    """One wandb eval run whose x axis is the k-space budget (%)."""
    import wandb
    curves = {'psnr_db': arrays['psnr'].mean(0), 'ssim': arrays['ssim'].mean(0)}
    if not args.no_holdout:
        curves['holdout_energy_missed'] = np.median(arrays['outer_error'].mean(2) / arrays['outer_energy'].mean(2), axis=0)
    wandb.init(project='SeqMRI', name=f'ladder_{args.name}_{args.split}', job_type='eval',
               group='adaptivity_levers__variable_budget_stopping', dir=str(args.out),
               config={'run': str(args.run), 'checkpoint': args.checkpoint, 'split': args.split})
    wandb.define_metric('ladder/*', step_metric='budget_pct')
    for step, budget in enumerate(BUDGETS):
        wandb.log({'budget_pct': 100 * budget, **{f'ladder/{key}': float(curve[step]) for key, curve in curves.items()}})
    wandb.finish()


def main():
    args = parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, checkpoint = load_run(args.run, args.checkpoint, args.device)
    options = checkpoint['options']
    dataset, collate = split_dataset(args)
    indices = scored_indices(dataset, args)
    print(f"{args.name}: {args.run / args.checkpoint} epoch {checkpoint['epoch']}, {len(indices)} {args.split} slices, "
          f"{len(BUDGETS)} budgets, hold-out {'off' if args.no_holdout else f'{SPLITS} splits x {FOLDS} folds'}", flush=True)
    parts, meta, images, started = [], {'volume': [], 'slice_id': []}, {}, time.time()
    done = 0
    for batch in loader(dataset, indices, collate, args):
        part = labelled(batch, options, args.device)
        rows = indices[done:done + len(part['kspace'])]
        values, outputs = score_batch(model, part, rows, holdout=not args.no_holdout)
        parts.append(values)
        meta['volume'] += list(batch['fname'])
        meta['slice_id'] += batch['slice_id'].tolist()
        for b in range(len(rows)):
            key = f"{batch['fname'][b]}:{int(batch['slice_id'][b])}"
            if key in args.keep_images:
                images[f'{key}|output'] = outputs[b].half().cpu().numpy()
                images[f'{key}|target'] = part['target'][b, 0].half().cpu().numpy()
        done += len(rows)
        print(f'  {done}/{len(indices)} slices, {time.time() - started:.0f} s', flush=True)
    arrays = {key: np.concatenate([values[key] for values in parts]) for key in parts[0]}
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f'{args.name}__{args.split}'
    np.savez_compressed(f'{stem}.npz', dataset_index=indices, budgets=np.array(BUDGETS),
                        **{key: np.array(value) for key, value in meta.items()}, **arrays)
    if images:
        np.savez_compressed(f'{stem}__images.npz', **images)
    run_info = args.run / 'run_info.json'
    Path(f'{stem}.json').write_text(json.dumps({
        'name': args.name, 'split': args.split, 'run': str(args.run), 'checkpoint': args.checkpoint,
        'epoch': int(checkpoint['epoch']), 'training_code': json.loads(run_info.read_text()) if run_info.exists() else None,
        'eval_code': git_state(REPO), 'budgets': BUDGETS, 'draw_seed': FIXED_DRAW_SEED, 'folds': FOLDS, 'splits': SPLITS,
        'holdout': not args.no_holdout, 'slices': len(indices), 'seconds': round(time.time() - started),
        'mean_psnr_db': arrays['psnr'].mean(0).tolist(), 'mean_ssim': arrays['ssim'].mean(0).tolist()}, indent=2) + '\n')
    print('budget %   ' + ' '.join(f'{100 * b:6.2f}' for b in BUDGETS))
    print('PSNR dB    ' + ' '.join(f'{v:6.2f}' for v in arrays['psnr'].mean(0)))
    print('SSIM       ' + ' '.join(f'{v:6.3f}' for v in arrays['ssim'].mean(0)))
    if not args.no_wandb:
        log_to_wandb(args, arrays)


if __name__ == '__main__':
    main()
