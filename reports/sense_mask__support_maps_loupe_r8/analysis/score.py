"""Score the sense_mask__support_maps_loupe_r8 runs by region, on all local v1 val volumes.

Each run's last_model.pt goes through the trainer's validation path (same loader, the unshifted blue-noise evaluation
mask, model.loss). Every slice's error is split into regions built from its fully sampled k-space, identical for all
arms:
  trainer     the apodized per-anatomy metric mask the trainer scores in (head / knee outline)
  kept        trainer mask inside the pre_network support (RSS of the 10 x 10 k-space centre > 0.1 of its max)
  cut         trainer mask outside that support: tissue the pre arm zeroes
  background  outside the trainer mask
Per-slice MSE is the mean over the region's own pixels; PSNR uses the slice's target max, as the trainer does.

    python reports/sense_mask__support_maps_loupe_r8/analysis/score.py --device cuda:0 --arms null_s42 pre_s42
"""
import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from omegaconf import OmegaConf  # noqa: E402

from activemri.training.builders import build_dataloaders  # noqa: E402
from activemri.training.trainer import build_model  # noqa: E402
from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402
from activemri.utils.metrics import MaskedMetricAccumulator, masked_ssim  # noqa: E402

EXP_DIR = Path(os.environ.get('EXP_DIR', '/export/scratch/bkadota/sense_mask__support_maps_loupe_r8'))
OUT = Path(__file__).resolve().parent.parent / 'results'
ARMS = tuple(f'{method}_s{seed}' for seed in (42, 43, 44) for method in ('null', 'pre'))
REGIONS = ('trainer', 'kept', 'cut', 'background')
SSIM_REGIONS = ('trainer', 'kept')


def load_model(arm, device):
    checkpoint = torch.load(EXP_DIR / 'runs' / arm / 'last_model.pt', map_location='cpu', weights_only=False)
    options = checkpoint['options']
    if checkpoint['epoch'] + 1 != options.num_epochs:
        raise SystemExit(f'{arm} stopped at epoch {checkpoint["epoch"] + 1} of {options.num_epochs}')
    model = build_model(options).to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    return model, options, checkpoint


def val_loader_for(arm, num_workers):
    cfg = OmegaConf.load(EXP_DIR / 'runs' / arm / '.hydra' / 'config.yaml')
    cfg.datasets.val_limit_volumes = 1.0
    cfg.datasets.num_workers = num_workers
    return build_dataloaders(cfg)[1]


def model_inputs(batch, device):
    return {key: batch[key].to(device) for key in ('sense_maps', 'kspace_support') if key in batch}


def acquired_fraction(mask, kspace):
    valid = (torch.view_as_complex(kspace.contiguous()).abs().sum(dim=1, keepdim=True) > 0).float()
    return (mask.float().expand_as(valid) * valid).sum(dim=(1, 2, 3)) / valid.sum(dim=(1, 2, 3))


@torch.no_grad()
def score(arm, device, num_workers, max_batches=None):
    model, options, checkpoint = load_model(arm, device)
    val_loader = val_loader_for(arm, num_workers)
    meta = {'recon_weight': 1.0, 'kspace_weight': 0.0, 'uncertainty_weight': options.uncertainty_weight,
            'anatomy_weight': options.anatomy_weight}
    accumulator = MaskedMetricAccumulator(device=device)
    rows, losses, outputs, keys, masks = [], [], [], [], []
    targets, supports, trainer_masks = [], [], []
    deterministic = None
    for batch_index, batch in enumerate(val_loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        kspace, target = batch['kspace'].to(device), batch['target'].to(device)
        anatomies = list(batch['anatomy'])
        inputs = model_inputs(batch, device)
        pred = model(target, kspace, **inputs)
        if deterministic is None:
            deterministic = bool(torch.equal(pred['mask'], model(target, kspace, **inputs)['mask']))
        output = pred['output'][-1] if isinstance(pred['output'], list) else pred['output']
        target4 = target if output.dim() == target.dim() else target.unsqueeze(1)
        loss, _ = model.loss(pred, {'target': target, 'kspace': kspace}, meta, options.loss_type)
        losses.append(loss.item())

        _, pre_support = model.sensetivity_net(torch.view_as_complex(kspace.contiguous()), mask_method='pre_network')
        trainer = metric_mask_from_real_kspace(kspace, anatomies).bool()
        support = pre_support.bool()
        regions = {'trainer': trainer, 'kept': trainer & support, 'cut': trainer & ~support, 'background': ~trainer}
        accumulator.update(output, target4, trainer.float())

        error = output - target4
        peak = target4.amax(dim=(1, 2, 3))
        stats = {}
        for name, region in regions.items():
            weights = region.float()
            count = weights.sum(dim=(1, 2, 3))
            sse = (error.pow(2) * weights).sum(dim=(1, 2, 3))
            stats[name] = {'count': count, 'sse': sse, 'sae': (error.abs() * weights).sum(dim=(1, 2, 3)),
                           'energy': (target4.pow(2) * weights).sum(dim=(1, 2, 3)),
                           'psnr': 10 * torch.log10(peak ** 2 / (sse / count.clamp(min=1)).clamp(min=1e-20))}
        for name in SSIM_REGIONS:
            stats[name]['ssim'] = masked_ssim(output, target4, regions[name].float())
        mask = pred['mask'].float().expand(len(anatomies), -1, -1, -1)
        fraction = acquired_fraction(mask, kspace)

        for i, anatomy in enumerate(anatomies):
            row = {'fname': batch['fname'][i], 'slice_id': int(batch['slice_id'][i]), 'anatomy': anatomy,
                   'condition': batch[options.label_key][i] if options.label_key in batch else anatomy, 'peak': float(peak[i]),
                   'pre_support_area': float(pre_support[i].float().mean()), 'sampled_fraction': float(fraction[i])}
            for name, values in stats.items():
                for key, tensor in values.items():
                    row[f'{name}_{key}'] = float(tensor[i])
            rows.append(row)
            keys.append(f'{batch["fname"][i]}:{int(batch["slice_id"][i])}')
        outputs.append(output[:, 0].half().cpu())
        masks.append(mask[:, 0].bool().cpu())
        targets.append(target4[:, 0].half().cpu())
        supports.append(support[:, 0].cpu())
        trainer_masks.append(trainer[:, 0].cpu())

    pooled = {name: float(value) for name, value in accumulator.compute().items()}
    fractions = np.array([row['sampled_fraction'] for row in rows])
    summary = {'arm': arm, 'epoch': checkpoint['epoch'] + 1, 'n_slices': len(rows), 'val_loss': float(np.mean(losses)),
               'eval_mask_deterministic': deterministic, 'sampled_fraction_min': float(fractions.min()),
               'sampled_fraction_max': float(fractions.max()), 'sampled_fraction_mean': float(fractions.mean()),
               **pooled}
    OUT.mkdir(exist_ok=True)
    (OUT / f'{arm}_slices.json').write_text(json.dumps(rows))
    (OUT / f'{arm}_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    np.savez_compressed(EXP_DIR / 'scores' / f'{arm}_images.npz', output=torch.cat(outputs).numpy(),
                        mask=torch.cat(masks).numpy(), keys=np.array(keys))
    reference = EXP_DIR / 'scores' / 'reference_images.npz'
    if not reference.exists():
        np.savez_compressed(reference, target=torch.cat(targets).numpy(), pre_support=torch.cat(supports).numpy(),
                            trainer_mask=torch.cat(trainer_masks).numpy(), keys=np.array(keys))
    torch.save({'mask_param': checkpoint['model']['sampler.mask_net.mask'].clone(), 'slope': options.slope},
               EXP_DIR / 'scores' / f'{arm}_mask_param.pt')
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--arms', nargs='+', default=list(ARMS))
    parser.add_argument('--max-batches', type=int, help='score only this many val batches (a smoke test)')
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    (EXP_DIR / 'scores').mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        score(arm, args.device, args.num_workers, args.max_batches)


if __name__ == '__main__':
    main()
