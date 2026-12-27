"""Turn a trained model's sampling densities with (+θ) or against (-θ) each slice's tilt, without retraining
(reports/multistep_adaptivity__mask_turning_value/proposal.md, part A).

    python scripts/seqmri_paper/turning.py --run <runs>/Fb_s42_rot --data-root <esc> --out <dir>

Test split, each slice at its paper angle θ. Conditions: fixed (density as the model makes it), aligned (+θ), anti (-θ),
drawn with the same unturned thresholds. Sequential arms: at every step the density before the (1 - sampled) factor is
turned, its preselected centre set to 0 first, then multiplied by (1 - sampled); reconstructions and later steps follow
from the turned draws. LOUPE arms: their one map. Writes <out>/<name>.npz with per-slice ssim, psnr and mask fraction per
condition and example final masks, and <out>/<name>.json with means.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from evaluate import dataset, draw, load, paper_metrics, select, thresholds
from activemri.seqmri_paper.models import (LOUPE, TurnedLOUPE, corner_square, real_image_kspace, rescale_prob_map,
                                           turn_centred_maps, zero_filled_image)

CONDITIONS = {'fixed': 0, 'aligned': 1, 'anti': -1}


def unmasked_density(sampler, pred, observed, sampled):
    """Sampler2D.forward without its final (1 - sampled) factor; 1HW."""
    x = torch.cat([torch.cat([pred, observed], dim=-1).permute(0, 3, 1, 2), sampled], dim=1)
    if sampler.fixed_input:
        x = sampler.fixed_input_tensor
    density = F.softplus(sampler.body(x))[:, 0]
    return density / density.max()


def turn_with_empty_centre(density, centre, angle):
    return turn_centred_maps(density.masked_fill(centre, 0), torch.tensor([angle]))


def turned_density(density, sampled, centre, angle, turn=turn_with_empty_centre):
    return (turn(density, centre, angle) if angle else density) * (1 - sampled)


@torch.no_grad()
def turned_rollout(model, kspace, u, angle, turn=turn_with_empty_centre):
    """One slice (1HW2), densities turned by `angle` degrees. Returns recon (HW) and final mask (HW)."""
    centre = corner_square(model.shape, model.preselect_num, kspace.device)
    sampled = centre[None].float()
    reconstruct = lambda: model.reconstructor(zero_filled_image(kspace * sampled[..., None]))
    if isinstance(model, LOUPE):
        density = turned_density(model.prob_map()[..., 0], sampled, centre, angle, turn)
        sampled = sampled + draw(rescale_prob_map(density, model.sparsity), u[0])
        return reconstruct().norm(dim=1)[0], sampled[0]
    step_sparsity = model.budget / model.num_step / (model.shape[0] * model.shape[1])
    recon = reconstruct()
    for t in range(model.num_step):
        density = unmasked_density(model.mask_net, real_image_kspace(recon), kspace * sampled[..., None], sampled[None])
        density = turned_density(density, sampled, centre, angle, turn)
        sampled = torch.clamp(sampled + draw(rescale_prob_map(density, step_sparsity), u[t]), 0, 1)
        recon = reconstruct()
    return recon[0, 0], sampled[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--name', default=None)
    p.add_argument('--split', default='test')
    p.add_argument('--checkpoint', default='best_model.pt')
    p.add_argument('--limit', type=int, default=None, help='first N slices (smoke tests)')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    model, state = load(args.run, args.checkpoint, args.device)
    own_sign = model.turn_sign if isinstance(model, TurnedLOUPE) else 0
    steps = 1 if isinstance(model, LOUPE) else model.num_step
    ds = dataset(args, 'paper')
    meta, metrics, fractions, masks = [], [], [], []
    for i in select(ds, args.limit):
        kspace, target, _ = ds[i]
        kspace, u = kspace[None].to(args.device), thresholds(i, steps)
        rows = [turned_rollout(model, kspace, u, sign * ds.meta(i)[2]) for sign in CONDITIONS.values()]
        meta.append(ds.meta(i))
        metrics.append([paper_metrics(target[0].numpy(), r.cpu().numpy())[:2] for r, _ in rows])
        fractions.append([float(m.mean()) for _, m in rows])
        if i % 600 == 300:
            masks.append(np.stack([np.fft.fftshift(m.cpu().numpy()) for _, m in rows]).astype(bool))
    metrics, fractions = np.array(metrics), np.array(fractions)
    arrays = {f'{metric}_{cond}': metrics[:, c, m] for c, cond in enumerate(CONDITIONS)
              for m, metric in enumerate(('ssim', 'psnr'))}
    arrays.update({f'fraction_{cond}': fractions[:, c] for c, cond in enumerate(CONDITIONS)})
    name = args.name or f'{args.run.name}__turning'
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f'{name}.npz', files=np.array([m[0] for m in meta]),
                        slices=np.array([m[1] for m in meta]), angles=np.array([m[2] for m in meta]),
                        example_masks=np.array(masks), **arrays)
    summary = {'run': str(args.run), 'epoch': state['epoch'], 'slices': len(meta), 'trained_turn_sign': own_sign,
               **{k: float(v.mean()) for k, v in arrays.items()}}
    (args.out / f'{name}.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
