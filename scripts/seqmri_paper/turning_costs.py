"""What does turning a map cost apart from its direction? Exploratory, added 2026-12-26 after parts A and T were scored
(reports/multistep_adaptivity__mask_turning_value).

turning.py empties the preselected centre before the turn, so the turned map has a hole just outside the centre square,
and its bilinear turn blurs the map. Here the centre is first filled with the mean of the 2-pixel ring around it
(no hole), and the turn is either bilinear or nearest-neighbour (no blur). `there_and_back` turns by +θ, then -θ,
bilinearly: blur (twice) without a net turn. Same slices, thresholds and output layout as turning.py.

    python scripts/seqmri_paper/turning_costs.py --run <runs>/L_s42_rot --data-root <esc> --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from evaluate import dataset, load, paper_metrics, select, thresholds
from turning import turned_rollout
from activemri.seqmri_paper.models import LOUPE, turn_centred_maps


def fill_centre(density, centre):
    wide = F.max_pool2d(torch.fft.fftshift(centre.float())[None, None], 5, 1, 2)[0, 0]
    ring = torch.fft.ifftshift(wide).bool() & ~centre
    return torch.where(centre, density[:, ring].mean(), density)


def filled_turn(mode, sign=1, back=False):
    def turn(density, centre, angle):
        a = torch.tensor([sign * angle])
        turned = turn_centred_maps(fill_centre(density, centre), a, mode)
        return turn_centred_maps(turned, -a, mode) if back else turned
    return turn


CONDITIONS = {'aligned_bilinear': filled_turn('bilinear'), 'anti_bilinear': filled_turn('bilinear', -1),
              'aligned_nearest': filled_turn('nearest'), 'anti_nearest': filled_turn('nearest', -1),
              'there_and_back': filled_turn('bilinear', back=True)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--checkpoint', default='best_model.pt')
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    model, _ = load(args.run, args.checkpoint, args.device)
    steps = 1 if isinstance(model, LOUPE) else model.num_step
    ds = dataset(args, 'paper')
    meta, metrics = [], []
    for i in select(ds, args.limit):
        kspace, target, _ = ds[i]
        kspace, u, angle = kspace[None].to(args.device), thresholds(i, steps), ds.meta(i)[2]
        recons = [turned_rollout(model, kspace, u, 0)[0]]
        recons += [turned_rollout(model, kspace, u, angle, turn)[0] for turn in CONDITIONS.values()]
        meta.append(ds.meta(i))
        metrics.append([paper_metrics(target[0].numpy(), r.cpu().numpy())[:2] for r in recons])
    metrics = np.array(metrics)
    arrays = {f'{metric}_{cond}': metrics[:, c, m] for c, cond in enumerate(['fixed', *CONDITIONS])
              for m, metric in enumerate(('ssim', 'psnr'))}
    args.out.mkdir(parents=True, exist_ok=True)
    name = f'{args.run.name}__turning_costs'
    np.savez_compressed(args.out / f'{name}.npz', files=np.array([m[0] for m in meta]),
                        slices=np.array([m[1] for m in meta]), angles=np.array([m[2] for m in meta]), **arrays)
    summary = {'run': args.run.name, 'slices': len(meta), **{k: round(float(v.mean()), 4) for k, v in arrays.items()}}
    (args.out / f'{name}.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
