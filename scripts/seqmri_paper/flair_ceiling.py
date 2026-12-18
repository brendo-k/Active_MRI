"""Turning ceiling on multicoil FLAIR (reports/multistep_adaptivity__seqmri_paper_replication/proposal.md, Readouts).

An upright-trained LOUPE (L_fscr1) scored on the tilted dev half (each slice turned by its fixed angle θ in ±15°,
activemri.utils.rotation, as in reports/multistep_adaptivity__seqmri_rotation15/) three times:
  fixed    its learned map as is;
  aligned  its map turned by +θ, with the slice (`rotate_map`, bilinear, about the k-space centre);
  anti     its map turned by -θ, against the slice: the same interpolation and the same size of turn, misaligned.
All draw with the scorer's shared, unturned thresholds (activemri.utils.multistep.selection_thresholds, draw seeds 1234
and 4321); turning the thresholds too would duplicate values under nearest-neighbour interpolation and clump the draws.
aligned - fixed, paired per slice, is the most a mask that follows the tilt could gain with this reconstructor (it also
pays for the turn's blur and the reconstructor's co-adaptation to its own mask); aligned - anti isolates the alignment.
Metrics are the trainer's (PSNR / SSIM inside the apodized metric mask); CIs are 95% volume-cluster bootstraps
(10,000 draws). Strata come from configs/datasets/fastmri_local_v1/manifest.csv.

    CUDA_VISIBLE_DEVICES=1 python scripts/seqmri_paper/flair_ceiling.py \
        --run /export/scratch/bkadota/seqmri_rotation15_sync/runs_local/L_1_s42_fscr1_tF --name L_fscr1 \
        --out reports/multistep_adaptivity__seqmri_paper_replication/flair_ceiling
"""
import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'scripts'), str(REPO / 'scripts' / 'eval')]

import eval_multistep_adaptivity as ema  # noqa: E402
from activemri.utils.multistep import cluster_bootstrap, masked_slice_metrics, selection_thresholds  # noqa: E402
from activemri.utils.rotation import rotate_map  # noqa: E402

BOOTSTRAP = 10_000
CONDITIONS = {'fixed': 0, 'aligned': 1, 'anti': -1}  # sign of the map's turn
CONTRASTS = (('aligned', 'fixed'), ('aligned', 'anti'), ('anti', 'fixed'))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--checkpoint', default='last_model.pt')
    p.add_argument('--data-root', action='append', default=[], metavar='SOURCE=DIR')
    p.add_argument('--val-half', default='dev')
    p.add_argument('--rotation-max-deg', type=float, default=15.0)
    p.add_argument('--draw-seeds', type=int, nargs='+', default=list(ema.DRAW_SEEDS))
    p.add_argument('--chunk', type=int, default=8)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--device', default='cuda')
    return p.parse_args()


@contextlib.contextmanager
def turned_probabilities(sampler, angles):
    """Within the block, the sampler's unscaled scores for slice b are turned by angles[b]."""
    original = sampler.unscaled_probabilities

    def turned(*a, **kw):
        scores, uncertainty, logits = original(*a, **kw)
        scores = torch.stack([rotate_map(scores[b], float(angle)) if angle else scores[b]
                              for b, angle in enumerate(angles)])
        return scores, uncertainty, logits

    sampler.unscaled_probabilities = turned
    try:
        yield
    finally:
        sampler.unscaled_probabilities = original


def condition_strata(volumes):
    import csv
    with open(REPO / 'configs/datasets/fastmri_local_v1/manifest.csv') as f:
        rows = {r['file']: r for r in csv.DictReader(f)}
    keys = ('model', 'field', 'coils', 'acq_lines')
    return {k: np.array([rows.get(v, {}).get(k, '?') for v in volumes]) for k in keys}


def main():
    args = parse_args()
    args.rotation_angle = None
    model, checkpoint = ema.load_run(args.run, args.checkpoint, args.device)
    if model.sampler_type != 'loupe_2d' or model.num_step != 1:
        raise SystemExit(f'{args.run} is not a one-step loupe_2d run')
    dataset, collate = ema.val_data(args.run, args)
    options = checkpoint['options']
    indices = ema.scored_indices(dataset, args)
    count, seeds = len(indices), len(args.draw_seeds)
    arrays = {f'{metric}_{cond}': np.full((count, seeds), np.nan)
              for metric in ema.METRICS for cond in CONDITIONS}
    angles_all, volumes, conditions = np.zeros(count), [], []
    start = 0
    with torch.no_grad():
        for batch in ema.loader(dataset, indices, collate, args):
            part = ema.labelled(batch, options, args.device)
            rows = np.arange(start, start + len(part['kspace']))
            start += len(rows)
            angles = [float(a) for a in batch['rotation_deg']]
            angles_all[rows] = angles
            volumes += list(batch['fname'])
            conditions += list(batch['condition'])
            sense_maps, _ = model.sense_maps_for(part['kspace'])
            for s, seed in enumerate(args.draw_seeds):
                thresholds = selection_thresholds(model.sampler, seed, indices[rows], 1, model.shape, args.device)
                for cond, sign in CONDITIONS.items():
                    with turned_probabilities(model.sampler, [sign * a for a in angles]):
                        masks, _ = model.sample_trajectory(part['kspace'], part['labels'], thresholds)
                    recon = model.reconstruct_from_mask(part['kspace'], masks[-1], sense_maps, part['labels'])
                    scores = masked_slice_metrics(recon, part['target'], part['metric_mask'])
                    for metric in ema.METRICS:
                        arrays[f'{metric}_{cond}'][rows, s] = scores[metric].cpu().numpy()
            print(f'  scored {start}/{count} slices', flush=True)

    per_slice = {k: v.mean(axis=1) for k, v in arrays.items()}
    volumes = np.array(volumes)
    strata = condition_strata(volumes)
    summary = {'run': str(args.run), 'checkpoint': args.checkpoint, 'slices': count,
               'volumes': int(len(set(volumes))), 'draw_seeds': args.draw_seeds, 'val_half': args.val_half}
    bins = np.digitize(np.abs(angles_all), [5, 10])
    for metric in ('psnr', 'ssim'):
        summary[metric] = {cond: float(per_slice[f'{metric}_{cond}'].mean()) for cond in CONDITIONS}
        for a, b in CONTRASTS:
            diff = per_slice[f'{metric}_{a}'] - per_slice[f'{metric}_{b}']
            boot = cluster_bootstrap(diff, volumes, np.array(conditions), draws=BOOTSTRAP)
            summary[metric][f'{a}-{b}'] = {
                'mean': boot['mean'], 'ci95': boot['ci95'],
                'by_stratum': {key: {str(level): {'slices': int((values == level).sum()),
                                                  'mean': float(diff[values == level].mean())}
                                     for level in sorted(set(values))} for key, values in strata.items()},
                'by_abs_angle': {label: {'slices': int((bins == i).sum()),
                                         'mean': float(diff[bins == i].mean()) if (bins == i).any() else None}
                                 for i, label in enumerate(('0-5', '5-10', '10-15'))}}
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f'{args.name}.npz', volume=volumes, condition=np.array(conditions),
                        angle=angles_all, **arrays)
    (args.out / f'{args.name}.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
