"""Masks and reconstructions of one SeqMRI repeat and one LOUPE network with each draw, for figures.py.

The slices are picked from the control's scores alone, before anyone looks at an image: in the protocol where SeqMRI leads LOUPE and in
the other scans, the slice where F_shifted_r1 has the median PSNR. Written to EXP_DIR/examples.npz (untracked).

    CUDA_VISIBLE_DEVICES=0 python reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/examples.py
"""
import argparse
import sys

import numpy as np
import torch

from common import EXP_DIR, REPO, run_dir

sys.path[:0] = [str(REPO), str(REPO / 'scripts' / 'eval')]
import compare  # noqa: E402
import eval_multistep_adaptivity as scorer  # noqa: E402

NETWORKS = ('F_shifted_r1', 'F_greedy_r1', 'L_shifted_s42', 'L_greedy_s42')


def picks():
    scores, _, protocol = compare.load()
    psnr = scores['F_shifted_r1']['psnr'][:, 0]
    chosen = {}
    for name, keep in (('198-line protocol', protocol), ('other scans', ~protocol)):
        rows = np.flatnonzero(keep)
        chosen[name] = int(rows[np.argsort(psnr[rows])[len(rows) // 2]])
    return chosen


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda')
    device = parser.parse_args().device
    chosen = picks()
    settings = argparse.Namespace(workers=0, chunk=2, val_half='dev', data_root=[])
    dataset, collate = scorer.val_data(run_dir('L_shifted_s42'), settings)
    batch = collate([dataset[row] for row in chosen.values()])
    stored = {'names': np.array(list(chosen)), 'slices': np.array([f'{f}:{int(s)}' for f, s in zip(batch['fname'], batch['slice_id'])])}
    for name in NETWORKS:
        model, checkpoint = scorer.load_run(run_dir(name), 'last_model.pt', device)
        part = scorer.labelled(batch, checkpoint['options'], device)
        maps, _ = model.sense_maps_for(part['kspace'])
        masks, details = model.sample_trajectory(part['kspace'], part['labels'], sense_maps=maps)
        centre, _ = model._initial_masks(part['kspace'])
        image = model.reconstruct_from_mask(part['kspace'], masks[-1], maps, part['labels'])
        steps = centre + sum((step + 2) * (after - before) for step, (before, after) in enumerate(zip([centre, *masks], masks)))
        stored |= {f'{name}_steps': steps[:, 0].byte().cpu().numpy(), f'{name}_output': image[:, 0].cpu().numpy(),
                   f'{name}_density': sum(d['rescaled'] for d in details)[:, 0].float().cpu().numpy()}
        stored |= {'target': part['target'][:, 0].cpu().numpy(), 'region': part['metric_mask'].view(part['target'].shape)[:, 0].cpu().numpy()}
    np.savez_compressed(EXP_DIR / 'examples.npz', **stored)
    print(dict(zip(chosen, stored['slices'].tolist())))


if __name__ == '__main__':
    main()
