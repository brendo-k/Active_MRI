"""Post hoc: does F choose its k-space side from the data's energy, or from a protocol cue (acquired extent, mask)?

`--transform conjflip`: every slice's coil k-space X_c is replaced by conj(X_c(-k)), the point reflection about the grid centre (index 160 on
both axes, as `score_geometry.point_mirror`). Each coil image becomes its complex conjugate: the RSS target, the image
magnitude and the acquired region (symmetric about the centre to within one line) are unchanged, but the k-space energy
right and left of the centre column swap. The run is then scored as in `score_geometry.py --map none` (same scorer, same
draws) and the side share of every final mask is recorded. If F reads the energy, its side flips with it; if it keys on
the protocol, it does not.

`--transform crop198`: every slice's coil k-space is zeroed outside grid columns 61-258, the acquired span of the
198-line AXFLAIR_202 Aera scans, so wider scans look like that protocol's support (the extent check is skipped; PSNR
against the uncropped target is not meaningful). If F keys on the acquired extent, it moves right on cropped scans.

    CUDA_VISIBLE_DEVICES=0 python reports/multistep_adaptivity__phase_fov_geometry/analysis/conj_flip_probe.py \
        --snapshot <phase_fov_geometry__run-3ed462c> --geometry <geometry.csv> --run checkpoints/F_white_s42 \
        --name F_white_s42__conjflip --out <report>/scores --draw-seeds 1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_geometry  # noqa: E402


def conj_point_reflection(kspace):
    """conj(X(-k)) of real-view coil k-space [..., H, W, 2], -k about index GRID_CENTRE on both axes."""
    height, width = kspace.shape[-3], kspace.shape[-2]
    centre = score_geometry.GRID_CENTRE
    reflected = torch.roll(kspace.flip(-3).flip(-2), shifts=(2 * centre - height + 1, 2 * centre - width + 1),
                           dims=(-3, -2))
    return torch.stack([reflected[..., 0], -reflected[..., 1]], dim=-1)


CROP_COLUMNS = (61, 258)


def crop_columns(kspace):
    """Real-view coil k-space [..., H, W, 2] with every column outside CROP_COLUMNS zeroed."""
    keep = torch.zeros(kspace.shape[-2], dtype=kspace.dtype, device=kspace.device)
    keep[CROP_COLUMNS[0]:CROP_COLUMNS[1] + 1] = 1
    return kspace * keep.view(-1, 1)


TRANSFORMS = {'conjflip': conj_point_reflection, 'crop198': crop_columns}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--draw-seeds', type=int, nargs='+', required=True)
    parser.add_argument('--transform', choices=sorted(TRANSFORMS), default='conjflip')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    scorer = score_geometry.load_scorer(args.snapshot.resolve())
    hooks = score_geometry.Hooks('none', score_geometry.read_geometry(args.geometry))
    labelled = scorer.labelled

    def flipped_labelled(batch, options, device):
        part = labelled(batch, options, device)
        if part['kspace'].shape[-1] != 2:
            raise ValueError(f"expected real-view coil k-space [..., 2], got {tuple(part['kspace'].shape)}")
        part['kspace'] = TRANSFORMS[args.transform](part['kspace'])
        return part

    scorer.labelled = hooks.wrap_labelled(flipped_labelled)
    if args.transform == 'crop198':
        hooks.check_extents = lambda *unused: None
    load_run = scorer.load_run
    scorer.load_run = lambda *a, **k: (lambda model_checkpoint: (hooks.wrap_model(model_checkpoint[0]),
                                                                 model_checkpoint[1]))(load_run(*a, **k))
    datasets_config = scorer.datasets_config

    def local_datasets_config(run, score_args):
        cfg = datasets_config(run, score_args)
        cfg.datasets.roots.hpc = score_geometry.LOCAL_DATA_ROOT
        cfg.datasets.train_tier = 'S'
        return cfg

    scorer.datasets_config = local_datasets_config
    sys.argv = [sys.argv[0], 'score', '--run', str(args.run), '--name', args.name, '--out', str(args.out),
                '--val-half', 'all', '--draw-seeds', *map(str, args.draw_seeds), '--no-swap', '--no-sensitivity',
                '--figures', '0', '--no-wandb', '--chunk', '8', '--workers', '8', '--device', args.device]
    scorer.score(scorer.parse_args())
    np.savez_compressed(args.out / f'{args.name}__side.npz', **{k: np.array(v) for k, v in hooks.side.items()})
    (args.out / f'{args.name}__hooks.json').write_text(json.dumps({
        'transform': args.transform, 'snapshot_head': score_geometry.git_head(args.snapshot),
        'analysis_head': score_geometry.git_head(Path(__file__).resolve().parent),
        'extent_mismatches': hooks.extent_mismatches, 'trajectory_calls': hooks.calls}, indent=2) + '\n')


if __name__ == '__main__':
    main()
