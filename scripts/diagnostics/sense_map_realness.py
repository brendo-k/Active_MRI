"""How real is the image each run's own sensitivity maps imply? (loss_domain__sense_phase_reference_r8, readout 1)

Per val slice, inside the apodized metric mask and after the single global phase that makes it most real, the share of
energy in the imaginary part (0 = real, 0.5 = random phase) of:
- target: x = sum_c conj(S_c) y_c, the fully sampled coil images combined through the run's own maps;
- recon: the run's VarNet image on its own final mask (draw seed 1234).

A real x has Hermitian k-space, which lets the VarNet skip -k (partial Fourier). RSS-normalised maps give ~1%; maps whose
common phase is referenced to a virtual coil give ~15%.

    python scripts/diagnostics/sense_map_realness.py <run dir> [...] [--slices 32] [--min-imag 0.05] [--out realness.json]
        [--data-root 'hpc=/export/scratch/bkadota/fastmri_raw/{anatomy}'] [--train-tier S]

With --min-imag, exits 1 unless every run's median target share is at least that.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'scripts' / 'eval')]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from activemri.training.builders import build_dataloaders  # noqa: E402
from activemri.utils.multistep import step_thresholds  # noqa: E402
from eval_multistep_adaptivity import labelled, load_run  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--slices', type=int, default=32, help='evenly spaced val slices')
    parser.add_argument('--min-imag', type=float, default=None)
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--data-root', action='append', default=[], metavar='SOURCE=DIR')
    parser.add_argument('--train-tier', default=None, help='load this train tier (the val set does not depend on it)')
    return parser.parse_args()


def imaginary_share(images, metric_mask):
    shares = []
    for image, mask in zip(images, metric_mask):
        inside = image[mask > 0]
        rotated = inside * torch.exp(-0.5j * torch.angle((inside ** 2).sum()))
        shares.append(((rotated.imag ** 2).sum() / (rotated.abs() ** 2).sum()).item())
    return shares


def coil_images(kspace):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(kspace, dim=(-2, -1)), norm='ortho'), dim=(-2, -1))


@torch.no_grad()
def realness(run, args, device):
    model, checkpoint = load_run(run, 'last_model.pt', device)
    cfg = OmegaConf.load(run / '.hydra' / 'config.yaml')
    for pair in args.data_root:
        source, root = pair.split('=', 1)
        cfg.datasets.roots[source] = root
    if args.train_tier is not None:
        cfg.datasets.train_tier = args.train_tier
    _, val_loader = build_dataloaders(cfg)
    dataset = val_loader.dataset
    indices = np.unique(np.linspace(0, len(dataset) - 1, args.slices).astype(int)).tolist()
    batches = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=8,
                                          collate_fn=val_loader.collate_fn)
    shares = {'target': [], 'recon': []}
    start = 0
    for batch in batches:
        data = labelled(batch, checkpoint['options'], device)
        batch_indices = indices[start:start + data['kspace'].shape[0]]
        start += len(batch_indices)
        metric_mask = data['metric_mask'][:, 0]
        maps, _ = model.sense_maps_for(data['kspace'])
        coils = coil_images(torch.view_as_complex(data['kspace'].contiguous()))
        shares['target'] += imaginary_share((coils * maps.conj()).sum(1), metric_mask)
        masks, _ = model.sample_trajectory(data['kspace'], data['labels'],
                                           step_thresholds(1234, batch_indices, model.num_step, model.shape, device),
                                           sense_maps=maps)
        mask = masks[-1] * model._valid_kspace_mask(data['kspace']) if model.zero_unacquired else masks[-1]
        recon, _, _ = model._run_reconstructor(data['kspace'].contiguous(), mask, maps, data['labels'],
                                               model._recon_support(None, model._kspace_extent(data['kspace'])))
        shares['recon'] += imaginary_share(recon[:, 0], metric_mask)
    return {'phase_reference': getattr(checkpoint['options'], 'sens_phase_reference', 'none'), 'slices': len(indices),
            **{f'{key}_median': float(np.median(value)) for key, value in shares.items()},
            **{f'{key}_p10': float(np.percentile(value, 10)) for key, value in shares.items()},
            **{f'{key}_p90': float(np.percentile(value, 90)) for key, value in shares.items()},
            'per_slice': shares}


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = {run.name: realness(run, args, device) for run in args.runs}
    for name, row in results.items():
        print(f"{name}: phase reference {row['phase_reference']}, imaginary share of the target "
              f"{100 * row['target_median']:.1f}% (p10 {100 * row['target_p10']:.1f}%), of the VarNet image "
              f"{100 * row['recon_median']:.1f}%, {row['slices']} slices")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))
    if args.min_imag is not None:
        low = {name: row['target_median'] for name, row in results.items() if not row['target_median'] >= args.min_imag}
        print(f'below {args.min_imag}: {low}' if low else f'every run at or above {args.min_imag}')
        sys.exit(1 if low else 0)


if __name__ == '__main__':
    main()
