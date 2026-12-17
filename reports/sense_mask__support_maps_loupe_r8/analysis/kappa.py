"""C2: condition number of the support-restricted data-consistency normal operator under each run's evaluation mask.

Operator (as in the training-free study, /export/scratch/bkadota/support_dc_explore/study_2d.py):
    A(x) = sum_c conj(w s_c) F^H M F (w s_c x) + mu x,   mu = 1e-3,
with s_c unit-norm ESPIRiT maps (BART ecalib, crop 0) and w a support weight. kappa = lambda_max / lambda_min, with the
extremes from CG's Lanczos tridiagonal (and a power iteration for lambda_max). A mask with a null space on the support
sits at the cap, about (lambda_max + mu) / mu ~ 1e3.

Support arms:
  object      the image-domain object support (smoothed RSS above 2 x the corner level), the frozen C2 readout
  rss         w = 1 everywhere (no support), for reference

Slices: the training-free study's two T2 slices (AXT2_205_6000026, slice 1 = large support, 14 = small), and optionally
FLAIR val slices given as fname:slice. Each run's mask is its own evaluation mask for that slice (model forward in eval
mode: unshifted blue-noise thresholds over the slice's acquired region at R = 8).

    python reports/sense_mask__support_maps_loupe_r8/analysis/kappa.py --device cuda:0
"""
import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from activemri.datasets.fastmri_data import FastMRIDataset  # noqa: E402
from activemri.training.trainer import build_model  # noqa: E402
from activemri.utils.bart_ecalib import ecalib_sense_maps  # noqa: E402

EXP_DIR = Path(os.environ.get('EXP_DIR', '/export/scratch/bkadota/sense_mask__support_maps_loupe_r8'))
OUT = Path(__file__).resolve().parent.parent / 'results'
BRAIN_VAL = Path('/export/scratch/bkadota/fastmri_raw/brain/multicoil_val')
T2_SLICES = ['file_brain_AXT2_205_6000026.h5:1', 'file_brain_AXT2_205_6000026.h5:14']
ARMS = tuple(f'{method}_s{seed}' for seed in (42, 43, 44) for method in ('null', 'pre'))
MU = 1e-3
CG_ITERS = 6000
POWER_ITERS = 300


def fft2c(x):
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm='ortho'), dim=(-2, -1))


def ifft2c(k):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm='ortho'), dim=(-2, -1))


def load_slice(spec):
    fname, slice_id = spec.split(':')
    dataset = FastMRIDataset.__new__(FastMRIDataset)
    dataset.anatomy, dataset.readout_crop, dataset.image_shape, dataset.num_coils = 'brain', False, (320, 320), 16
    kspace, _, _ = dataset.slice_kspace(BRAIN_VAL / fname, int(slice_id))
    kspace = kspace.to(torch.complex128)
    return kspace / ifft2c(kspace).abs().pow(2).sum(0).sqrt().amax()


def object_support(kspace, background_multiple=2.0, smooth=5):
    from scipy import ndimage
    image = ifft2c(kspace).abs().pow(2).sum(0).sqrt().float()
    blurred = F.avg_pool2d(image[None, None], smooth, 1, smooth // 2)[0, 0]
    corners = torch.cat([blurred[:24, :24].flatten(), blurred[:24, -24:].flatten(), blurred[-24:, :24].flatten(),
                         blurred[-24:, -24:].flatten()])
    labels, count = ndimage.label((blurred > background_multiple * corners.median()).numpy())
    if count == 0:
        return torch.zeros_like(blurred).double()
    largest = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
    return torch.from_numpy(ndimage.binary_fill_holes(largest)).double()


def unit_espirit_maps(kspace):
    maps, _ = ecalib_sense_maps(kspace.to(torch.complex64), calib=24, crop=0.0)
    maps = maps.to(torch.complex128)
    return maps / maps.abs().pow(2).sum(0).sqrt().clamp_min(1e-12)


class Normal:
    def __init__(self, maps, m):
        self.maps, self.m = maps, m

    def __call__(self, x):
        return (self.maps.conj() * ifft2c(fft2c(self.maps * x) * self.m)).sum(0) + MU * x


def cg_lanczos(op, b, iters, tol):
    x, r = torch.zeros_like(b), b.clone()
    p = r.clone()
    rr = torch.vdot(r.flatten(), r.flatten()).real
    b_norm = rr.sqrt()
    alphas, betas = [], []
    for _ in range(iters):
        q = op(p)
        alpha = rr / torch.vdot(p.flatten(), q.flatten()).real
        x, r = x + alpha * p, r - alpha * q
        rr_new = torch.vdot(r.flatten(), r.flatten()).real
        beta = rr_new / rr
        p, rr = r + beta * p, rr_new
        alphas.append(alpha.item())
        betas.append(beta.item())
        if rr.sqrt() / b_norm < tol:
            break
    n = len(alphas)
    diag = np.array([1 / alphas[0]] + [1 / alphas[j] + betas[j - 1] / alphas[j - 1] for j in range(1, n)])
    off = np.array([math.sqrt(betas[j]) / alphas[j] for j in range(n - 1)])
    ritz = np.linalg.eigvalsh(np.diag(diag) + np.diag(off, 1) + np.diag(off, -1))
    return ritz[0], ritz[-1], n


def power_max(op, weights, iters):
    x = torch.randn(weights.shape, dtype=torch.complex128, device=weights.device) * (weights > 0)
    lam = torch.tensor(0.0)
    for _ in range(iters):
        x = op(x)
        lam = torch.linalg.vector_norm(x)
        x = x / lam
    return lam.item()


def kappa(maps, weights, mask, kspace):
    op = Normal(maps * weights[None], mask)
    b = (op.maps.conj() * ifft2c(kspace * mask)).sum(0)
    lo, ritz_hi, iters = cg_lanczos(op, b, CG_ITERS, 1e-10)
    hi = max(ritz_hi, power_max(op, weights, POWER_ITERS))
    return {'kappa': hi / lo, 'lambda_min': lo - MU, 'lambda_max': hi - MU, 'cg_iters': iters}


@torch.no_grad()
def evaluation_mask(model, kspace, device):
    """The run's evaluation mask for this slice: the sampler's mask in eval mode, without the reconstruction. On a GPU
    it is checked against the full model forward, which also runs the VarNet."""
    kspace_input = torch.view_as_real(kspace.to(torch.complex64))[None].to(device)
    mask = model.propose_mask(kspace_input)['mask']
    if device.type == 'cuda':
        target = ifft2c(kspace).abs().pow(2).sum(0).sqrt().float()[None].to(device)
        if not torch.equal(mask, model(target, kspace_input)['mask']):
            raise RuntimeError('propose_mask differs from the forward pass mask')
    return mask[0, 0].double()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--arms', nargs='+', default=list(ARMS))
    parser.add_argument('--slices', nargs='+', default=T2_SLICES, help='fname:slice under the brain val root')
    parser.add_argument('--out', default='kappa.json')
    args = parser.parse_args()
    device = torch.device(args.device)
    slices = {}
    for spec in args.slices:
        kspace = load_slice(spec)
        support = object_support(kspace)
        slices[spec] = {'kspace': kspace.to(device), 'maps': unit_espirit_maps(kspace).to(device),
                        'weights': {'object': support.to(device), 'rss': torch.ones_like(support).to(device)},
                        'support_pe_fraction': support.sum(1).amax().item() / support.shape[1]}
    rows = []
    for arm in args.arms:
        checkpoint = torch.load(EXP_DIR / 'runs' / arm / 'last_model.pt', map_location='cpu', weights_only=False)
        model = build_model(checkpoint['options']).to(device)
        model.load_state_dict(checkpoint['model'])
        model.eval()
        for spec, data in slices.items():
            mask = evaluation_mask(model, data['kspace'], device)
            acquired = (data['kspace'].abs().sum(0) > 0).double()
            for weight_name, weights in data['weights'].items():
                row = {'arm': arm, 'slice': spec, 'support': weight_name,
                       'support_pe_fraction': data['support_pe_fraction'],
                       'sampled_fraction': float((mask * acquired).sum() / acquired.sum()),
                       **kappa(data['maps'], weights, mask, data['kspace'])}
                rows.append(row)
                print(json.dumps(row), flush=True)
        del model
    OUT.mkdir(exist_ok=True)
    (OUT / args.out).write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
