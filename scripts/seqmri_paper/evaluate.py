"""Score the SeqMRI paper replication runs (reports/multistep_adaptivity__seqmri_paper_replication/proposal.md).

    python scripts/seqmri_paper/evaluate.py score --run <runs>/F_s42_rot --data-root <esc> --angles paper --out <dir>
    python scripts/seqmri_paper/evaluate.py ceiling --run <runs>/L_s42_up --data-root <esc> --out <dir>
    python scripts/seqmri_paper/evaluate.py probe --run <runs>/F_s42_rot --data-root <esc> --out <dir>

score: the test split (49 volumes), each slice at its paper angle (--angles paper) or upright (--angles 0). Per slice,
the paper's metrics on the 128 x 128 magnitude image (skimage SSIM with a 7 x 7 window and PSNR, data range = target
max, full image; NMSE), one draw per slice (LOUPE draws per slice, as the original tester with batch size 1). Writes
<out>/<name>.npz (per slice + three example slices at the 25/50/75th SSIM percentile with target, recon and per-step
masks) and <out>/<name>.json (means).

ceiling: an upright-trained LOUPE on the tilted test split, its probability map left as is (fixed), turned by each
slice's own angle θ (aligned: the same scipy.ndimage.rotate about the array centre as the data, bilinear, centre square
kept at 0) or by -θ (anti: the same blur and size of turn, misaligned). All three use the same unturned uniform
thresholds per slice (turning thresholds by nearest neighbour would duplicate values and clump draws). Paired per-slice
metrics; aligned - fixed is the ceiling for this reconstructor, aligned - anti isolates the alignment.

probe: w, how far each step's sampling density turns with the slice. Every test slice is scored upright and turned by
each angle in ANGLES, with its per-step thresholds turned by the same angle (nearest neighbour), so an exactly
rotation-equivariant sampler draws turned masks. With p the step density upright (Sampler2D's softplus over its maximum,
times 1 - mask; LOUPE's sigmoid map), q turned, R p the upright density turned, z standardised over OMEGA (the annulus
12 <= r <= 60 pixels around the rotation centre, which holds the 16 x 16 centre's turns inside its hole):
    d = z(R p) - z(p),  w = <z(q) - z(p), d> / <d, d>;  0: stays put, 1: turns fully.
Per slice numerators and denominators are saved; pooling is sum over sum. w_anti uses d from R_{-θ} p (the same blur and
size of turn, the wrong way): a sampler that only reacts to any change of input scores w ≈ w_anti, one that follows the
tilt scores w > w_anti. --thresholds fixed (added after the frozen proposal) keeps the draw thresholds unturned, so a
data-blind twin, whose later densities depend only on its own earlier draws, scores w = w_anti = 0 exactly; with
turned thresholds the twin inherits the thresholds' turn through its earlier masks.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndimage
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from activemri.seqmri_paper.data import ESCKnee  # noqa: E402
from activemri.seqmri_paper.models import (LOUPE, TurnedLOUPE, binarize, corner_square, real_image_kspace,  # noqa: E402
                                           rescale_prob_map, zero_filled_image)
from train import build_model  # noqa: E402

ANGLES = (-15.0, -7.5, 7.5, 15.0)
DRAW_SEED = 1234
SIZE = 128
yy, xx = np.mgrid[:SIZE, :SIZE]
RADIUS = np.hypot(yy - (SIZE - 1) / 2, xx - (SIZE - 1) / 2)
OMEGA = (RADIUS >= 12) & (RADIUS <= 60)


def load(run, checkpoint, device):
    state = torch.load(Path(run) / checkpoint, map_location='cpu', weights_only=False)
    model = build_model(state['arm'])
    model.load_state_dict(state['model'])
    return model.to(device).eval(), state


def paper_metrics(target, recon):
    data_range = float(target.max())
    return (float(structural_similarity(target, recon, data_range=data_range)),
            float(peak_signal_noise_ratio(target, recon, data_range=data_range)),
            float(np.linalg.norm(target - recon) ** 2 / np.linalg.norm(target) ** 2))


def centred(x):
    return np.fft.fftshift(x)


def uncentred(x):
    return np.fft.ifftshift(x)


def turn_map(m, angle, order):
    """Turn an ifftshifted HW map like the data: centred, ndimage.rotate about the array centre."""
    if angle == 0:
        return m
    return uncentred(ndimage.rotate(centred(m), angle, reshape=False, order=order, mode='nearest'))


def thresholds(index, steps, angle=0.0):
    rng = np.random.default_rng([DRAW_SEED, index])
    return [turn_map(rng.random((SIZE, SIZE)), angle, order=0) for _ in range(steps)]


def draw(rescaled, u):
    return (rescaled > torch.as_tensor(u, dtype=rescaled.dtype, device=rescaled.device)).float()


@torch.no_grad()
def rollout(model, kspace, u=None, prob_map=None):
    """One slice (1HW2). Returns final recon (HW), per-step masks (list of HW, cumulative), per-step densities."""
    if isinstance(model, LOUPE):
        prob = model.prob_map() if prob_map is None else prob_map
        rescaled = rescale_prob_map(prob, model.sparsity)
        mask = binarize(rescaled) if u is None else draw(rescaled[0, :, :, 0], u[0])[None, :, :, None]
        centre = corner_square(model.shape, model.preselect_num, mask.device)
        mask = torch.where(centre[None, :, :, None], torch.ones_like(mask), mask)
        recon = model.reconstructor(zero_filled_image(mask * kspace)).norm(dim=1, keepdim=True)
        return recon[0, 0], [mask[0, :, :, 0]], [prob[0, :, :, 0]]
    shape = model.shape
    old_mask = corner_square(shape, model.preselect_num, kspace.device)[None, None].float()
    pred = real_image_kspace(model.reconstructor(zero_filled_image(kspace * old_mask.permute(0, 2, 3, 1))))
    masks, densities = [], []
    budget = model.budget / model.num_step
    for t in range(model.num_step):
        observed = kspace * old_mask.permute(0, 2, 3, 1)
        scores = model.mask_net(torch.cat([pred, observed], dim=-1), old_mask)
        rescaled = rescale_prob_map(scores, budget / (shape[0] * shape[1]))
        new = binarize(rescaled) if u is None else draw(rescaled[0, 0], u[t])[None, None]
        old_mask = torch.clamp(old_mask + new, 0, 1)
        recon = model.reconstructor(zero_filled_image(old_mask.permute(0, 2, 3, 1) * kspace))
        pred = real_image_kspace(recon)
        masks.append(old_mask[0, 0])
        densities.append(scores[0, 0])
    return recon[0, 0], masks, densities


def dataset(args, angles):
    norm = json.loads((Path(args.data_root) / 'summary.json').read_text())['norm']
    return ESCKnee(args.data_root, args.split, norm, rotate=angles == 'paper',
                   angles=None if angles == 'paper' else float(angles))


def select(ds, limit):
    return range(len(ds)) if limit is None else range(min(limit, len(ds)))


def score(args):
    model, state = load(args.run, args.checkpoint, args.device)
    ds = dataset(args, args.angles)
    torch.manual_seed(DRAW_SEED)
    rows, keep = [], {}
    for i in select(ds, args.limit):
        kspace, target, _ = ds[i]
        prob = None
        if isinstance(model, TurnedLOUPE):
            prob = model.turned_prob_map(torch.tensor([ds.meta(i)[2]], device=args.device))
        recon, masks, _ = rollout(model, kspace[None].to(args.device), prob_map=prob)
        t, r = target[0].numpy(), recon.cpu().numpy()
        rows.append((*ds.meta(i), *paper_metrics(t, r), float(masks[-1].mean())))
        keep[i] = (t, r, np.stack([centred(m.cpu().numpy()) for m in masks]))
    files, slices, angles, ssim, psnr, nmse, frac = map(np.array, zip(*rows))
    picks = [int(np.argsort(ssim)[int(q * (len(ssim) - 1))]) for q in (0.25, 0.5, 0.75)]
    name = args.name or f"{Path(args.run).name}_{args.angles}"
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f'{name}.npz', files=files, slices=slices, angles=angles, ssim=ssim, psnr=psnr,
                        nmse=nmse, mask_fraction=frac, example_index=np.array(picks),
                        example_target=np.stack([keep[p][0] for p in picks]),
                        example_recon=np.stack([keep[p][1] for p in picks]),
                        example_masks=np.stack([keep[p][2] for p in picks]))
    summary = {'run': str(args.run), 'checkpoint': args.checkpoint, 'epoch': state['epoch'], 'angles': args.angles,
               'slices': len(rows), 'volumes': len(set(files)), 'ssim_x100': 100 * float(ssim.mean()),
               'psnr_db': float(psnr.mean()), 'nmse': float(nmse.mean()), 'mask_fraction': float(frac.mean())}
    (args.out / f'{name}.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


def ceiling(args):
    model, state = load(args.run, args.checkpoint, args.device)
    assert isinstance(model, LOUPE), 'the ceiling is defined for a LOUPE run'
    ds = dataset(args, 'paper')
    base = model.prob_map().detach()
    centre = corner_square(model.shape, model.preselect_num).numpy()
    conditions = {'fixed': 0, 'aligned': 1, 'anti': -1}
    rows = []
    for i in select(ds, args.limit):
        kspace, target, _ = ds[i]
        angle = ds.meta(i)[2]
        metrics = []
        for sign in conditions.values():
            turned = turn_map(base[0, :, :, 0].cpu().numpy(), sign * angle, order=1)
            turned[centre] = 0
            prob = torch.as_tensor(turned, dtype=base.dtype, device=args.device)[None, :, :, None]
            recon, _, _ = rollout(model, kspace[None].to(args.device), thresholds(i, 1), prob)
            metrics.append(paper_metrics(target[0].numpy(), recon.cpu().numpy()))
        rows.append((ds.meta(i), np.array(metrics)))
    files = np.array([m[0] for m, _ in rows])
    values = np.stack([v for _, v in rows])  # slices x conditions x (ssim, psnr, nmse)
    name = args.name or f'{Path(args.run).name}_ceiling'
    args.out.mkdir(parents=True, exist_ok=True)
    arrays = {f'{metric}_{cond}': values[:, c, m] for c, cond in enumerate(conditions)
              for m, metric in enumerate(('ssim', 'psnr', 'nmse'))}
    np.savez_compressed(args.out / f'{name}.npz', files=files, slices=np.array([m[0][1] for m in rows]),
                        angles=np.array([m[0][2] for m in rows]), **arrays)
    summary = {'run': str(args.run), 'epoch': state['epoch'], 'slices': len(rows)}
    for m, metric in enumerate(('ssim', 'psnr')):
        scale = 100 if metric == 'ssim' else 1
        summary[metric] = {cond: scale * float(values[:, c, m].mean()) for c, cond in enumerate(conditions)}
        for a, b in (('aligned', 'fixed'), ('aligned', 'anti'), ('anti', 'fixed')):
            ia, ib = list(conditions).index(a), list(conditions).index(b)
            summary[metric][f'{a}-{b}'] = scale * float((values[:, ia, m] - values[:, ib, m]).mean())
    (args.out / f'{name}.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


def zscore(x):
    v = x[OMEGA]
    return (x - v.mean()) / (v.std() + 1e-12)


def probe(args):
    model, state = load(args.run, args.checkpoint, args.device)
    steps = 1 if isinstance(model, LOUPE) else model.num_step
    upright = dataset(args, 0.0)
    turned_sets = {a: dataset(args, a) for a in ANGLES}
    idx = list(select(upright, args.limit))
    num = {sign: np.zeros((len(idx), len(ANGLES), steps)) for sign in ('aligned', 'anti')}
    den = {sign: np.zeros_like(num['aligned']) for sign in num}
    turn_thresholds = args.thresholds == 'turned'
    for n, i in enumerate(idx):
        kspace, _, _ = upright[i]
        _, _, dens = rollout(model, kspace[None].to(args.device), thresholds(i, steps))
        p = [centred(d.cpu().numpy()) for d in dens]
        for a, angle in enumerate(ANGLES):
            kspace_t, _, _ = turned_sets[angle][i]
            u = thresholds(i, steps, angle if turn_thresholds else 0.0)
            _, _, dens_t = rollout(model, kspace_t[None].to(args.device), u)
            for t in range(steps):
                zp = zscore(p[t])
                change = (zscore(centred(dens_t[t].cpu().numpy())) - zp)[OMEGA]
                for sign, s in (('aligned', 1), ('anti', -1)):
                    rp = ndimage.rotate(p[t], s * angle, reshape=False, order=1, mode='nearest')
                    d = (zscore(rp) - zp)[OMEGA]
                    num[sign][n, a, t] = float((change * d).sum())
                    den[sign][n, a, t] = float((d * d).sum())
    files = np.array([upright.meta(i)[0] for i in idx])
    name = args.name or f'{Path(args.run).name}_probe'
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f'{name}.npz', files=files, slices=np.array([upright.meta(i)[1] for i in idx]),
                        angles=np.array(ANGLES), numerator=num['aligned'], denominator=den['aligned'],
                        numerator_anti=num['anti'], denominator_anti=den['anti'])
    w = {sign: num[sign].sum(axis=(0, 1)) / den[sign].sum(axis=(0, 1)) for sign in num}
    summary = {'run': str(args.run), 'epoch': state['epoch'], 'slices': len(idx), 'thresholds': args.thresholds,
               'w_per_step': w['aligned'].tolist(), 'w_final': float(w['aligned'][-1]),
               'w_anti_per_step': w['anti'].tolist(), 'w_anti_final': float(w['anti'][-1])}
    (args.out / f'{name}.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('score', 'ceiling', 'probe'):
        s = sub.add_parser(name)
        s.add_argument('--run', type=Path, required=True)
        s.add_argument('--data-root', required=True)
        s.add_argument('--out', type=Path, required=True)
        s.add_argument('--name', default=None)
        s.add_argument('--split', default='test')
        s.add_argument('--checkpoint', default='best_model.pt')
        s.add_argument('--limit', type=int, default=None, help='first N slices (smoke tests)')
        s.add_argument('--device', default='cuda')
        if name == 'score':
            s.add_argument('--angles', default='paper', help="'paper' or a fixed angle in degrees (0 = upright)")
        if name == 'probe':
            s.add_argument('--thresholds', choices=('turned', 'fixed'), default='turned',
                           help='turned: the frozen probe; fixed: the same unturned draw thresholds upright and '
                                'turned, so a data-blind sampler scores w = 0 (stated addition, 2026-12-22)')
    args = p.parse_args()
    {'score': score, 'ceiling': ceiling, 'probe': probe}[args.command](args)


if __name__ == '__main__':
    main()
