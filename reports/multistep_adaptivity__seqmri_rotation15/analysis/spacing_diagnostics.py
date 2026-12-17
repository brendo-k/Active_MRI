"""Why the samplers' masks are smooth, and whether anything favours well-spaced (Poisson-disc-like) samples.

Exploratory, outside the frozen proposal (user, 2026-12-10). Scores dev-half slices with each run's own val loader.

  masks     mean per-step sampling maps, an example slice, and per-map statistics: high-frequency power, lag-1
            correlation of the high-passed map (speckle), share of locations sampled with p > 0.99 / p < 0.01
  spacing   diagnostic 1. g1: pair correlation of the final mask at 1 px (4-neighbours) against its own local density
            (1 = independent draws, < 1 = neighbours avoided), by k-space radius, with a Bernoulli draw from the same
            local density as a check of the estimator. Exclusion e_i (seqmri_2d steps 2-4): the step's rescaled
            probability, over its local mean, next to already sampled points versus elsewhere (1 = no exclusion).
  gradient  diagnostic 2. The loss gradient with respect to the final mask, as the straight-through estimator passes
            it to the sampler. benefit = -dL/dm. Unsampled locations: benefit over its local mean by distance to the
            nearest sample (1, 2, 3, 4+ px). Sampled locations: by number of sampled 4-neighbours. Coil coverage: the
            mask blurred by the slice's own coil-sensitivity kernel (mean over coils of |FFT(S_c)|^2), against benefit.
  fit       diagnostic 3. Can the sampler's network represent "your density, but zero next to sampled points"? Fits
            seqmri_2d's U-Net (trained start and fresh start) and a full-resolution 6-layer CNN to that target on the
            inputs F sees, at Adam lr 1e-3 / 1e-4 / 1e-5, and reports the held-out exclusion ratio and fit.
  figure    the masks figure.
"""
import argparse
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / 'scripts'), str(REPO / 'scripts' / 'eval')]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import eval_multistep_adaptivity as ema  # noqa: E402
from activemri.utils.multistep import step_thresholds  # noqa: E402

REPORT = Path(__file__).resolve().parents[1]
OUT = REPORT / 'spacing'
DRAW_SEED = 1234
BANDS = ((0, 24), (24, 48), (48, 96), (96, 400))
RUNS = [  # (short name, run directory, runs folder key, label)
    ('F_1e4', 'F_4_s42_rot15_tF', 'runs', 'F, sampler lr 1e-4'),
    ('F_1e5', 'F_4_s42_rot15_lrs1e5', 'runs', 'F, sampler lr 1e-5'),
    ('F_1e6', 'F_4_s42_rot15_lrs1e6', 'runs', 'F, sampler lr 1e-6'),
    ('Fb_1e4', 'Fb_4_s42_rot15_tF', 'runs', 'Fb (data-blind twin), lr 1e-4'),
    ('L_1e3', 'L_1_s42_rot15_tF', 'runs', 'L (LOUPE), mask lr 1e-3'),
    ('L_1e4', 'L_1_s42_rot15_lrs1e4', 'runs', 'L, mask lr 1e-4'),
    ('L_1e5', 'L_1_s42_rot15_lrs1e5', 'runs', 'L, mask lr 1e-5'),
    ('F_routebias', 'F_4_s42_routebias_tF', 'lr_bias', 'F + per-step pixel maps (upright)'),
    ('Fb_routebias', 'Fb_4_s42_routebias_tF', 'lr_bias', 'Fb + per-step pixel maps (upright)'),
]
CROSS = torch.tensor([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('masks', 'spacing', 'gradient', 'fit', 'figure'))
    parser.add_argument('--runs-dir', type=Path, default=Path('/export/scratch/bkadota/seqmri_rotation15_sync/runs'))
    parser.add_argument('--lr-bias-runs-dir', type=Path, default=Path('/export/scratch/bkadota/lrb_r8_sync/runs'))
    parser.add_argument('--data-root', action='append', default=[], metavar='SOURCE=DIR')
    parser.add_argument('--train-tier', default='S', help='train tier to load (the val set does not depend on it)')
    parser.add_argument('--runs', nargs='*', default=None)
    parser.add_argument('--slices', type=int, default=96, help='evenly spaced dev slices')
    parser.add_argument('--chunk', type=int, default=4)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--fit-run', default='F_1e5')
    parser.add_argument('--fit-steps', type=int, default=1500)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path, default=OUT)
    return parser.parse_args()


# ---------------------------------------------------------------- helpers

def neighbours(mask):
    """Number of 4-neighbours of each location that are set, [B, 1, H, W]."""
    return F.conv2d(mask, CROSS.to(mask)[None, None], padding=1)


def blur(x, region, sigma=3.0):
    """Mean of x over `region` in a Gaussian window, [B, 1, H, W] (0 where the window holds none of the region)."""
    radius = int(3 * sigma)
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    g = torch.exp(-t ** 2 / (2 * sigma ** 2))
    g = g / g.sum()

    def smooth(v):
        v = F.conv2d(v, g.view(1, 1, 1, -1), padding=(0, radius))
        return F.conv2d(v, g.view(1, 1, -1, 1), padding=(radius, 0))
    return smooth(x * region) / smooth(region).clamp(min=1e-6)


def radius_map(shape, device):
    h, w = shape
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    return ((yy - h // 2).float() ** 2 + (xx - w // 2).float() ** 2).sqrt()[None, None]


def manhattan_distance(mask, region, cap=4):
    """Distance (4-connected steps, capped at `cap`) from each location to the nearest set location of `mask`."""
    distance = torch.full_like(mask, float(cap))
    reached = mask.clone()
    for d in range(1, cap):
        grown = (neighbours(reached) > 0).float().clamp(max=1) * (1 - reached)
        distance = torch.where(grown > 0, torch.full_like(distance, float(d)), distance)
        reached = (reached + grown).clamp(max=1)
    return torch.where(mask > 0, torch.zeros_like(distance), distance) * region


def high_frequency_share(p, region):
    """Share of the map's power (inside `region`, mean removed) above 1/8 cycles per pixel."""
    x = (p - (p * region).sum((-2, -1), keepdim=True) / region.sum((-2, -1), keepdim=True).clamp(min=1)) * region
    power = torch.fft.fftshift(torch.fft.fft2(x).abs() ** 2, dim=(-2, -1))
    h, w = x.shape[-2:]
    fy = torch.fft.fftshift(torch.fft.fftfreq(h, device=x.device))
    fx = torch.fft.fftshift(torch.fft.fftfreq(w, device=x.device))
    high = ((fy[:, None] ** 2 + fx[None] ** 2).sqrt() > 1 / 8).float()
    return ((power * high).flatten(1).sum(1) / power.flatten(1).sum(1).clamp(min=1e-20))


def lag1_correlation(p, region):
    """(horizontal, vertical) lag-1 correlation of the high-passed map p - blur(p) inside `region`, [B] each.
    Negative = checkerboard-like speckle; ~0 = smooth or white."""
    hp = (p - blur(p, region, 2.0)) * region
    out = []
    for dim in (-1, -2):
        a, b = hp, torch.roll(hp, 1, dims=dim)
        both = region * torch.roll(region, 1, dims=dim)
        num = (a * b * both).flatten(1).sum(1)
        den = ((a ** 2 * both).flatten(1).sum(1) * (b ** 2 * both).flatten(1).sum(1)).sqrt().clamp(min=1e-20)
        out.append(num / den)
    return out


def data_namespace(args):
    return SimpleNamespace(workers=args.workers, val_half='dev', data_root=args.data_root, chunk=args.chunk,
                           rotation_max_deg=None, rotation_angle=None)


def batches(run, args):
    """Yield (model, options, labelled batch) over the evenly spaced dev slices of the run's own val set."""
    model, checkpoint = ema.load_run(run, 'last_model.pt', args.device)
    options = checkpoint['options']
    dataset, collate = ema.val_data(run, data_namespace(args))
    indices = np.unique(np.linspace(0, len(dataset) - 1, min(args.slices, len(dataset))).astype(int))
    start = 0
    for batch in ema.loader(dataset, indices, collate, args):
        chunk = indices[start:start + len(batch['fname'])]
        start += len(chunk)
        yield model, options, ema.labelled(batch, options, args.device), chunk, batch


def trajectory(model, part, chunk, args):
    thresholds = step_thresholds(DRAW_SEED, chunk, model.num_step, model.shape, args.device)
    masks, details = model.sample_trajectory(part['kspace'], part['labels'], thresholds)
    centre, valid = (m.float() for m in model._initial_masks(part['kspace']))
    return masks, details, centre, valid


def folders(args):
    return {'runs': args.runs_dir, 'lr_bias': args.lr_bias_runs_dir}


def selected(args):
    for short, name, key, label in RUNS:
        if args.runs and short not in args.runs:
            continue
        run = folders(args)[key] / name
        if not (run / 'last_model.pt').exists():
            print(f'skip {short}: {run} has no last_model.pt')
            continue
        yield short, run, label


def band_masks(shape, device):
    r = radius_map(shape, device)
    return [((r >= lo) & (r < hi)).float() for lo, hi in BANDS]


# ---------------------------------------------------------------- masks + spacing

@torch.no_grad()
def masks_and_spacing(args, command):
    args.out.mkdir(parents=True, exist_ok=True)
    results = json.loads((args.out / f'{command}.json').read_text()) if (args.out / f'{command}.json').exists() else {}
    for short, run, label in selected(args):
        acc = {}
        mean_maps, example, count = None, None, 0
        generator = torch.Generator(device=args.device).manual_seed(0)
        for model, options, part, chunk, batch in batches(run, args):
            masks, details, centre, valid = trajectory(model, part, chunk, args)
            region = valid * (1 - centre)
            bands = band_masks(model.shape, args.device)
            rescaled = torch.stack([d['rescaled'].float() for d in details])          # [K, B, 1, H, W]
            unscaled = torch.stack([d['unscaled'].float() for d in details])
            final = masks[-1].float()
            if mean_maps is None:
                mean_maps = torch.zeros_like(rescaled[:, 0])
            mean_maps += rescaled.sum(1)
            count += len(chunk)
            if example is None:
                example = {'unscaled': unscaled[:, 0, 0].cpu().numpy(), 'final': final[0, 0].cpu().numpy(),
                           'steps': torch.stack([m[0, 0].float() for m in masks]).cpu().numpy(),
                           'region': region[0, 0].cpu().numpy(), 'volume': str(batch['fname'][0])}
                if getattr(model.sampler.mask_net, 'step_bias', None) is not None:
                    example['step_bias'] = model.sampler.mask_net.step_bias.detach()[:, 0].float().cpu().numpy()

            def add(key, value):
                acc.setdefault(key, []).append(value.detach().float().cpu())

            for i in range(rescaled.shape[0]):
                p = rescaled[i]
                add(f'hf_step{i + 1}', high_frequency_share(unscaled[i], region * (1 - (masks[i - 1] if i else centre))))
                h, v = lag1_correlation(unscaled[i], region * (1 - (masks[i - 1].float() if i else centre)))
                add(f'lag1_h_step{i + 1}', h)
                add(f'lag1_v_step{i + 1}', v)
                available = region * (1 - (masks[i - 1].float() if i else centre))
                add(f'p_above_0.99_step{i + 1}', ((p > 0.99).float() * available).flatten(1).sum(1)
                    / available.flatten(1).sum(1))
                add(f'p_below_0.01_step{i + 1}', ((p < 0.01).float() * available).flatten(1).sum(1)
                    / available.flatten(1).sum(1))
                if i >= 1:
                    earlier = masks[i - 1].float()
                    adjacent = (neighbours(earlier) > 0).float() * available
                    elsewhere = (1 - adjacent) * available
                    relative = p / blur(p, available).clamp(min=1e-6)
                    e = ((relative * adjacent).flatten(1).sum(1) / adjacent.flatten(1).sum(1).clamp(min=1)) / \
                        ((relative * elsewhere).flatten(1).sum(1) / elsewhere.flatten(1).sum(1).clamp(min=1))
                    add(f'exclusion_step{i + 1}', e)
                new = (masks[i].float() - (masks[i - 1].float() if i else centre)).clamp(min=0) * region
                add(f'g1_new_step{i + 1}', pair_correlation(new, region))
            density = blur(final, region)
            white = (torch.rand(final.shape, generator=generator, device=args.device) < density).float() * region
            for name, m in (('final', final * region), ('white_check', white)):
                for (lo, hi), band in zip(BANDS, bands):
                    add(f'g1_{name}_r{lo}-{hi}', pair_correlation(m, region * band))
                add(f'g1_{name}_all', pair_correlation(m, region))
        summary = {key: float(torch.cat(v).nanmean()) for key, v in acc.items()}
        summary['label'] = label
        results[short] = summary
        np.savez(args.out / f'maps_{short}.npz', mean=(mean_maps / count).cpu().numpy(),
                 **{k: v for k, v in example.items() if k != 'volume'})
        print(short, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()}))
        del model
        torch.cuda.empty_cache()
    (args.out / f'{command}.json').write_text(json.dumps(results, indent=2) + '\n')


def pair_correlation(mask, region):
    """g at 1 px, [B]: sampled 4-neighbour pairs over those expected from the mask's own local density."""
    density = blur(mask, region)
    num = (mask * neighbours(mask * region) * region).flatten(1).sum(1)
    den = (mask * neighbours(density * region) * region).flatten(1).sum(1)
    return num / den.clamp(min=1e-6)


# ---------------------------------------------------------------- gradient

def coil_kernel(maps, size=9):
    """[B, 1, size, size] mean over coils of |FFT(S_c)|^2, centred, peak 1, centre tap zeroed."""
    spectrum = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(maps, dim=(-2, -1))), dim=(-2, -1)).abs() ** 2
    k = spectrum.mean(1, keepdim=True)
    h, w = k.shape[-2:]
    r = size // 2
    k = k[..., h // 2 - r:h // 2 + r + 1, w // 2 - r:w // 2 + r + 1]
    k = k / k.flatten(1).amax(1).view(-1, 1, 1, 1)
    k[..., r, r] = 0
    return k


def gradient(args):
    args.out.mkdir(parents=True, exist_ok=True)
    results = json.loads((args.out / 'gradient.json').read_text()) if (args.out / 'gradient.json').exists() else {}
    for short, run, label in selected(args):
        acc = {}
        for model, options, part, chunk, batch in batches(run, args):
            with torch.no_grad():
                masks, details, centre, valid = trajectory(model, part, chunk, args)
                maps = model.sense_maps_for(part['kspace'])[0]
            region = valid * (1 - centre)
            final = masks[-1].float().detach()
            m = final.clone().requires_grad_(True)
            with torch.enable_grad():
                output = model.reconstruct_from_mask(part['kspace'], m, maps, part['labels'])
                loss = (output.float() - part['target'].float()).abs().mean()
                (grad,) = torch.autograd.grad(loss, m)
            benefit = (-grad).float()
            unsampled = region * (1 - final)
            sampled = region * final
            with torch.no_grad():
                bands = band_masks(model.shape, args.device)
                rel_u, rel_s = band_z(benefit, unsampled, bands), band_z(benefit, sampled, bands)
                distance = manhattan_distance(final, region)
                for d in (1, 2, 3, 4):
                    sel = unsampled * (distance == d).float()
                    acc.setdefault(f'unsampled_d{d}', []).append(
                        ((rel_u * sel).flatten(1).sum(1) / sel.flatten(1).sum(1).clamp(min=1)).cpu())
                    acc.setdefault(f'unsampled_d{d}_share', []).append(
                        (sel.flatten(1).sum(1) / unsampled.flatten(1).sum(1)).cpu())
                n = neighbours(final)
                for k in (0, 1, 2):
                    sel = sampled * ((n == k) if k < 2 else (n >= 2)).float()
                    acc.setdefault(f'sampled_n{k}{"+" if k == 2 else ""}', []).append(
                        ((rel_s * sel).flatten(1).sum(1) / sel.flatten(1).sum(1).clamp(min=1)).cpu())
                kernel = coil_kernel(maps)
                coverage = F.conv2d(final.transpose(0, 1), kernel, padding=kernel.shape[-1] // 2,
                                    groups=final.shape[0]).transpose(0, 1)
                cov_rel = coverage - blur(coverage, unsampled, 4.0)
                ben_rel = benefit - blur(benefit, unsampled, 4.0)
                acc.setdefault('coverage_corr', []).append(weighted_corr(cov_rel, ben_rel, unsampled).cpu())
                acc.setdefault('kernel_neighbour_weight', []).append(
                    kernel[..., kernel.shape[-1] // 2, kernel.shape[-1] // 2 + 1].flatten().cpu())
        summary = {key: float(torch.cat(v).nanmean()) for key, v in acc.items()}
        summary['label'] = label
        results[short] = summary
        print(short, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()}))
        del model
        torch.cuda.empty_cache()
    (args.out / 'gradient.json').write_text(json.dumps(results, indent=2) + '\n')


def band_z(x, region, bands):
    """x as z-scores within each radius band of `region` (per slice), 0 outside it."""
    out = torch.zeros_like(x)
    for band in bands:
        w = region * band
        n = w.flatten(1).sum(1).clamp(min=1).view(-1, 1, 1, 1)
        mean = (x * w).flatten(1).sum(1).view(-1, 1, 1, 1) / n
        std = ((((x - mean) * w) ** 2).flatten(1).sum(1).view(-1, 1, 1, 1) / n).sqrt().clamp(min=1e-20)
        out = out + (x - mean) / std * w
    return out


def weighted_corr(a, b, w):
    def centred(x):
        return x - (x * w).flatten(1).sum(1).view(-1, 1, 1, 1) / w.flatten(1).sum(1).view(-1, 1, 1, 1)
    a, b = centred(a) * w, centred(b) * w
    return (a * b).flatten(1).sum(1) / ((a ** 2).flatten(1).sum(1) * (b ** 2).flatten(1).sum(1)).sqrt().clamp(min=1e-20)


# ---------------------------------------------------------------- fit

class LocalCNN(nn.Module):
    """Full-resolution CNN, no pooling: 6 layers of 3x3 convolutions, 32 channels (13 px receptive field)."""

    def __init__(self, in_chans=5, chans=32, layers=6):
        super().__init__()
        blocks, ch = [], in_chans
        for _ in range(layers - 1):
            blocks += [nn.Conv2d(ch, chans, 3, padding=1), nn.InstanceNorm2d(chans), nn.ReLU()]
            ch = chans
        blocks.append(nn.Conv2d(ch, 1, 1))
        self.body = nn.Sequential(*blocks)

    def network(self, inputs):
        return self.body(inputs)


def scores_of(net, inputs):
    raw = net.network(inputs)
    s = F.softplus(raw.float())
    s = s / s.flatten(1).amax(1).view(-1, 1, 1, 1)
    return s * (1 - inputs[:, -1:])


def fit(args):
    args.out.mkdir(parents=True, exist_ok=True)
    short, name, key, label = next(r for r in RUNS if r[0] == args.fit_run)
    run = folders(args)[key] / name
    captured = []   # (inputs [B, 5, H, W], region [B, 1, H, W], step, volume names)
    with torch.no_grad():
        for model, options, part, chunk, batch in batches(run, args):
            net = model.sampler.mask_net
            original = net.inputs
            step_inputs = []
            net.inputs = lambda old_mask, context, _orig=original: step_inputs.append(_orig(old_mask, context)) or step_inputs[-1]
            masks, details, centre, valid = trajectory(model, part, chunk, args)
            net.inputs = original
            for i, x in enumerate(step_inputs):
                if i == 0:
                    continue
                captured.append((x.float().cpu(), (valid * (1 - centre)).cpu(), i, list(batch['fname'])))
    trained = copy.deepcopy(model.sampler.mask_net).float()
    trained.step_bias = None
    del model
    torch.cuda.empty_cache()
    xs = torch.cat([c[0] for c in captured])
    regions = torch.cat([c[1] for c in captured])
    volumes = sum((c[3] for c in captured), [])
    held = torch.tensor([hash(v) % 4 == 0 for v in volumes])
    print(f'{len(xs)} step inputs, {int(held.sum())} held out')
    device = args.device
    with torch.no_grad():
        targets, adjacency = [], []
        for j in range(0, len(xs), 8):
            x = xs[j:j + 8].to(device)
            s = scores_of(trained.to(device), x)
            mask = x[:, -1:]
            adjacent = (neighbours(mask) > 0).float() * (1 - mask)
            t = s * (1 - adjacent)
            targets.append((t / t.flatten(1).amax(1).view(-1, 1, 1, 1).clamp(min=1e-12)).cpu())
            adjacency.append(adjacent.cpu())
        targets, adjacency = torch.cat(targets), torch.cat(adjacency)

    def evaluate(net):
        es, r2, r2_hp = [], [], []
        with torch.no_grad():
            idx = torch.nonzero(held).flatten()
            for j in range(0, len(idx), 8):
                sel = idx[j:j + 8]
                x, t, adj, reg = (v[sel].to(device) for v in (xs, targets, adjacency, regions))
                avail = reg * (1 - x[:, -1:])
                pred = scores_of(net, x)
                relative = pred / blur(pred, avail).clamp(min=1e-6)
                a, b = adj * avail, (1 - adj) * avail
                es.append(((relative * a).flatten(1).sum(1) / a.flatten(1).sum(1).clamp(min=1))
                          / ((relative * b).flatten(1).sum(1) / b.flatten(1).sum(1).clamp(min=1)))
                r2.append(1 - ((pred - t) ** 2 * avail).flatten(1).sum(1)
                          / (((t - (t * avail).flatten(1).sum(1).view(-1, 1, 1, 1)
                               / avail.flatten(1).sum(1).view(-1, 1, 1, 1)) ** 2) * avail).flatten(1).sum(1))
                hp_t, hp_p = t - blur(t, avail, 2.0), pred - blur(pred, avail, 2.0)
                r2_hp.append(1 - ((hp_p - hp_t) ** 2 * avail).flatten(1).sum(1) / (hp_t ** 2 * avail).flatten(1).sum(1))
        return {'exclusion': float(torch.cat(es).mean()), 'r2': float(torch.cat(r2).mean()),
                'r2_highpass': float(torch.cat(r2_hp).mean())}

    variants = {'unet_trained_start': lambda: copy.deepcopy(trained)}
    torch.manual_seed(0)
    fresh = copy.deepcopy(trained)
    for module in fresh.modules():
        if isinstance(module, nn.Conv2d):
            module.reset_parameters()
    variants['unet_fresh_start'] = lambda: copy.deepcopy(fresh)
    variants['local_cnn_fresh'] = lambda: LocalCNN(in_chans=xs.shape[1])
    train_idx = torch.nonzero(~held).flatten()
    results = {'run': short, 'label': label, 'target': 'trained scores with the 4-neighbours of sampled points zeroed',
               'baseline_trained_net': evaluate(trained.to(device)), 'fits': {}}
    print('trained net on the target', results['baseline_trained_net'])
    checkpoints = {0, 100, 300, 1000, args.fit_steps}
    for vname, make in variants.items():
        for lr in (1e-3, 1e-4, 1e-5):
            torch.manual_seed(1)
            net = make().to(device).train().requires_grad_(True)
            optimizer = torch.optim.Adam(net.parameters(), lr=lr)
            curve = {}
            for step in range(args.fit_steps + 1):
                if step in checkpoints:
                    net.eval()
                    curve[step] = evaluate(net)
                    net.train()
                if step == args.fit_steps:
                    break
                sel = train_idx[torch.randint(len(train_idx), (8,))]
                x, t, reg = (v[sel].to(device) for v in (xs, targets, regions))
                avail = reg * (1 - x[:, -1:])
                loss = ((scores_of(net, x) - t) ** 2 * avail).sum() / avail.sum()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            results['fits'][f'{vname}@{lr:g}'] = curve
            print(vname, lr, {s: {k: round(v, 3) for k, v in c.items()} for s, c in curve.items()})
    (args.out / 'fit.json').write_text(json.dumps(results, indent=2) + '\n')


# ---------------------------------------------------------------- figure

def figure(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    stats = json.loads((args.out / 'masks.json').read_text())
    shorts = [r[0] for r in RUNS if (args.out / f'maps_{r[0]}.npz').exists()]
    crop = (slice(130, 190), slice(130, 190))
    fig, axes = plt.subplots(len(shorts), 5, figsize=(17, 3.4 * len(shorts)))
    for row, short in zip(np.atleast_2d(axes), shorts):
        z = np.load(args.out / f'maps_{short}.npz')
        label = stats[short]['label']
        steps = z['unscaled'].shape[0]
        region = z['region']
        mean = z['mean'].sum(0)[0]
        row[0].imshow(mean, cmap='magma', vmin=0, vmax=np.percentile(mean[region > 0], 99.5))
        row[0].set_title(f'{short}: {label}\nmean expected sampling, all steps', fontsize=8)
        first = z['unscaled'][0] * region
        row[1].imshow(first, cmap='magma')
        row[1].set_title(f'example slice, step 1 score\nHF share {stats[short]["hf_step1"]:.3f}, '
                         f'lag-1 {stats[short]["lag1_h_step1"]:+.2f}/{stats[short]["lag1_v_step1"]:+.2f}', fontsize=8)
        last = z['unscaled'][-1] * region
        row[2].imshow(last, cmap='magma')
        key = f'hf_step{steps}'
        row[2].set_title(f'step {steps} score' + (f'\nHF share {stats[short][key]:.3f}' if steps > 1 else ''), fontsize=8)
        colour = np.zeros((*z['final'].shape, 3))
        palette = [(0.6, 0.6, 0.6), (0.9, 0.4, 0.1), (0.2, 0.6, 0.9), (0.3, 0.8, 0.3), (0.9, 0.8, 0.2)]
        previous = np.zeros_like(z['final'])
        for i, m in enumerate(z['steps']):
            new = (m - previous) > 0
            colour[new] = palette[(i + 1) % len(palette)]
            previous = m
        colour[(z['steps'][0] > 0) & (z['final'] > 0) & (colour.sum(-1) == 0)] = palette[0]
        row[3].imshow(colour[crop])
        g = stats[short].get('g1_final_all', float('nan'))
        row[3].set_title(f'final mask, 60x60 crop around DC (colour = step)\ng1 {g:.2f} (1 = independent)', fontsize=8)
        if 'step_bias' in z.files:
            row[4].imshow(z['step_bias'][-1], cmap='RdBu_r')
            row[4].set_title('learned pixel map, last step', fontsize=8)
        else:
            row[4].imshow(z['final'], cmap='gray')
            row[4].set_title('final mask, full grid', fontsize=8)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    path = REPORT / 'figures' / 'spacing_masks.png'
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    print(path)


def main():
    args = parse_args()
    if not args.data_root:
        args.data_root = ['hpc=/export/scratch/bkadota/fastmri_raw/{anatomy}']
    run_config = ema.datasets_config

    def local_config(run, namespace):
        cfg = run_config(run, namespace)
        if args.train_tier:
            cfg.datasets.train_tier = args.train_tier
        return cfg

    ema.datasets_config = local_config
    if args.command in ('masks', 'spacing'):
        masks_and_spacing(args, 'masks')
    elif args.command == 'gradient':
        gradient(args)
    elif args.command == 'fit':
        fit(args)
    else:
        figure(args)


if __name__ == '__main__':
    main()
