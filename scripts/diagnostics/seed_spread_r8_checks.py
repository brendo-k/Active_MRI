"""Validation checks on the loupe_training__seed_spread_r8 smoke runs (reports/loupe_training__seed_spread_r8/proposal.md).

    python scripts/diagnostics/seed_spread_r8_checks.py frozen --run <F run> --source <J run>
    python scripts/diagnostics/seed_spread_r8_checks.py same-draws --runs <J run> <F run>
    python scripts/diagnostics/seed_spread_r8_checks.py caipi-fraction --run <C run>
    python scripts/diagnostics/seed_spread_r8_checks.py ssim --floor 0.3 --runs <run> [<run> ...]
    python scripts/diagnostics/seed_spread_r8_checks.py run-info --commit <hash> --runs <run> [<run> ...]

- frozen: every condition slot of the F run's mask holds the J run's logits, bit for bit, after training.
- same-draws: under the scorer's seeded draws, the two runs draw identical binary masks on the first val batches (the
  scorer must give one mask the same draws whichever network is scored on it).
- caipi-fraction: the CAIPI mask samples 1/8 (within 0.01) of each slice's acquired k-space, and nothing outside it.
- ssim: mean SSIM inside the metric mask, one seeded draw, at least --floor (a bug catcher after a smoke, not a quality bar).
- run-info: each run recorded the given commit with a clean tree.

Val batches come from each run's own config, cut to --val-fraction of each val condition. Each check exits non-zero
when it fails.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

import _path  # noqa: F401
from activemri.training.builders import build_dataloaders
from activemri.training.trainer import build_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from varnet_train_speed_eval import score  # noqa: E402

MASK_KEY = 'sampler.mask_net.mask'
DRAW_SEED = 1234
CAIPI_FRACTION, CAIPI_TOLERANCE = 1 / 8, 0.01


def checkpoint(run_dir):
    return torch.load(Path(run_dir) / 'last_model.pt', map_location='cpu', weights_only=False)


def state_dict(ckpt):
    return {k.removeprefix('module.'): v for k, v in ckpt['model'].items()}


def model_from(run_dir, device):
    ckpt = checkpoint(run_dir)
    model = build_model(ckpt['options']).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    if hasattr(model, 'store_visuals'):
        model.store_visuals = False
    return model, ckpt['options']


def val_loader(run_dir, fraction):
    cfg = OmegaConf.load(Path(run_dir) / '.hydra' / 'config.yaml')
    cfg.datasets.val_limit_volumes = fraction
    return build_dataloaders(cfg)[1]


def batches(loader, count):
    for i, batch in enumerate(loader):
        if i == count:
            return
        yield batch


def labels_for(batch, options, device):
    classes = list(options.label_classes)
    return torch.tensor([classes.index(c) for c in batch[options.label_key]], device=device) if classes else None


def check_frozen(args):
    frozen, source = state_dict(checkpoint(args.run))[MASK_KEY], state_dict(checkpoint(args.source))[MASK_KEY]
    if source.shape[0] != 1:
        print(f'{args.source} holds {source.shape[0]} masks; expected one shared mask')
        return False
    same = [bool(torch.equal(frozen[i], source[0])) for i in range(frozen.shape[0])]
    print(f'{frozen.shape[0]} condition slots, bit-identical to the source: {same}')
    return frozen.shape[0] == 3 and all(same)


@torch.no_grad()
def check_same_draws(args):
    device = torch.device(args.device)
    loader = val_loader(args.runs[0], args.val_fraction)
    drawn = []
    for run in args.runs:
        model, options = model_from(run, device)
        torch.manual_seed(DRAW_SEED)
        drawn.append([model(b['target'].to(device), b['kspace'].to(device),
                            anatomy_labels=labels_for(b, options, device))['mask'].cpu()
                      for b in batches(loader, args.batches)])
    pairs = list(zip(*drawn))
    differing = [int((a != b).sum()) for a, b in pairs]
    print(f'{len(pairs)} batches, {sum(len(a) for a, _ in pairs)} slices; differing mask entries per batch: {differing}')
    return len(pairs) > 0 and not any(differing)


@torch.no_grad()
def check_caipi_fraction(args):
    device = torch.device(args.device)
    model, options = model_from(args.run, device)
    if options.sampler_type != 'caipi_2d':
        print(f'{args.run} is a {options.sampler_type} run')
        return False
    fractions, outside = [], []
    for batch in batches(val_loader(args.run, args.val_fraction), args.batches):
        kspace = batch['kspace'].to(device)
        mask = model(batch['target'].to(device), kspace, anatomy_labels=labels_for(batch, options, device))['mask']
        acquired = model._initial_masks(kspace)[1].to(mask.dtype)
        fractions.append(((mask * acquired).sum(dim=(1, 2, 3)) / acquired.sum(dim=(1, 2, 3))).cpu())
        outside.append((mask * (1 - acquired)).sum(dim=(1, 2, 3)).cpu())
    fractions, outside = torch.cat(fractions).numpy(), torch.cat(outside).numpy()
    print(f'{len(fractions)} slices: realised fraction of the acquired region {fractions.min():.4f} to '
          f'{fractions.max():.4f} (mean {fractions.mean():.4f}); samples outside it: at most {outside.max():.0f}')
    return (len(fractions) > 0 and bool(np.all(np.abs(fractions - CAIPI_FRACTION) <= CAIPI_TOLERANCE))
            and outside.max() == 0)


def check_ssim(args):
    passed = True
    for run in args.runs:
        scores = score(Path(run), val_loader(run, args.val_fraction), torch.device(args.device), [DRAW_SEED])
        ssim, psnr = float(scores['ssim'].mean()), float(scores['psnr'].mean())
        print(f'{run}: {len(scores["ssim"])} slices, SSIM {ssim:.4f}, PSNR {psnr:.2f} dB')
        passed &= ssim >= args.floor
    return passed


def check_run_info(args):
    passed = True
    for run in args.runs:
        info = json.loads((Path(run) / 'run_info.json').read_text())
        ok = info['commit'] == args.commit and not info['dirty_tracked_files']
        print(f"{run}: commit {info['commit']}, dirty {info['dirty_tracked_files']} -> {'ok' if ok else 'WRONG'}")
        passed &= ok
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--val-fraction', type=float, default=0.05, help='fraction of each val condition to load')
    parser.add_argument('--batches', type=int, default=2, help='val batches for same-draws and caipi-fraction')
    commands = parser.add_subparsers(dest='command', required=True)
    frozen = commands.add_parser('frozen')
    frozen.add_argument('--run', required=True)
    frozen.add_argument('--source', required=True)
    commands.add_parser('same-draws').add_argument('--runs', nargs=2, required=True)
    commands.add_parser('caipi-fraction').add_argument('--run', required=True)
    ssim = commands.add_parser('ssim')
    ssim.add_argument('--runs', nargs='+', required=True)
    ssim.add_argument('--floor', type=float, required=True)
    run_info = commands.add_parser('run-info')
    run_info.add_argument('--runs', nargs='+', required=True)
    run_info.add_argument('--commit', required=True)
    args = parser.parse_args()
    checks = {'frozen': check_frozen, 'same-draws': check_same_draws, 'caipi-fraction': check_caipi_fraction,
              'ssim': check_ssim, 'run-info': check_run_info}
    passed = checks[args.command](args)
    print('pass' if passed else 'FAIL')
    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main()
