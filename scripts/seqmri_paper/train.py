"""Train one arm of the SeqMRI paper replication (activemri/seqmri_paper), following cf503ae's NonRLTrainer.

    python scripts/seqmri_paper/train.py --arm F --seed 42 --rotate --data-root <esc root> --out <runs>/F_s42_rot

Arms: L = LOUPE (lr 1e-3); F = SeqMRI 4 steps (lr 5e-5); Fb = F with the sampler input replaced by a fixed random
tensor; T / An = LOUPE with its map turned by plus / minus each slice's known tilt (lr 1e-3). Adam over all parameters; lr x0.5 every 10 epochs, applied as the original's scheduler.step(epoch) after each
epoch (so the first halving takes effect from epoch 11); 50 epochs; batch 16; loss = -SSIM of the last step.
Each epoch: validate on the paper's val split (mean -SSIM over batches, as the original), keep model.pt (last) and
best_model.pt (lowest val loss). Logs to wandb and to <out>/log.jsonl.
"""
import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from activemri.seqmri_paper.data import ESCKnee  # noqa: E402
from activemri.seqmri_paper.models import LOUPE, SequentialUnet, SSIMLoss, TurnedLOUPE, ssim_loss  # noqa: E402

ARMS = {
    'L': dict(lr=1e-3),
    'T': dict(lr=1e-3, turn_sign=1),
    'An': dict(lr=1e-3, turn_sign=-1),
    'F': dict(lr=5e-5, num_step=4, fixed_input=False),
    'Fb': dict(lr=5e-5, num_step=4, fixed_input=True),
}


def build_model(arm, acceleration=8, preselect_num=16):
    if arm == 'L':
        return LOUPE(acceleration=acceleration, preselect_num=preselect_num)
    cfg = ARMS[arm]
    if 'turn_sign' in cfg:
        return TurnedLOUPE(cfg['turn_sign'], acceleration=acceleration, preselect_num=preselect_num)
    return SequentialUnet(acceleration=acceleration, preselect_num=preselect_num, num_step=cfg['num_step'],
                          fixed_input=cfg['fixed_input'])


def final_output(model, kspace):
    return model(kspace)['output'][-1]


def run_epoch(model, loader, ssim, device, optimizer=None, limit=None):
    losses, fractions = [], []
    angles = torch.as_tensor(loader.dataset.angles, dtype=torch.float32)
    for it, (kspace, target, index) in enumerate(loader):
        if limit is not None and it >= limit:
            break
        kspace, target = kspace.to(device, non_blocking=True), target.to(device, non_blocking=True)
        with torch.set_grad_enabled(optimizer is not None):
            out = model(kspace, angles[index].to(device)) if isinstance(model, TurnedLOUPE) else model(kspace)
            loss = ssim_loss(ssim, out['output'][-1], target)
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        losses.append(loss.item())
        fractions.append(out['mask'].float().mean().item())
    return float(np.mean(losses)), float(np.mean(fractions))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arm', choices=list(ARMS), required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--rotate', action='store_true')
    p.add_argument('--data-root', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=None, help='default: the arm lr from the paper commands')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--device', default='cuda')
    p.add_argument('--limit-train-batches', type=int, default=None, help='smoke tests')
    p.add_argument('--train-volumes', type=int, default=None, help='smoke tests')
    p.add_argument('--wandb-project', default='mask_turning_value')
    p.add_argument('--no-wandb', action='store_true')
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    lr = args.lr if args.lr is not None else ARMS[args.arm]['lr']
    norm = json.loads((Path(args.data_root) / 'summary.json').read_text())['norm']
    train = ESCKnee(args.data_root, 'train', norm, rotate=args.rotate, volumes=args.train_volumes)
    val = ESCKnee(args.data_root, 'val', norm, rotate=args.rotate)
    loader_kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, **loader_kw)

    device = torch.device(args.device)
    model = build_model(args.arm).to(device)
    ssim = SSIMLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr)

    args.out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                            cwd=Path(__file__).parent).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], capture_output=True,
                                text=True, cwd=Path(__file__).parent).stdout.strip())
    config = {**vars(args), 'out': str(args.out), 'lr': lr, 'norm': norm, 'commit': commit, 'dirty': dirty,
              'train_slices': len(train), 'val_slices': len(val)}
    (args.out / 'run_info.json').write_text(json.dumps(config, indent=1))
    run = None
    if not args.no_wandb:
        import wandb
        run = wandb.init(project=args.wandb_project, name=args.out.name, config=config, dir=str(args.out))
    print(json.dumps(config), flush=True)

    best = np.inf
    log = (args.out / 'log.jsonl').open('a')
    for epoch in range(args.epochs):
        t0 = time.perf_counter()
        model.train()
        train_loss, train_frac = run_epoch(model, train_loader, ssim, device, optimizer, args.limit_train_batches)
        for group in optimizer.param_groups:
            group['lr'] = lr * 0.5 ** (epoch // 10)
        model.eval()
        val_loss, val_frac = run_epoch(model, val_loader, ssim, device)
        is_best = val_loss < best
        best = min(best, val_loss)
        state = {'epoch': epoch, 'arm': args.arm, 'model': model.state_dict(), 'val_loss': val_loss,
                 'best_val_loss': best, 'config': config}
        torch.save(state, args.out / 'model.pt')
        if is_best:
            torch.save(state, args.out / 'best_model.pt')
        row = {'epoch': epoch + 1, 'train_loss': train_loss, 'val_loss': val_loss, 'val_ssim': -val_loss,
               'train_mask_fraction': train_frac, 'val_mask_fraction': val_frac,
               'lr_next': optimizer.param_groups[0]['lr'], 'epoch_seconds': time.perf_counter() - t0,
               'best': is_best}
        log.write(json.dumps(row) + '\n')
        log.flush()
        print(f"Epoch = [{epoch + 1:3d}/{args.epochs}] TrainLoss = {train_loss:.4f} ValLoss = {val_loss:.4f} "
              f"Frac = {val_frac:.4f} Time = {row['epoch_seconds']:.0f}s{' best' if is_best else ''}", flush=True)
        if run is not None:
            run.log(row)
    if run is not None:
        run.finish()


if __name__ == '__main__':
    main()
