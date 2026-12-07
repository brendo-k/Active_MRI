"""Train the knee PD fluid network (activemri.physics.knee_tissue_maps.FluidNet) on PD/PDFS pairs.

Pairs are the manifest's patients with both a PD and a PDFS volume, the same slice count, and both prepared
(build_knee_tissue_maps.py prepare). Train pairs come from the train split, val pairs from val; test is never read.
Input: the N4-corrected PD slice. Label: the PDFS FAST fluid fraction, skin-connected regions removed
(`without_skin_connected`), moved onto PD by the pair's median shift; slices that do not line up are left out
(`aligned_label`); pairs whose PDFS fails the quality checks are left out. Loss: per-pixel BCE inside the body,
against the best of the label's shifts within --shift-tolerance px per slice (the residual misregistration is 1-2 px;
a per-pixel loss on misregistered labels is minimised by a blurred map, which understates the option B cost), plus
the error in the slice's total fluid fraction (what drives the simulation), plus --dice-weight x soft Dice loss
(BCE with the total-fraction term is met by a calibrated ~0.5 map inside fluid, which halves the reweighted fluid
signal; Dice rewards committing to fluid). Val reports per volume the predicted vs
label fluid fraction of the body; scripts/preprocess/eval_knee_fluid_net.py scores the maps spatially and by physics.

.venv/bin/python scripts/preprocess/train_knee_fluid_net.py --gpu 0 --epochs 60 --out <dir>/fluid_net.pt
"""
import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import _path  # noqa: F401
from activemri.physics import knee_tissue_maps as knee

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / 'configs/datasets/fastmri_local_v1/manifest.csv'


def manifest_pairs(manifest=MANIFEST):
    """{split: [(PD file, PDFS file)]} of the patients scanned with both, test excluded."""
    by_patient = collections.defaultdict(dict)
    for row in csv.DictReader(open(manifest)):
        if row['cls'] == 'knee' and row['split'] != 'test':
            by_patient[row['patient_id']][row['acquisition']] = row
    pairs = collections.defaultdict(list)
    for scans in by_patient.values():
        if {'CORPD_FBK', 'CORPDFS_FBK'} <= set(scans):
            pd, pdfs = scans['CORPD_FBK'], scans['CORPDFS_FBK']
            pairs[pd['split'] if pd['split'] == pdfs['split'] else 'train'].append((pd['file'], pdfs['file']))
    return dict(pairs)


def load_pair(prepared_dir, pd_file, pdfs_file):
    """(PD input [S, H, W], label [S, H, W], body [S, H, W], kept slices, alignment summary), or None if a volume is
    missing, the slice counts differ, or the PDFS fraction fails the quality checks (`knee.quality_flags`, e.g.
    failed fat suppression lighting up the subcutaneous rim)."""
    paths = [Path(prepared_dir) / f'{Path(name).stem}.npz' for name in (pd_file, pdfs_file)]
    if not all(path.exists() for path in paths):
        return None
    with np.load(paths[0]) as pd, np.load(paths[1]) as pdfs:
        if len(pd['n4']) != len(pdfs['n4']):
            return None
        pd_n4, pdfs_n4 = pd['n4'].astype(np.float32), pdfs['n4'].astype(np.float32)
        body = pd['body'].astype(bool)
        pdfs_body = pdfs['body'].astype(bool)
        fraction = knee.without_skin_connected(pdfs['fraction'].astype(np.float32), pdfs_body, pdfs['voxel_mm'])
    if knee.quality_flags(fraction, pdfs_body):
        return None
    label, keep, summary = knee.aligned_label(fraction, pd_n4, pdfs_n4)
    return knee.normalised_input(pd_n4, body), label * body, body, keep, summary


def stack(pairs, prepared_dir):
    inputs, labels, bodies, volumes, summaries = [], [], [], [], {}
    for pd_file, pdfs_file in pairs:
        loaded = load_pair(prepared_dir, pd_file, pdfs_file)
        if loaded is None:
            continue
        x, y, body, keep, summary = loaded
        summaries[pd_file] = {'pdfs': pdfs_file, **summary}
        inputs.append(x[keep])
        labels.append(y[keep])
        bodies.append(body[keep])
        volumes += [pd_file] * len(keep)
    if not inputs:
        return None
    return (torch.from_numpy(np.concatenate(inputs))[:, None], torch.from_numpy(np.concatenate(labels))[:, None],
            torch.from_numpy(np.concatenate(bodies))[:, None].float(), np.array(volumes), summaries)


def loss_terms(logits, label, body, shift_tolerance=0):
    """(BCE inside the body, each slice against its best-matching label shift, mean over slices; mean absolute error
    of each slice's total fluid fraction of the body; soft Dice loss of the batch, 1 - 2 sum(p q) / (sum p + sum q),
    inside the body)."""
    labels = knee.shifted_copies(label, shift_tolerance)
    per_shift = (F.binary_cross_entropy_with_logits(logits.expand_as(labels), labels, reduction='none') * body)
    area = body.sum(dim=(1, 2, 3)).clamp(min=1)
    bce = (per_shift.sum(dim=(2, 3, 4)) / area).min(dim=0).values.mean()
    predicted = torch.sigmoid(logits) * body
    total = ((predicted.sum(dim=(1, 2, 3)) - (label * body).sum(dim=(1, 2, 3))) / area).abs().mean()
    dice = 1 - 2 * (predicted * label).sum() / (predicted.sum() + (label * body).sum()).clamp(min=1)
    return bce, total, dice


@torch.no_grad()
def evaluate(net, data, device, shift_tolerance=0, batch=16):
    x, y, body, volumes, _ = data
    net.eval()
    predicted = torch.cat([torch.sigmoid(net(x[i:i + batch].to(device))).cpu() for i in range(0, len(x), batch)]) * body
    rows = {}
    for name in np.unique(volumes):
        index = torch.from_numpy(volumes == name)
        area = body[index].sum()
        rows[name] = {'predicted_fraction': float(predicted[index].sum() / area),
                      'label_fraction': float((y[index] * body[index]).sum() / area)}
    bce, total, dice = loss_terms(torch.logit(predicted.clamp(1e-4, 1 - 1e-4)), y, body, shift_tolerance)
    return float(bce), float(total), float(dice), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--prepared', type=Path, default=Path('/export/scratch/bkadota/seqmri_cache/knee_fluid/prepared/320x320'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--chans', type=int, default=16)
    parser.add_argument('--total-weight', type=float, default=1.0)
    parser.add_argument('--shift-tolerance', type=int, default=0, help='px; 2 in run c16_t2_s0 (no effect)')
    parser.add_argument('--dice-weight', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-wandb', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    pairs = manifest_pairs()
    train, val = stack(pairs.get('train', []), args.prepared), stack(pairs.get('val', []), args.prepared)
    if train is None:
        raise SystemExit(f'no prepared train pairs in {args.prepared}')
    print(f'train: {len(train[4])} pairs, {len(train[0])} slices; val: {len(val[4]) if val else 0} pairs, '
          f'{len(val[0]) if val else 0} slices', flush=True)
    net = knee.FluidNet(chans=args.chans).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'net': {'chans': args.chans}, 'train_pairs': train[4], 'val_pairs': val[4] if val else {}}
    run = None
    if not args.no_wandb:
        import wandb
        run = wandb.init(project='SeqMRI', name=f'knee_fluid_net_c{args.chans}_t{args.shift_tolerance}_d{args.dice_weight:g}_s{args.seed}', job_type='preprocess',
                         group='echo_train_sim', config=config)
    x, y, body = train[:3]
    for epoch in range(args.epochs):
        net.train()
        order = torch.randperm(len(x))
        sums = np.zeros(3)
        for start in range(0, len(x), args.batch):
            index = order[start:start + args.batch]
            xb, yb, bb = x[index].to(device), y[index].to(device), body[index].to(device)
            if torch.rand(()) < 0.5:
                xb, yb, bb = xb.flip(-1), yb.flip(-1), bb.flip(-1)
            xb = xb.clamp(min=0) ** torch.empty((), device=device).uniform_(0.8, 1.25)
            bce, total, dice = loss_terms(net(xb), yb, bb, args.shift_tolerance)
            optimizer.zero_grad()
            (bce + args.total_weight * total + args.dice_weight * dice).backward()
            optimizer.step()
            sums += [bce.item() * len(index), total.item() * len(index), dice.item() * len(index)]
        scheduler.step()
        log = {'epoch': epoch, 'train/bce': sums[0] / len(x), 'train/total_fraction_error': sums[1] / len(x),
               'train/dice_loss': sums[2] / len(x)}
        if val is not None:
            log['val/bce'], log['val/total_fraction_error'], log['val/dice_loss'], rows = evaluate(
                net, val, device, args.shift_tolerance)
        print(' '.join(f'{k} {v:.4f}' if isinstance(v, float) else f'{k} {v}' for k, v in log.items()), flush=True)
        if run:
            run.log(log)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.cpu().state_dict(), args.out)
    result = {**config}
    if val is not None:
        result['val_volumes'] = evaluate(net, val, 'cpu', args.shift_tolerance)[3]
        for name, row in result['val_volumes'].items():
            print(f"val {name}: fluid fraction predicted {row['predicted_fraction']:.1%}, label {row['label_fraction']:.1%}")
    args.out.with_suffix('.json').write_text(json.dumps(result, indent=1))
    print('saved', args.out)
    if run:
        run.finish()


if __name__ == '__main__':
    main()
