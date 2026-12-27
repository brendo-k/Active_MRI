"""Post-hoc, no training: is T2_follow_s42 behind because of its patterns or because of its reconstruction network?

Both finished networks (T2_range_s42, T2_follow_s42) reconstruct both runs' masks at all 16 budgets, on every slice of the predictor
scans whose raw data the lab server holds (11 of 200). Scored as score_budget_ladder.py does; a network with its own masks has to
reproduce its stored ladder. Writes
  results/swap_masks.csv  PSNR minus the control's (its network with its own masks), dB, with a 95% bootstrap interval over the scans
  results/masks.npz       both runs' masks at every budget (the same for every one of these scans, checked), centre included

    CUDA_VISIBLE_DEVICES=1 python reports/adaptivity_levers__pattern_follows_budget/analysis/swap_masks.py --work <scratch folder>
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / 'scripts' / 'eval'), str(REPO)]

import score_budget_ladder as ladder  # noqa: E402
from activemri.training.builders import build_dataloaders  # noqa: E402
from activemri.utils.multistep import masked_slice_metrics  # noqa: E402
from eval_multistep_adaptivity import datasets_config, labelled, load_run, loader  # noqa: E402

DATA = Path('/export/scratch/bkadota/adaptivity_levers__pattern_follows_budget')
RUNS = {'T2_range': Path('~/data/seqmri_checkpoints/adaptivity_levers__skyra_t2_first_look_budget/T2_range_s42').expanduser(),
        'T2_follow': DATA / 'runs' / 'T2_follow_s42'}
LADDERS = {'T2_range': DATA / 't2_plan_4738379' / 'ladders' / 'T2_range_s42__val.npz', 'T2_follow': DATA / 'ladders' / 'T2_follow_s42__val.npz'}
LOCAL_BRAIN = Path('/export/scratch/bkadota/fastmri_raw/brain')
BUDGETS_PCT = 100 * np.array(ladder.BUDGETS)
RESULTS = Path(__file__).resolve().parents[1] / 'results'


def local_dataset(work):
    """(dataset, collate function) of the predictor scans that are on this machine."""
    cfg = datasets_config(RUNS['T2_range'], argparse.Namespace(workers=4, val_half='all', data_root=[f'hpc={LOCAL_BRAIN.parent}/{{anatomy}}']))
    with open(REPO / cfg.datasets.manifest) as file:
        rows = [row for row in csv.DictReader(file) if row['split'] in ('train', 'val') and (LOCAL_BRAIN / row['hpc_relpath']).exists()]
    manifest = work / 'local_manifest.csv'
    with open(manifest, 'w', newline='') as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    cfg.datasets.manifest = str(manifest)
    cfg.datasets.val_split = 'val'
    cfg.datasets.val_limit_volumes = None
    val = build_dataloaders(cfg)[1]
    return val.dataset, val.collate_fn


@torch.no_grad()
def swapped_scores(work, device):
    """One row per slice, budget, network and set of masks."""
    loaded = {name: load_run(run, 'last_model.pt', device) for name, run in RUNS.items()}
    models, options = {name: model for name, (model, _) in loaded.items()}, loaded['T2_range'][1]['options']
    dataset, collate = local_dataset(work)
    rows, done, first = [], 0, None
    for batch in loader(dataset, list(range(len(dataset))), collate, argparse.Namespace(chunk=8, workers=4)):
        part = labelled(batch, options, device)
        indices = list(range(done, done + len(part['kspace'])))
        masks = {name: ladder.nested_masks(model, part, indices) for name, model in models.items()}
        drawn = {name: torch.stack(steps, 1)[:, :, 0].bool() for name, steps in masks.items()}
        first = first or {name: steps[0] for name, steps in drawn.items()}
        if any((steps != first[name]).any() for name, steps in drawn.items()):
            raise RuntimeError('the masks differ between slices')
        for network, model in models.items():
            slices = ladder.SliceBatch(model, part)
            for drawn_by, steps in masks.items():
                for budget, mask in zip(BUDGETS_PCT, steps):
                    scores = masked_slice_metrics(slices.output(slices.reconstruct(mask)), part['target'], part['metric_mask'])
                    rows += [{'volume': Path(volume).name, 'slice_id': int(batch['slice_id'][i]), 'network': network, 'masks': drawn_by,
                              'budget_pct': budget, 'psnr': float(scores['psnr'][i])} for i, volume in enumerate(batch['fname'])]
        done += len(indices)
        print(done, 'of', len(dataset), 'slices', flush=True)
    RESULTS.mkdir(exist_ok=True)
    np.savez_compressed(RESULTS / 'masks.npz', budgets_pct=BUDGETS_PCT, **{name: steps.cpu().numpy() for name, steps in first.items()})
    return pd.DataFrame(rows)


def stored_scores():
    frames = []
    for name, path in LADDERS.items():
        with np.load(path, allow_pickle=False) as file:
            volumes = [Path(volume).name for volume in file['volume']]
            frames += [pd.DataFrame({'volume': volumes, 'slice_id': file['slice_id'], 'network': name, 'budget_pct': budget,
                                     'stored': file['psnr'][:, step]}) for step, budget in enumerate(BUDGETS_PCT)]
    return pd.concat(frames)


def interval(values):
    means = np.random.default_rng(0).choice(values, (5000, len(values))).mean(1)
    return values.mean(), *np.percentile(means, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work', type=Path, required=True, help='folder for the per-slice scores and the local manifest')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    table = swapped_scores(args.work, args.device)
    table.to_csv(args.work / 'swap_masks_by_slice.csv.gz', index=False)
    own = table[table.network == table.masks].merge(stored_scores(), on=['volume', 'slice_id', 'network', 'budget_pct'])
    assert len(own) == len(table) / 2, 'some slices have no stored score'
    print('own masks minus the stored ladder, dB: mean %.4f, largest %.4f' % ((own.psnr - own.stored).mean(), (own.psnr - own.stored).abs().max()))
    scans = table.groupby(['budget_pct', 'network', 'masks', 'volume']).psnr.mean().unstack('volume')
    control = scans.xs(('T2_range', 'T2_range'), level=('network', 'masks'))
    rows = []
    for network, drawn_by in (('T2_range', 'T2_follow'), ('T2_follow', 'T2_range'), ('T2_follow', 'T2_follow')):
        for budget, values in (scans.xs((network, drawn_by), level=('network', 'masks')) - control).iterrows():
            mean, low, high = interval(values.to_numpy())
            rows.append({'network': network, 'masks': drawn_by, 'budget_pct': budget, 'minus_control_db': mean, 'low': low, 'high': high,
                         'scans': len(values)})
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / 'swap_masks.csv', index=False, float_format='%.4f')
    print(frame.pivot(index='budget_pct', columns=['network', 'masks'], values='minus_control_db').round(3).to_string())


if __name__ == '__main__':
    main()
