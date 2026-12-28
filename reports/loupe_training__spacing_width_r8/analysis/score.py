"""Score networks trained with the greedy draw on all local v1 val volumes, once with each kernel width.

Runs on CoreHPC at the end of every training job (train.sbatch). A network keeps its learned density and its VarNet; only the
width of the kernel that spaces the samples changes. Per slice, inside the trainer's apodized metric mask and with the metric
code of the reused arms (reports/sense_mask__support_spacing_joint_r8/analysis/score.py): PSNR with the slice's target max as peak
(dB), SSIM and NMSE. Per slice, without the preselected centre, as in that report's mask_stats.py and in
reports/sense_mask__greedy_blue_noise_joint_r8/analysis/density_follow.py:
  touching     share of samples with another sample directly above, below, left or right
  low_density  share of samples where the learned density is under 0.05
  follow       correlation between the learned density and the mask over the acquired locations

    python reports/loupe_training__spacing_width_r8/analysis/score.py --networks <run folder> [<run folder> ...] \
        --data-of <run folder whose data settings to use> --kernels <folder of width_1.0px.npz and width_1.5px.npz> --out <folder>
"""
import argparse
import importlib.util
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

PARENT_SCORER = Path(__file__).resolve().parents[2] / 'sense_mask__support_spacing_joint_r8' / 'analysis' / 'score.py'
WIDTHS = ('1.0px', '1.5px')
LOW_DENSITY = 0.05


def load_parent():
    spec = importlib.util.spec_from_file_location('parent_score', PARENT_SCORER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.run_dir = Path  # its load_networks then takes a run folder
    return module


parent = load_parent()


def val_loader(run, num_workers):
    cfg = OmegaConf.load(Path(run) / '.hydra' / 'config.yaml')
    cfg.datasets.val_limit_volumes = 1.0
    cfg.datasets.num_workers = num_workers
    return parent.build_dataloaders(cfg)[1]


def load_kernels(folder):
    return {width: parent.SpacingKernels(Path(folder) / f'width_{width}.npz') for width in WIDTHS}


def neighbours(mask):
    padded = torch.nn.functional.pad(mask, (1, 1, 1, 1))
    return padded[..., :-2, 1:-1] + padded[..., 2:, 1:-1] + padded[..., 1:-1, :-2] + padded[..., 1:-1, 2:]


def mask_statistics(proposal):
    centre, mask, density = proposal['old_mask'].bool(), proposal['mask'], proposal['rescaled']
    taken = mask.masked_fill(centre, 0)
    free = (~centre & (proposal['valid_mask'] > 0)).expand_as(mask)
    share = lambda where: (taken * where).sum((1, 2, 3)) / taken.sum((1, 2, 3))
    follow = [torch.corrcoef(torch.stack([density[i][free[i]], mask[i][free[i]]]).double())[0, 1] for i in range(len(mask))]
    return {'touching': share(neighbours(mask) > 0), 'low_density': share(density < LOW_DENSITY), 'follow': torch.stack(follow)}


def image_scores(output, target, region):
    peak = target.amax((1, 2, 3))
    error = ((output - target).pow(2) * region).sum((1, 2, 3))
    return {'psnr': 10 * torch.log10(peak ** 2 / (error / region.sum((1, 2, 3)))), 'ssim': parent.masked_ssim(output, target, region),
            'nmse': error / (target.pow(2) * region).sum((1, 2, 3))}


@torch.no_grad()
def score_batch(network, model, kernels, batch, device):
    kspace, target = batch['kspace'].to(device), batch['target'].to(device)
    target = target if target.dim() == 4 else target.unsqueeze(1)
    region = parent.metric_mask_from_real_kspace(kspace, list(batch['anatomy'])).float()
    old_mask, valid = model._initial_masks(kspace)
    whole_budget = (model.mask_budget(old_mask, valid).round() + old_mask.sum((1, 2, 3))).long()
    rows = []
    for width, file in kernels.items():
        windows = file.batch(batch['fname'], batch['slice_id'])
        pred = model(target, kspace, spacing_kernels=windows)
        proposal = model.propose_mask(kspace, spacing_kernels=windows)
        samples = pred['mask'].sum((1, 2, 3)).long()
        if (samples != whole_budget).any() or not torch.equal(pred['mask'], proposal['mask']):
            raise RuntimeError(f'{network}, {width}: {samples.tolist()} samples for budgets {whole_budget.tolist()}, or another mask')
        values = {**image_scores(pred['output'], target, region), **mask_statistics(proposal), 'samples': samples}
        rows += [{'key': f'{Path(fname).name}:{int(batch["slice_id"][i])}', 'protocol': batch['condition'][i], 'width': width,
                  **{name: value[i].item() for name, value in values.items()}} for i, fname in enumerate(batch['fname'])]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--networks', type=Path, nargs='+', required=True)
    parser.add_argument('--data-of', type=Path, required=True)
    parser.add_argument('--kernels', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--max-batches', type=int, help='score only this many val batches (a smoke test)')
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    models = {run.name: parent.load_networks(run, args.device)[0] for run in args.networks}
    kernels, rows = load_kernels(args.kernels), {name: [] for name in models}
    for index, batch in enumerate(val_loader(args.data_of, args.num_workers)):
        if index == args.max_batches:
            break
        for name, model in models.items():
            rows[name] += score_batch(name, model, kernels, batch, args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, scored in rows.items():
        frame = pd.DataFrame(scored)
        frame.to_csv(args.out / f'{name}_scores.csv.gz', index=False, float_format='%.6f')
        print(name, len(frame) // len(WIDTHS), 'slices')
        print(frame.groupby('width').mean(numeric_only=True).round(4).to_string(), flush=True)


if __name__ == '__main__':
    main()
