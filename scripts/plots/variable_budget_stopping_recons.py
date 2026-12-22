"""Reconstructions, error maps and masks along the budget ladder for reports/adaptivity_levers__variable_budget_stopping.

Three validation slices, picked by rule: sorted by the k-space they need to be good enough (mean over the L_range seeds,
ties by image SNR), the ones at the 10th, 50th and 90th percentile. Each is reconstructed at 6.25%, 12.5% (R=8), 18.75% and
25% (R=4) of its acquired k-space by the seed's control and by L_range, with score_budget_ladder.py's masks. Errors are
|output - reference| inside the metric mask, x5, on the reference's grey scale; titles give the ladder's PSNR and SSIM, and
the script stops if its own output scores differently.

    CUDA_VISIBLE_DEVICES=0 python scripts/plots/variable_budget_stopping_recons.py --ladders <folder> --runs <folder> \
        --control-runs <folder> --figures reports/<topic>/figures --data-root 'hpc=<fastmri_raw>/{anatomy}'
"""
import os
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import _path  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from eval_multistep_adaptivity import labelled, load_run  # noqa: E402
from score_budget_ladder import BUDGETS, SliceBatch, masked_slice_metrics, nested_masks, split_dataset  # noqa: E402
from variable_budget_stopping_figures import CONTROL, RANGE, SEEDS, needed_budget  # noqa: E402

STEPS = (0, 5, 10, 15)
PERCENTILES = (10, 50, 90)
ERROR_GAIN = 5
MAX_PSNR_MISMATCH_DB = 0.05


def picked_slices(ladders):
    needed = np.mean([needed_budget(ladder) for ladder in ladders], axis=0)
    order = np.lexsort((ladders[0]['image_snr_db'][:, 0], needed))
    return [(int(order[round(p / 100 * (len(order) - 1))]), p) for p in PERCENTILES], needed


@torch.no_grad()
def reconstruct(run, dataset, collate, rows, device):
    """{row: {'target', 'metric', 'outputs' [steps], 'masks' [steps], 'scores' [steps]}}."""
    model, checkpoint = load_run(run, 'last_model.pt', device)
    results = {}
    for row in rows:
        part = labelled(collate([dataset[row]]), checkpoint['options'], device)
        batch, masks = SliceBatch(model, part), nested_masks(model, part, np.array([row]))
        outputs = [batch.output(batch.reconstruct(masks[step])) for step in STEPS]
        scores = [masked_slice_metrics(output, part['target'], part['metric_mask']) for output in outputs]
        results[row] = {'target': part['target'][0, 0].cpu().numpy(), 'metric': part['metric_mask'][0, 0].cpu().numpy(),
                        'outputs': [output[0, 0].cpu().numpy() for output in outputs],
                        'masks': [(masks[step] * batch.valid)[0, 0].cpu().numpy() for step in STEPS],
                        'psnr': [float(score['psnr'][0]) for score in scores],
                        'ssim': [float(score['ssim'][0]) for score in scores]}
    return results


def check_against_ladder(name, results, ladder):
    for row, result in results.items():
        difference = np.abs(np.array(result['psnr']) - ladder['psnr'][row, list(STEPS)]).max()
        if difference > MAX_PSNR_MISMATCH_DB:
            raise AssertionError(f'{name} slice {row}: PSNR differs from the ladder by {difference:.3f} dB')


def draw_slice(path, title, results):
    """Rows: control output, control error, L_range output, L_range error, mask; the first column is the reference."""
    fig, axes = plt.subplots(5, 1 + len(STEPS), figsize=(2.5 * (1 + len(STEPS)), 13))
    for ax in axes.flat:
        ax.axis('off')
    reference = results[RANGE]
    top = np.percentile(reference['target'][reference['metric'] > 0], 99.5)
    axes[0, 0].imshow(reference['target'], cmap='gray', vmin=0, vmax=top)
    axes[0, 0].set_title('reference', fontsize=9)
    for block, (arm, text) in enumerate(((CONTROL, 'trained at\nR=8 only\n(L_blue_s42)'),
                                         (RANGE, 'trained at\nrandom R 4-16\n(L_range_s42)'))):
        result, first = results[arm], 2 * block
        if first:
            axes[first, 0].text(0.5, 0.5, text, ha='center', va='center', fontsize=10)
        axes[first + 1, 0].text(0.5, 0.5, (text + '\n\n' if not first else '') + f'|error| x{ERROR_GAIN}', ha='center',
                                va='center', fontsize=10)
        for column, step in enumerate(STEPS):
            axes[first, column + 1].imshow(result['outputs'][column], cmap='gray', vmin=0, vmax=top)
            axes[first, column + 1].set_title(f"{100 * BUDGETS[step]:.4g}% of k-space\n{result['psnr'][column]:.2f} dB, "
                                              f"SSIM {result['ssim'][column]:.3f}", fontsize=8.5)
            error = ERROR_GAIN * np.abs(result['outputs'][column] - result['target']) * result['metric']
            axes[first + 1, column + 1].imshow(error, cmap='inferno', vmin=0, vmax=top)
    axes[4, 0].text(0.5, 0.5, 'L_range mask', ha='center', va='center', fontsize=10)
    for column, mask in enumerate(reference['masks']):
        axes[4, column + 1].imshow(mask, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ladders', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--control-runs', type=Path, required=True)
    parser.add_argument('--figures', type=Path, required=True)
    parser.add_argument('--data-root', action='append', default=[], metavar='SOURCE=DIR')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    ladders = {}
    for name in (f'{CONTROL}_s42', *(f'{RANGE}_s{s}' for s in SEEDS)):
        with np.load(args.ladders / f'{name}__val.npz') as stored:
            ladders[name] = {key: stored[key] for key in stored.files}
    picks, needed = picked_slices([ladders[f'{RANGE}_s{s}'] for s in SEEDS])
    rows = [row for row, _ in picks]
    results = {}
    for arm, run in ((CONTROL, args.control_runs / f'{CONTROL}_s42'), (RANGE, args.runs / f'{RANGE}_s42')):
        dataset, collate = split_dataset(argparse.Namespace(run=run, split='val', data_root=args.data_root, workers=0))
        results[arm] = reconstruct(run, dataset, collate, rows, args.device)
        check_against_ladder(run.name, results[arm], ladders[run.name])
    ladder = ladders[f'{RANGE}_s42']
    for row, percentile in picks:
        volume = Path(str(ladder['volume'][row])).stem
        title = (f"{volume}, slice {ladder['slice_id'][row]}: needs {needed[row]:.1f}% of k-space "
                 f'({percentile}th percentile of validation slices)')
        path = args.figures / f'recons_need_p{percentile}.png'
        draw_slice(path, title, {arm: results[arm][row] for arm in results})
        print(path, title)


if __name__ == '__main__':
    main()
