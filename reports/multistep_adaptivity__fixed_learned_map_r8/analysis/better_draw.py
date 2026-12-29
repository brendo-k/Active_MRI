"""The free alternative to training on a fixed map: keep the network, draw its mask better at test time.

Replaces the threshold draw of a run by the best one of the 2026-12-28 pilot: samples are placed one at a time where the
field K * (mask - p) is lowest, each earlier step's error carried over, then moved up to 4 px while the spacing energy
0.5 e'Ke of e = mask - p falls. p is the run's own rescaled probability map and the count is the run's own budget. K is
`measured_spacing_kernel.npy`: how much one sample lowers the value of adding another at each offset, measured on the 20
validation volumes outside the dev half with a LOUPE network trained on coin flips. Scores the FLAIR dev half.

    CUDA_VISIBLE_DEVICES=0 .venv/bin/python reports/multistep_adaptivity__fixed_learned_map_r8/analysis/better_draw.py \
        --run <run dir> --name L_shifted_s42 --out reports/multistep_adaptivity__fixed_learned_map_r8/scores/better_draw

A run with a learned map is refused: its map lives in the thresholds this draw replaces.
"""
import argparse
import json
import sys
from pathlib import Path

import numba
import numpy as np
import torch

sys.dont_write_bytecode = True
REPORT = Path(__file__).resolve().parents[1]
REPO = REPORT.parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'scripts' / 'eval')]

import eval_multistep_adaptivity as scorer  # noqa: E402
from activemri.utils.mask_binarization import RescaleProbMap  # noqa: E402
from activemri.utils.multistep import masked_slice_metrics  # noqa: E402

JITTER, JITTER_SEED = 0.1, 20261224  # one fixed map of small field noise that breaks ties
MOVE_RADIUS, CROP, PASSES = 4, 5, 30


@numba.njit(cache=False)
def _row_minimum(field, blocked, row):
    lowest, column = np.inf, -1
    for x in range(field.shape[1]):
        if not blocked[row, x] and field[row, x] < lowest:
            lowest, column = field[row, x], x
    return lowest, column


@numba.njit(cache=False)
def _place(field, blocked, kernel, count):
    """`count` picks, each the free location with the lowest field, which its kernel then raises around it."""
    height, width = field.shape
    side = kernel.shape[0]
    radius = side // 2
    taken = np.zeros((height, width), np.bool_)
    lowest, column = np.empty(height), np.empty(height, np.int64)
    for row in range(height):
        lowest[row], column[row] = _row_minimum(field, blocked, row)
    for _ in range(count):
        y = int(np.argmin(lowest))
        x = column[y]
        taken[y, x] = blocked[y, x] = True
        for i in range(side):
            row = (y + i - radius) % height
            stale = False
            for j in range(side):
                col = (x + j - radius) % width
                field[row, col] += kernel[i, j]
                stale = stale or col == column[row]
            if stale:
                lowest[row], column[row] = _row_minimum(field, blocked, row)
            else:
                for j in range(side):
                    col = (x + j - radius) % width
                    if not blocked[row, col] and field[row, col] < lowest[row]:
                        lowest[row], column[row] = field[row, col], col
    return taken


@numba.njit(cache=False)
def _move(field, movable, blocked, kernel, passes):
    """Move each sample to the free location within MOVE_RADIUS that lowers 0.5 e'Ke most, until a pass moves < 0.1%."""
    height, width = field.shape
    radius = kernel.shape[0] // 2
    total = movable.sum()
    for _ in range(passes):
        moved = 0
        for y, x in np.argwhere(movable):
            best, by, bx = -1e-9, -1, -1
            for dy in range(-MOVE_RADIUS, MOVE_RADIUS + 1):
                for dx in range(-MOVE_RADIUS, MOVE_RADIUS + 1):
                    ny, nx = (y + dy) % height, (x + dx) % width
                    if blocked[ny, nx]:
                        continue
                    change = field[ny, nx] - field[y, x] + kernel[radius, radius] - kernel[dy + radius, dx + radius]
                    if change < best:
                        best, by, bx = change, ny, nx
            if by < 0:
                continue
            movable[y, x] = blocked[y, x] = False
            movable[by, bx] = blocked[by, bx] = True
            for i in range(kernel.shape[0]):
                for j in range(kernel.shape[1]):
                    field[(y + i - radius) % height, (x + j - radius) % width] -= kernel[i, j]
                    field[(by + i - radius) % height, (bx + j - radius) % width] += kernel[i, j]
            moved += 1
        if moved < 0.001 * total:
            break


@numba.njit(parallel=True, cache=False)
def _place_batch(fields, blocked, kernel, counts):
    taken = np.empty(fields.shape, np.bool_)
    for i in numba.prange(len(fields)):
        taken[i] = _place(fields[i], blocked[i], kernel, counts[i])
    return taken


@numba.njit(parallel=True, cache=False)
def _move_batch(fields, movable, blocked, kernel, passes):
    for i in numba.prange(len(fields)):
        _move(fields[i], movable[i], blocked[i], kernel, passes)


class BetterDraw:
    """Stands in for `Sampler.select_locations`; `start` before every trajectory."""

    def __init__(self, sampler, kernel):
        if sampler.threshold_offset is not None:
            raise SystemExit("this run's learned map lives in the thresholds this draw replaces")
        self.kernel = np.ascontiguousarray(kernel.astype(np.float64))
        middle = kernel.shape[0] // 2
        self.near = np.ascontiguousarray(self.kernel[middle - CROP:middle + CROP + 1, middle - CROP:middle + CROP + 1])
        height, width = sampler.shape
        offsets = np.arange(-middle, middle + 1)
        tiled = np.zeros((height, width))
        tiled[(offsets % height)[:, None], (offsets % width)[None]] = kernel
        self.spectrum = torch.fft.fft2(torch.from_numpy(tiled))
        self.jitter = JITTER * torch.rand((1, height, width), generator=torch.Generator().manual_seed(JITTER_SEED))
        sampler.select_locations = self.select

    def start(self):
        self.error = 0.0

    def field(self, error):
        return torch.fft.ifft2(torch.fft.fft2(error) * self.spectrum.to(error.device)).real

    def select(self, unscaled, old_mask, budget, valid_mask=None, threshold=None):  # noqa: ARG002
        available = (1 - old_mask) * valid_mask
        p = RescaleProbMap(unscaled, budget / unscaled[0].numel(), available)
        free = ((available > 0) & (p > 0))[:, 0]
        wanted = p[:, 0].double() * free
        counts = torch.as_tensor(budget, dtype=torch.float64).round().expand(len(p)).long().cpu().numpy()
        blocked = np.ascontiguousarray((~free).cpu().numpy())
        field = self.field(self.error - wanted) + self.jitter.to(p.device, torch.float64)
        taken = _place_batch(np.ascontiguousarray(field.cpu().numpy()), blocked.copy(), self.kernel, counts)
        error = self.error + torch.from_numpy(taken).to(p.device).double() - wanted
        _move_batch(np.ascontiguousarray(self.field(error).cpu().numpy()), taken, blocked | taken, self.near, PASSES)
        taken = torch.from_numpy(taken).to(p.device)
        self.error = self.error + taken.double() - wanted
        return p, torch.clamp(old_mask + taken[:, None].to(p.dtype), max=1)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--chunk', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    args.val_half, args.data_root = 'dev', []
    numba.set_num_threads(8)
    model, checkpoint = scorer.load_run(args.run, 'last_model.pt', args.device)
    dataset, collate = scorer.val_data(args.run, args)
    draw = BetterDraw(model.sampler, np.load(REPORT / 'measured_spacing_kernel.npy'))
    stored = {key: [] for key in ('psnr', 'ssim', 'nmse', 'realised_fraction', 'volume', 'slice_id')}
    for batch in scorer.loader(dataset, np.arange(len(dataset)), collate, args):
        part = scorer.labelled(batch, checkpoint['options'], args.device)
        maps, _ = model.sense_maps_for(part['kspace'])
        draw.start()
        masks, _ = model.sample_trajectory(part['kspace'], part['labels'], sense_maps=maps)
        _, valid = model._initial_masks(part['kspace'])
        image = model.reconstruct_from_mask(part['kspace'], masks[-1], maps, part['labels'])
        for metric, values in masked_slice_metrics(image, part['target'], part['metric_mask']).items():
            stored[metric] += values.cpu().tolist()
        stored['realised_fraction'] += ((masks[-1] * valid).flatten(1).sum(1) / valid.flatten(1).sum(1)).cpu().tolist()
        stored['volume'] += list(batch['fname'])
        stored['slice_id'] += batch['slice_id'].tolist()
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f'{args.name}.npz', **{key: np.array(value) for key, value in stored.items()})
    means = {key: float(np.mean(stored[key])) for key in ('psnr', 'ssim', 'nmse', 'realised_fraction')}
    (args.out / f'{args.name}.json').write_text(json.dumps({'run': str(args.run), 'slices': len(stored['psnr']), 'means': means}, indent=2) + '\n')
    print(args.name, json.dumps(means), flush=True)


if __name__ == '__main__':
    main()
