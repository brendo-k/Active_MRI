"""What the masks do when the learned map rises at one location, against what the training gradient assumes (added after the frozen
comparison).

The draw itself runs without gradients. LOUPE's map learns through a straight-through step that treats every location on its own: more
p at a location means that this location is sampled more often, by the slope of the surrogate, and nothing changes anywhere else. Here p
is raised by BUMP at isolated locations, and training masks are drawn with and without the rise. Every response is a change in how often
a location is sampled, per unit of p:
  own          at the raised location         assumed  what the gradient assumes there (the mean surrogate slope over the same masks)
  touching_4   sum over its four neighbours, for which the gradient assumes 0
Three val slices, one per protocol, three seeds. `map` says whose learned map is drawn from: `own` for the networks trained with that
draw, `null_region` for the blue-noise networks' map under every draw, which separates the draw from the map it leads to.
Writes results/draw_response.csv, over all raised locations and by their p. Runs on the CPU.

    python reports/loupe_training__spacing_width_r8/analysis/draw_response.py
"""
import pandas as pd
import torch

import score
from common import BASELINE_RUN, EXP_DIR, KERNEL_FILES, RESULTS, SEEDS, SHARP_EXP_DIR, THRESHOLD_MAP
from score_draws import load_network

from activemri.utils.kernel_halftone import FIELD_JITTER, greedy_halftone, thresholds_given_draw
from activemri.utils.mask_binarization import STE_SLOPE, count_matching_scale

TRAINED_WITH = {THRESHOLD_MAP: BASELINE_RUN.parent / 'null_region', '0.87px': SHARP_EXP_DIR / 'runs' / 'greedy_sharp',
                '1.0px': EXP_DIR / 'runs' / 'width_1.0px', '1.5px': EXP_DIR / 'runs' / 'width_1.5px'}
VAL_ROWS = {'brain': 302, 'knee-PD': 941, 'knee-PDFS': 1608}
P_RANGES = {'all': (0, 1), 'under 0.02': (0, 0.02), '0.02 to 0.1': (0.02, 0.1), '0.1 to 0.3': (0.1, 0.3), '0.3 to 0.9': (0.3, 1)}
BUMP, SITE_SPACING, SITE_SHIFT, MARGIN = 0.1, 20, 3, 6
MASKS_PER_REPEAT, REPEATS = 32, 12


def val_slices():
    loader = score.val_loader(BASELINE_RUN, 0)
    batch = loader.collate_fn([loader.dataset[row] for row in VAL_ROWS.values()])
    if list(batch['condition']) != list(VAL_ROWS):
        raise SystemExit(f'the val rows hold {batch["condition"]}, expected {list(VAL_ROWS)}')
    return batch


def isolated_locations(free, p, generator):
    """[n, 2] randomly shifted grid locations, each with room for the rise and MARGIN free locations on every side."""
    rows, cols = (torch.arange(MARGIN + SITE_SHIFT, size - MARGIN - SITE_SHIFT, SITE_SPACING) for size in p.shape)
    grid = torch.cartesian_prod(rows, cols)
    y, x = (grid + torch.randint(-SITE_SHIFT, SITE_SHIFT + 1, grid.shape, generator=generator)).T
    surrounded = -torch.nn.functional.max_pool2d(-free[None, None].float(), 2 * MARGIN + 1, 1, MARGIN)[0, 0] > 0
    usable = surrounded[y, x] & (p[y, x] <= 1 - BUMP)
    return y[usable], x[usable]


def draw_masks(draw, sampler, kernel, p, free, count, generator):
    """MASKS_PER_REPEAT training masks [n, H, W], the thresholds that give them and the density those are compared with."""
    density, free = p.expand(MASKS_PER_REPEAT, -1, -1), free.expand(MASKS_PER_REPEAT, -1, -1)
    if draw == THRESHOLD_MAP:
        thresholds = sampler.blue_noise_maps(MASKS_PER_REPEAT, 'cpu', generator=generator).to(p.dtype)
        scale = count_matching_scale(density[:, None], thresholds, count, free[:, None].to(p.dtype))
        scaled = (density * scale.view(-1, 1, 1)).clamp(max=1)
        return (scaled > thresholds[:, 0]) & free, thresholds[:, 0], scaled
    jitter = FIELD_JITTER * torch.rand(density.shape, generator=generator)
    taken = greedy_halftone(kernel.expand(MASKS_PER_REPEAT, -1, -1), density, free, torch.full((MASKS_PER_REPEAT,), count), jitter)
    return taken, thresholds_given_draw(density, taken, torch.rand(density.shape, generator=generator)), density


def surrogate_slope(density, thresholds):
    sigmoid = torch.sigmoid(STE_SLOPE * (density - thresholds))
    return STE_SLOPE * sigmoid * (1 - sigmoid)


def responses(draw, sampler, kernel, p, free, count, generator):
    tables = []
    for _ in range(REPEATS):
        y, x = isolated_locations(free, p, generator)
        raised = p.clone()
        raised[y, x] += BUMP
        with_rise, _, _ = draw_masks(draw, sampler, kernel, raised, free, count, generator)
        without, thresholds, compared = draw_masks(draw, sampler, kernel, p, free, count, generator)
        change = (with_rise.float().mean(0) - without.float().mean(0)) / BUMP
        tables.append(pd.DataFrame({'p': p[y, x], 'assumed': surrogate_slope(compared, thresholds).mean(0)[y, x], 'own': change[y, x],
                                    'touching_4': change[y - 1, x] + change[y + 1, x] + change[y, x - 1] + change[y, x + 1]}))
    return pd.concat(tables)


def network_responses(draw, run, seed, batch):
    network = load_network(run, draw, 'cpu')
    kernel = None if draw == THRESHOLD_MAP else score.parent.SpacingKernels(KERNEL_FILES[draw]).windows
    with torch.no_grad():
        proposal = network.propose_mask(batch['kspace'], spacing_kernels=None if kernel is None else kernel.expand(len(VAL_ROWS), -1, -1))
        budgets = network.mask_budget(proposal['old_mask'], proposal['valid_mask']).round().long().tolist()
    free = ((proposal['old_mask'] == 0) & (proposal['valid_mask'] > 0)).expand_as(proposal['mask'])[:, 0]
    generator = torch.Generator().manual_seed(seed)
    return pd.concat([responses(draw, network.sampler, kernel, proposal['rescaled'][i, 0], free[i], budgets[i], generator)
                      for i in range(len(VAL_ROWS))])


def summary(measured):
    for name, (low, high) in P_RANGES.items():
        chosen = measured[(measured.p > low) & (measured.p <= high)]
        yield {'p_range': name, 'locations': len(chosen), **chosen.mean()}


def main():
    batch, rows = val_slices(), []
    pairs = [('own', draw, draw) for draw in TRAINED_WITH] + [('null_region', draw, THRESHOLD_MAP) for draw in TRAINED_WITH if draw != THRESHOLD_MAP]
    for source, draw, trained_with in pairs:
        for seed in SEEDS:
            measured = network_responses(draw, TRAINED_WITH[trained_with].with_name(f'{TRAINED_WITH[trained_with].name}_s{seed}'), seed, batch)
            rows += [{'map': source, 'draw': draw, 'seed': seed, **row} for row in summary(measured)]
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / 'draw_response.csv', index=False, float_format='%.4f')
    print(table.groupby(['map', 'draw', 'p_range'], sort=False)[['locations', 'p', 'assumed', 'own', 'touching_4']].mean().round(3).to_string())
    print(table[table.p_range == 'all'].groupby(['map', 'draw'], sort=False)[['own', 'touching_4']].std().round(3).to_string())


if __name__ == '__main__':
    main()
