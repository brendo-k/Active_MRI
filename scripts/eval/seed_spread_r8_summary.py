"""Gate 1 of loupe_training__seed_spread_r8: the seed-spread decomposition and the frozen criteria
(reports/loupe_training__seed_spread_r8/proposal.md), for one operating point.

Reads the per-slice cache of seed_spread_r8_score.py and the mask-agreement JSON of seed_spread_r8_masks.py. PSNR is the
pooled mean over full-val slices (dB); every quantity gets a 95% bootstrap CI over val volumes (the same resample for
every run). Readouts, pooled and per condition:
- total spread: range and SD over the J runs; VarNet noise: range and SD over the C runs; nondeterminism:
  |C_s42_rep - C_s42|;
- the F grid (rows = frozen mask m, columns = VarNet seed v, one run per cell) as a two-way layout without replication:
  mean squares, the mask F statistic (2 and 4 degrees of freedom) and variance components;
- co-adaptation: J_s<m> minus the mean of F row m;
- swap: for each mask pair (a, b), the networks trained on the third mask scored on a minus on b.
Validity: every run's pooled SSIM on its own mask against the proposal's floor, 0.80 at full data and 0.75 at p20
(addendum_2026-12-03_p20_ssim_guard.md).

    python scripts/eval/seed_spread_r8_summary.py --scores ~/scratch/loupe_training__seed_spread_r8/scores/full.json \
        --masks ~/scratch/loupe_training__seed_spread_r8/scores/masks_full.json --out reports/.../summary_full.json
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

SEEDS = (42, 43, 44)
GAP_DB = 0.05
F_CRITICAL = float(stats.f.ppf(0.95, 2, 4))
RECON_SHARE = 2 / 3
PIXEL_CORR_MAX, SMOOTH_CORR_MIN = 0.8, 0.9
BOOTSTRAP = 2000
SSIM_FLOOR = {'full': 0.80, 'p20': 0.75}


def keys(scale):
    suffix = '_p20' if scale == 'p20' else ''
    joint = {s: f'J_s{s}{suffix}@J_s{s}{suffix}' for s in SEEDS}
    caipi = {s: f'C_s{s}{suffix}@own' for s in SEEDS}
    grid = {(m, v): f'F_m{m}_v{v}{suffix}@J_s{m}{suffix}' for m in SEEDS for v in SEEDS}
    return suffix, joint, caipi, f'C_s42_rep{suffix}@own', grid


def anova(grid):
    """Two-way layout without replication on a 3x3 array (rows = masks, columns = VarNet seeds)."""
    grand, rows, cols = grid.mean(), grid.mean(axis=1), grid.mean(axis=0)
    residual = grid - rows[:, None] - cols[None, :] + grand
    n_rows, n_cols = grid.shape
    ms_mask = n_cols * ((rows - grand) ** 2).sum() / (n_rows - 1)
    ms_seed = n_rows * ((cols - grand) ** 2).sum() / (n_cols - 1)
    ms_res = (residual ** 2).sum() / ((n_rows - 1) * (n_cols - 1))
    components = {'mask': max(0.0, (ms_mask - ms_res) / n_cols), 'varnet_seed': max(0.0, (ms_seed - ms_res) / n_rows),
                  'residual': ms_res}
    total = sum(components.values())
    if ms_res > 0:
        f_mask = ms_mask / ms_res
        p_mask = float(stats.f.sf(f_mask, n_rows - 1, (n_rows - 1) * (n_cols - 1)))
    else:
        f_mask, p_mask = (np.inf, 0.0) if ms_mask > 0 else (np.nan, np.nan)
    return {'row_means': rows, 'col_means': cols, 'ms_mask': ms_mask, 'ms_seed': ms_seed, 'ms_res': ms_res,
            'f_mask': f_mask, 'p_mask': p_mask,
            'components': components,
            'recon_share': (components['varnet_seed'] + components['residual']) / total if total > 0 else np.nan}


def readouts(psnr, scale):
    """Every scalar readout from a dict key -> pooled PSNR (dB)."""
    suffix, joint, caipi, repeat, grid_keys = keys(scale)
    j = np.array([psnr[joint[s]] for s in SEEDS])
    c = np.array([psnr[caipi[s]] for s in SEEDS])
    grid = np.array([[psnr[grid_keys[m, v]] for v in SEEDS] for m in SEEDS])
    layout = anova(grid)
    rows = layout['row_means']
    best, worst = int(rows.argmax()), int(rows.argmin())
    out = {'joint_range': float(np.ptp(j)), 'joint_sd': float(j.std(ddof=1)),
           'caipi_range': float(np.ptp(c)), 'caipi_sd': float(c.std(ddof=1)),
           'nondeterminism': abs(psnr[repeat] - psnr[caipi[42]]),
           'mask_gap': float(rows[best] - rows[worst]),
           'best_beats_worst_in_every_seed': bool(np.all(grid[best] > grid[worst])),
           'best_mask': SEEDS[best], 'worst_mask': SEEDS[worst],
           'f_mask': float(layout['f_mask']), 'p_mask': layout['p_mask'],
           'var_mask': layout['components']['mask'], 'var_varnet_seed': layout['components']['varnet_seed'],
           'var_residual': layout['components']['residual'], 'recon_share': float(layout['recon_share']),
           'varnet_sd_within_rows': float(np.sqrt(((grid - rows[:, None]) ** 2).sum() / (grid.size - len(rows))))}
    for i, m in enumerate(SEEDS):
        out[f'row_mean_m{m}'] = float(rows[i])
        out[f'coadaptation_m{m}'] = float(psnr[joint[m]] - rows[i])
    return out


def own_mask_of(network):
    """The J run whose mask a J or F network trained on (J_s<s> or J_s<m>, with the network's _p20 suffix)."""
    suffix = '_p20' if network.endswith('_p20') else ''
    core = network.removesuffix('_p20')
    if core.startswith('J_s'):
        return f'{core}{suffix}'
    if core.startswith('F_m'):
        return f"J_s{core.split('_')[1][1:]}{suffix}"
    return None


def swap_keys(scale, a, b):
    """(network@a, network@b) for the networks trained on the third mask c."""
    suffix = '_p20' if scale == 'p20' else ''
    c = next(s for s in SEEDS if s not in (a, b))
    networks = [f'J_s{c}{suffix}'] + [f'F_m{c}_v{v}{suffix}' for v in SEEDS]
    return [(f'{n}@J_s{a}{suffix}', f'{n}@J_s{b}{suffix}') for n in networks]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scores', type=Path, required=True, help="seed_spread_r8_score.py's JSON")
    parser.add_argument('--masks', type=Path, required=True, help="seed_spread_r8_masks.py's JSON")
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bootstrap-seed', type=int, default=0)
    args = parser.parse_args()

    scale = json.loads(args.scores.read_text())['scale']
    ssim_floor = SSIM_FLOOR[scale]
    cache = np.load(args.scores.with_suffix('.per_slice.npz'), allow_pickle=True)
    conditions, volumes = cache['condition'], cache['volume']
    psnr_keys = [k[:-len('/psnr')] for k in cache.files if k.endswith('/psnr')]
    rng = np.random.default_rng(args.bootstrap_seed)
    masks = json.loads(args.masks.read_text())['pair_means']

    result = {'scale': scale, 'thresholds': {'gap_db': GAP_DB, 'f_critical': F_CRITICAL, 'recon_share': RECON_SHARE,
                                             'pixel_corr_max': PIXEL_CORR_MAX, 'smooth_corr_min': SMOOTH_CORR_MIN,
                                             'ssim_floor': ssim_floor},
              'mask_agreement': masks, 'conditions': {}}
    for condition in ['all', *sorted(set(conditions))]:
        keep = np.ones(len(conditions), bool) if condition == 'all' else conditions == condition
        names, index = np.unique(volumes[keep], return_inverse=True)
        counts = np.bincount(index)
        sums = {k: np.bincount(index, weights=cache[f'{k}/psnr'][keep]) for k in psnr_keys}
        point = readouts({k: s.sum() / counts.sum() for k, s in sums.items()}, scale)
        draws = []
        for _ in range(BOOTSTRAP):
            pick = rng.integers(0, len(names), len(names))
            draws.append(readouts({k: s[pick].sum() / counts[pick].sum() for k, s in sums.items()}, scale))
        ci = {k: [float(np.percentile([d[k] for d in draws], 2.5)), float(np.percentile([d[k] for d in draws], 97.5))]
              for k, v in point.items() if isinstance(v, float)}
        swaps = {}
        for a, b in itertools.combinations(SEEDS, 2):
            per_network = [cache[f'{ka}/psnr'][keep] - cache[f'{kb}/psnr'][keep] for ka, kb in swap_keys(scale, a, b)]
            delta = np.mean(per_network, axis=0)
            per_volume = np.bincount(index, weights=delta) / counts
            half = 1.96 * per_volume.std(ddof=1) / np.sqrt(len(names))
            swaps[f'J_s{a} - J_s{b}'] = {'mean': float(delta.mean()), 'ci': [float(delta.mean() - half),
                                                                             float(delta.mean() + half)],
                                         'per_network': [float(d.mean()) for d in per_network]}
        result['conditions'][condition] = {'n_volumes': int(len(names)), 'readouts': point, 'ci': ci, 'swap': swaps}

    pooled = result['conditions']['all']['readouts']
    pooled_ci = result['conditions']['all']['ci']
    own_runs = [k for k in psnr_keys if k.endswith('@own') or k.split('@')[1] == own_mask_of(k.split('@')[0])]
    ssim = {k: float(cache[f'{k}/ssim'].mean()) for k in own_runs}
    result['validity'] = {'pooled_ssim': ssim, 'runs_below_floor': sorted(k for k, v in ssim.items() if v < ssim_floor)}
    gate_a = {'mask gap >= 0.05 dB': pooled['mask_gap'] >= GAP_DB,
              'best beats worst in 3/3 VarNet seeds': pooled['best_beats_worst_in_every_seed'],
              f'mask F >= {F_CRITICAL:.2f}': pooled['f_mask'] >= F_CRITICAL}
    a_met = all(gate_a.values())
    gate_b = {'pixel-band corr < 0.8': masks['corr_pixel_band'] < PIXEL_CORR_MAX,
              'smooth-band corr >= 0.9': masks['corr_smooth_band'] >= SMOOTH_CORR_MIN}
    gate_c = {'VarNet share >= 2/3': pooled['recon_share'] >= RECON_SHARE}
    result['gate'] = {
        'A': {'criteria': gate_a, 'met': a_met},
        'B': {'criteria': gate_b, 'met': (not a_met) and all(gate_b.values())},
        'C': {'criteria': gate_c, 'met': (not a_met) and all(gate_c.values())},
        'too_small_to_decompose': pooled['joint_range'] < GAP_DB,
        'inconclusive_gap_without_sign_or_f': pooled['mask_gap'] >= GAP_DB and not a_met,
        'inconclusive_mask_gap_ci_straddles_0.05': pooled_ci['mask_gap'][0] < GAP_DB <= pooled_ci['mask_gap'][1],
        'inconclusive_recon_share_ci_straddles_2/3': pooled_ci['recon_share'][0] < RECON_SHARE <= pooled_ci['recon_share'][1],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=float))

    print(f"{scale}: J range {pooled['joint_range']:.3f} dB, C range {pooled['caipi_range']:.3f} dB, "
          f"nondeterminism {pooled['nondeterminism']:.3f} dB")
    print('F row means (dB): ' + ', '.join(f"m{m} {pooled[f'row_mean_m{m}']:.3f}" for m in SEEDS)
          + f"; gap {pooled['mask_gap']:.3f}, F {pooled['f_mask']:.2f} (p {pooled['p_mask']:.3f}), "
          f"VarNet share {pooled['recon_share']:.2f}")
    print(f"SSIM floor {ssim_floor}: runs below it {result['validity']['runs_below_floor'] or 'none'}")
    for name, gate in result['gate'].items():
        print(name, gate)


if __name__ == '__main__':
    main()
