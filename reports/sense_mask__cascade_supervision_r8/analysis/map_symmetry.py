"""How one-sided (partial-Fourier shaped) are the learned maps, next to longer runs on more data?

Readout: `right_share_primary` of scripts/diagnostics/loupe_map_asymmetry.py, the share of the learned map right of DC at
32-98 columns (0.5 = symmetric, 0 = fully one-sided). Reference runs:
  J_s*_p20   FLAIR + knee, 20% of the train volumes, 40 epochs (coin-flip draw, whole-image L1), seed-spread study
  J_s*       FLAIR + knee, all train volumes, 100 epochs, same study
  L_blue_s*  FLAIR only, all train volumes, 100 epochs, blue-noise draw, spaced_deterministic_draw
By epoch, the maps are read off the runs' saved val figures (inferno colours inverted): final values agree with the
checkpoints to within 0.02 (`figure_minus_checkpoint`). Writes results/map_symmetry.json and figures/map_symmetry.png.

    python -B reports/sense_mask__cascade_supervision_r8/analysis/map_symmetry.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARMS, FIGURES, LABELS, REPO, RESULTS, group_of, run_dir  # noqa: E402

sys.path.insert(0, str(REPO / 'scripts' / 'diagnostics'))
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from loupe_map_asymmetry import CENTRE, ROW_HALF_WIDTH, asymmetry, learned_map  # noqa: E402

SCRATCH = Path('/export/scratch/bkadota')
SEED_SPREAD = SCRATCH / 'loupe_training__seed_spread_r8' / 'runs'
SPACED = SCRATCH / 'sdd_sync' / 'runs'
REFERENCES = {
    'FLAIR + knee, 20% of volumes, 40 epochs': [SEED_SPREAD / f'J_s{s}_p20' for s in (42, 43, 44)],
    'FLAIR + knee, all volumes, 100 epochs': [SEED_SPREAD / f'J_s{s}' for s in (42, 43, 44)],
    'FLAIR only, all volumes, 100 epochs': [SPACED / f'L_blue_s{s}' for s in (42, 43, 44)],
}
PANEL_ROWS, PANEL_COLUMNS = slice(324, 534), slice(225, 466)


def share(p):
    return asymmetry(p)['right_share_primary']


def map_from_figure(path):
    colours = matplotlib.colormaps['inferno'](np.arange(256))[:, :3] * 255
    panel = np.asarray(Image.open(path).convert('RGB')).astype(float)[PANEL_ROWS, PANEL_COLUMNS]
    values = ((panel[:, :, None] - colours[None, None]) ** 2).sum(-1).argmin(-1) / 255
    pick = lambda n: ((np.arange(320) + 0.5) / 320 * n).astype(int)  # noqa: E731
    return values[pick(values.shape[0])][:, pick(values.shape[1])]


def share_by_epoch(run):
    figures = {int(f.name.split('=')[1].split('_')[0]): f for f in (run / 'visualizations').glob('val_epoch=*_step0.png')}
    return {epoch: share(map_from_figure(figures[epoch])) for epoch in sorted(figures)}


def main():
    groups = {}
    for name in ARMS:
        groups.setdefault(LABELS[group_of(name)], []).append(run_dir(name))
    groups.update(REFERENCES)
    results, examples = {}, {}
    for label, runs in groups.items():
        results[label] = {}
        for run in runs:
            p = learned_map(run)
            examples.setdefault(label, p)
            by_epoch = share_by_epoch(run)
            results[label][run.name] = {
                'right_share_32_98_columns': share(p), 'right_share_by_epoch_from_figures': by_epoch,
                'figure_minus_checkpoint': by_epoch[max(by_epoch)] - share(p) if by_epoch else None}
        print(label, {k: round(v['right_share_32_98_columns'], 3) for k, v in results[label].items()})
        print('   by epoch', {k: {e: round(x, 2) for e, x in v['right_share_by_epoch_from_figures'].items()}
                              for k, v in results[label].items()})
    (RESULTS / 'map_symmetry.json').write_text(json.dumps(results, indent=1) + '\n')

    figure, axes = plt.subplots(2, len(examples), figsize=(3.3 * len(examples), 6.2), layout='constrained',
                                gridspec_kw={'height_ratios': [3, 1.3]})
    columns = np.arange(320) - CENTRE
    for (label, p), (top, bottom) in zip(examples.items(), axes.T):
        image = top.imshow(p, vmin=0, vmax=1, extent=(-160, 160, 160, -160))
        top.axvline(0, color='white', lw=0.6, ls=':')
        name = next(iter(results[label]))
        top.set_title(label.replace(', ', ',\n') + f'\n{name}: share right of DC {share(p):.2f}', fontsize=8)
        profile = p[CENTRE - ROW_HALF_WIDTH:CENTRE + ROW_HALF_WIDTH + 1].mean(0)
        bottom.plot(columns, profile, color='#2b6cb0', label='learned')
        bottom.plot(-columns, profile, color='#c05621', lw=1, ls='--', label='mirrored')
        bottom.set(xlim=(-98, 98), ylim=(0, 0.5), xlabel='columns from DC')
    axes[1, 0].set_ylabel('mean probability')
    axes[1, 0].legend(fontsize=7, frameon=False)
    figure.colorbar(image, ax=axes[0], label='learned sampling probability', shrink=0.8)
    figure.savefig(FIGURES / 'map_symmetry.png', dpi=110)


if __name__ == '__main__':
    main()
