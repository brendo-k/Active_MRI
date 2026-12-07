"""Variable-flip-angle SPACE train and the echo amplitudes it gives grey matter, white matter and CSF.

Train: ETL 128, ESP 5 ms, TR 1 s, k-space centre at TE 200 ms (echo 40). The flips are designed by prescribed signal
evolution for a reference tissue (T1/T2 1000/100 ms) to drop to the highest plateau it can hold with flips <= 180 deg.
Panels: flip angles; echoes of a train starting from full Mz (dashed: the same tissue under constant 180 deg CPMG);
echoes in the TR steady state.

    .venv/bin/python scripts/plots/space_vfa_signal_evolution.py [--out PATH]
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _path  # noqa: E402,F401
from activemri.physics.epg import fse_echoes  # noqa: E402
from activemri.physics.vfa_design import (highest_feasible_plateau, plateau_target, prescribe_flips,  # noqa: E402
                                          steady_state_initial_mz)

ECHO_TRAIN_LENGTH = 128
ECHO_SPACING_S = 5e-3
REPETITION_TIME_S = 1.0
CENTRE_TE_S = 0.200
REFERENCE_T1_S, REFERENCE_T2_S = 1.0, 0.100
MAX_FLIP_DEG = 180.0

# 3 T: grey and white matter from Stanisz et al. MRM 2005; CSF mid-range of reported values.
TISSUES = {'Grey matter (1820/99 ms)': (1.820, 0.099),
           'White matter (1084/69 ms)': (1.084, 0.069),
           'CSF (4300/2000 ms)': (4.300, 2.000)}
SERIES_COLOURS = ['#2a78d6', '#eb6834', '#1baf7a']
INK, MUTED_INK, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def style(axis, ylabel):
    axis.set_ylabel(ylabel, color=INK)
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.tick_params(colors=MUTED_INK)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        axis.spines[side].set_color(MUTED_INK)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=Path('docs/experiments/echo_train_sim/space_vfa_signal_evolution.png'))
    args = parser.parse_args()

    plateau = highest_feasible_plateau(ECHO_TRAIN_LENGTH, ECHO_SPACING_S, REFERENCE_T1_S, REFERENCE_T2_S, MAX_FLIP_DEG)
    flips_deg, _ = prescribe_flips(plateau_target(ECHO_TRAIN_LENGTH, plateau), ECHO_SPACING_S, REFERENCE_T1_S,
                                   REFERENCE_T2_S, MAX_FLIP_DEG)
    flips = torch.deg2rad(flips_deg)
    echo_numbers = torch.arange(1, ECHO_TRAIN_LENGTH + 1)
    centre_echo = round(CENTRE_TE_S / ECHO_SPACING_S)

    figure, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    axes[0].plot(echo_numbers, flips_deg, color=INK, linewidth=2)
    style(axes[0], 'Refocusing flip angle (deg)')
    axes[0].set_title(f'Variable-flip-angle train: ETL {ECHO_TRAIN_LENGTH}, ESP {ECHO_SPACING_S * 1e3:.0f} ms, '
                      f'TR {REPETITION_TIME_S:.0f} s', color=INK, loc='left')

    print(f'reference plateau {plateau:.3f}; flips first {flips_deg[0]:.1f}, min {flips_deg.min():.1f} at echo '
          f'{int(flips_deg.argmin()) + 1}, last {flips_deg[-1]:.1f} deg')
    label_nudges_pt = [4, -4, 0]
    for (name, (t1, t2)), colour, nudge in zip(TISSUES.items(), SERIES_COLOURS, label_nudges_pt):
        first_train = fse_echoes(flips, ECHO_SPACING_S, t1, t2).real
        cpmg = fse_echoes(torch.full_like(flips, torch.pi), ECHO_SPACING_S, t1, t2).real
        start_mz = steady_state_initial_mz(flips, ECHO_SPACING_S, REPETITION_TIME_S, t1, t2)
        steady = fse_echoes(flips, ECHO_SPACING_S, t1, t2, initial_mz=start_mz).real
        axes[1].plot(echo_numbers, first_train, color=colour, linewidth=2, label=name)
        axes[1].plot(echo_numbers, cpmg, color=colour, linewidth=1.2, linestyle='--')
        axes[2].plot(echo_numbers, steady, color=colour, linewidth=2, label=name)
        axes[2].annotate(name.split(' (')[0], (ECHO_TRAIN_LENGTH, steady[-1]), xytext=(4, nudge),
                         textcoords='offset points', va='center', color=INK, fontsize=9)
        print(f'{name}: first train echo 1 {first_train[0]:.3f}, echo {centre_echo} {first_train[centre_echo - 1]:.3f}, '
              f'echo {ECHO_TRAIN_LENGTH} {first_train[-1]:.3f}; steady-state Mz {float(start_mz):.3f}, '
              f'echo {centre_echo} {steady[centre_echo - 1]:.3f}')

    style(axes[1], 'Echo amplitude, train from full Mz')
    axes[1].set_title('Solid: variable flip angles. Dashed: constant 180 deg CPMG', color=MUTED_INK, loc='left', fontsize=10)
    axes[1].legend(frameon=False, labelcolor=INK)
    style(axes[2], f'Echo amplitude, TR {REPETITION_TIME_S:.0f} s steady state')
    axes[2].set_xlabel('Position in echo train', color=INK)
    for axis in axes:
        axis.axvline(centre_echo, color=MUTED_INK, linewidth=1, linestyle=':')
    axes[0].annotate(f'k-space centre, TE {CENTRE_TE_S * 1e3:.0f} ms', (centre_echo, flips_deg.max()), xytext=(4, -4),
                     textcoords='offset points', va='top', color=MUTED_INK, fontsize=9)
    axes[2].set_xlim(1, ECHO_TRAIN_LENGTH + 18)
    figure.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=120)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
