"""Prescribed-signal-evolution flip trains and the TR steady state of activemri/physics/vfa_design.py.

Run with ``.venv/bin/python -m pytest tests/test_vfa_design.py`` from the repo root.
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from activemri.physics.epg import fse_echoes, fse_train  # noqa: E402
from activemri.physics.vfa_design import plateau_target, prescribe_flips, steady_state_initial_mz  # noqa: E402

ESP, ETL = 5e-3, 64
T1_REF, T2_REF = 1.0, 0.1


def test_designed_train_makes_reference_tissue_follow_target():
    target = plateau_target(ETL, plateau=0.2)
    flips_deg, reached = prescribe_flips(target, ESP, T1_REF, T2_REF)
    torch.testing.assert_close(reached, target, atol=1e-3, rtol=0)
    echoes = fse_echoes(torch.deg2rad(flips_deg), ESP, T1_REF, T2_REF).real
    torch.testing.assert_close(echoes, reached, atol=1e-12, rtol=0)


def test_designed_train_has_the_space_shape():
    flips_deg, _ = prescribe_flips(plateau_target(ETL, plateau=0.2), ESP, T1_REF, T2_REF)
    lowest = int(flips_deg.argmin())
    assert 0 < lowest < ETL // 2
    assert torch.all(flips_deg[:lowest].diff() < 0) and torch.all(flips_deg[lowest + 1:].diff() > 0)


def test_infeasible_plateau_is_reported_by_the_reached_echoes():
    target = plateau_target(ETL, plateau=0.6)
    _, reached = prescribe_flips(target, ESP, T1_REF, T2_REF)
    assert (reached - target).abs().max() > 0.05


def test_steady_state_matches_repeated_trains():
    flips = torch.deg2rad(prescribe_flips(plateau_target(ETL, plateau=0.2), ESP, T1_REF, T2_REF)[0])
    t1, t2, repetition_time = 1.4, 0.08, 1.0
    start_mz = torch.tensor(1.0, dtype=torch.float64)
    recovery = math.exp(-(repetition_time - ETL * ESP) / t1)
    for _ in range(60):
        _, final_states = fse_train(flips, ESP, t1, t2, initial_mz=start_mz)
        start_mz = 1 - (1 - final_states[2, 0].real) * recovery
    torch.testing.assert_close(steady_state_initial_mz(flips, ESP, repetition_time, t1, t2), start_mz, atol=1e-10, rtol=0)
