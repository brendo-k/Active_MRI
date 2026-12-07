"""The torch EPG (activemri/physics/epg.py) against two independent references and two closed forms.

Run with ``.venv/bin/python -m pytest tests/test_epg.py`` from the repo root.

References:
- `hargreaves_fse_signal`: a line-by-line numpy port of Tamir's FSE_signal.m and Hargreaves' epg_rf / epg_grelax /
  epg_grad (3xN matrices, states appended as they appear), the code behind T2 Shuffling's temporal basis.
- `isochromat_fse_signal`: a Bloch simulation of spins spread uniformly over one crusher cycle, no phase graph at all.
Closed forms: an all-180 degree train decays as exp(-n ESP / T2); the first echo is sin^2(alpha_1 / 2) exp(-ESP / T2).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from activemri.physics.echo_train import EchoTrain  # noqa: E402
from activemri.physics.epg import fse_echoes  # noqa: E402

ESP = 6.168e-3
CUBE_FLIPS_DEG = np.array(EchoTrain.cube_knee_t2shuffling().refocusing_flip_deg)


def hargreaves_rf(states, alpha, phi):
    rotation = np.array([
        [np.cos(alpha / 2) ** 2, np.exp(2j * phi) * np.sin(alpha / 2) ** 2, -1j * np.exp(1j * phi) * np.sin(alpha)],
        [np.exp(-2j * phi) * np.sin(alpha / 2) ** 2, np.cos(alpha / 2) ** 2, 1j * np.exp(-1j * phi) * np.sin(alpha)],
        [-0.5j * np.exp(-1j * phi) * np.sin(alpha), 0.5j * np.exp(1j * phi) * np.sin(alpha), np.cos(alpha)]])
    return rotation @ states


def hargreaves_grad(states):
    states = np.concatenate([states, np.zeros((3, 1))], axis=1)
    states[0] = np.roll(states[0], 1)
    states[1] = np.roll(states[1], -1)
    states[1, -1] = 0
    states[0, 0] = np.conj(states[1, 0])
    return states


def hargreaves_grelax(states, t1, t2, duration):
    e1, e2 = np.exp(-duration / t1), np.exp(-duration / t2)
    states = np.diag([e2, e2, e1]) @ states
    states[2, 0] += 1 - e1
    return hargreaves_grad(states)


def hargreaves_fse_signal(angles_rad, esp, t1, t2):
    states = hargreaves_rf(np.array([[0], [0], [1]], dtype=complex), np.pi / 2, np.pi / 2)
    signal = []
    for alpha in angles_rad:
        states = hargreaves_grelax(states, t1, t2, esp / 2)
        states = hargreaves_rf(states, alpha, 0)
        states = hargreaves_grelax(states, t1, t2, esp / 2)
        signal.append(states[0, 0])
    return np.array(signal)


def rotate(magnetization, axis, angle):
    """Rodrigues rotation of [M, 3] vectors about the unit `axis` [3] or [M, 3]."""
    axis = np.broadcast_to(axis, magnetization.shape)
    cross = np.cross(axis, magnetization)
    dot = np.sum(axis * magnetization, axis=1, keepdims=True)
    return magnetization * np.cos(angle) + cross * np.sin(angle) + axis * dot * (1 - np.cos(angle))


def isochromat_fse_signal(angles_rad, esp, t1, t2):
    num_spins = 4 * len(angles_rad) + 8
    dephasing = 2 * np.pi * np.arange(num_spins) / num_spins
    z_axis = np.array([0.0, 0.0, 1.0])
    magnetization = np.tile(z_axis, (num_spins, 1))

    def half_spacing(m):
        e1, e2 = np.exp(-esp / 2 / t1), np.exp(-esp / 2 / t2)
        m = m * np.array([e2, e2, e1]) + np.array([0, 0, 1 - e1])
        return np.stack([rotate(m[i:i + 1], z_axis, dephasing[i])[0] for i in range(num_spins)])

    magnetization = rotate(magnetization, np.array([0.0, 1.0, 0.0]), np.pi / 2)
    signal = []
    for alpha in angles_rad:
        magnetization = half_spacing(magnetization)
        magnetization = rotate(magnetization, np.array([1.0, 0.0, 0.0]), alpha)
        magnetization = half_spacing(magnetization)
        signal.append(np.mean(magnetization[:, 0] + 1j * magnetization[:, 1]))
    return np.array(signal)


TISSUES = [(1.084, 0.069), (1.240, 0.037), (4.0, 2.0)]


@pytest.mark.parametrize('t1, t2', TISSUES)
def test_matches_hargreaves_port_on_cube_train(t1, t2):
    angles = np.deg2rad(CUBE_FLIPS_DEG)
    expected = hargreaves_fse_signal(angles, ESP, t1, t2)
    actual = fse_echoes(torch.tensor(angles), ESP, t1, t2).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize('t1, t2', TISSUES)
def test_matches_isochromat_bloch_simulation(t1, t2):
    angles = np.deg2rad(CUBE_FLIPS_DEG[:30])
    expected = isochromat_fse_signal(angles, ESP, t1, t2)
    actual = fse_echoes(torch.tensor(angles), ESP, t1, t2).numpy()
    np.testing.assert_allclose(np.abs(actual), np.abs(expected), atol=1e-10)


def test_cpmg_echoes_are_real():
    echoes = fse_echoes(torch.deg2rad(torch.tensor(CUBE_FLIPS_DEG)), ESP, 1.24, 0.037)
    assert echoes.imag.abs().max() < 1e-12 * echoes.real.abs().max()


def test_all_180_train_is_pure_t2_decay():
    num_echoes, t2 = 40, 0.08
    echoes = fse_echoes(torch.full((num_echoes,), math.pi, dtype=torch.float64), ESP, 1.0, t2)
    expected = torch.exp(-torch.arange(1, num_echoes + 1, dtype=torch.float64) * ESP / t2)
    torch.testing.assert_close(echoes.real, expected, atol=1e-12, rtol=0)


def test_first_echo_is_refocused_fraction():
    first_flip, t2 = math.radians(CUBE_FLIPS_DEG[0]), 0.05
    echoes = fse_echoes(torch.deg2rad(torch.tensor(CUBE_FLIPS_DEG)), ESP, 1.2, t2)
    assert echoes[0].real.item() == pytest.approx(math.sin(first_flip / 2) ** 2 * math.exp(-ESP / t2), abs=1e-12)


def test_echoes_are_linear_in_starting_mz():
    """Mid-train T1 recovery never reaches an echo in crushed CPMG, so the TR steady state is only a global scale."""
    flips = torch.deg2rad(torch.tensor(CUBE_FLIPS_DEG))
    full = fse_echoes(flips, ESP, 1.24, 0.037)
    torch.testing.assert_close(fse_echoes(flips, ESP, 1.24, 0.037, initial_mz=0.4), 0.4 * full, atol=1e-12, rtol=0)


def test_broadcasts_over_tissues_and_b1():
    flips = torch.deg2rad(torch.tensor(CUBE_FLIPS_DEG))
    t2 = torch.tensor([0.037, 0.069, 0.099])[:, None]
    b1 = torch.tensor([0.8, 1.0])[None, :]
    batched = fse_echoes(flips, ESP, 1.2, t2, b1=b1)
    assert batched.shape == (3, 2, len(CUBE_FLIPS_DEG))
    single = fse_echoes(flips, ESP, 1.2, 0.069, b1=0.8)
    torch.testing.assert_close(batched[1, 0], single)


def test_gradients_wrt_flips_and_t2():
    flips = torch.deg2rad(torch.tensor(CUBE_FLIPS_DEG[:6])).requires_grad_()
    t2 = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda f, t: fse_echoes(f, ESP, 1.2, t).real, (flips, t2))
