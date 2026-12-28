"""sampler.selection=kernel_halftone: greedy draws spaced by per-slice kernels (sense_mask__support_spacing_joint_r8).

Run with ``.venv/bin/python -m pytest tests/test_kernel_halftone.py`` from the repo root.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from activemri.samplers.sampler import Sampler  # noqa: E402
from activemri.training.trainer import _spacing_kernels  # noqa: E402
from activemri.utils.kernel_halftone import (  # noqa: E402
    KERNEL_RADIUS, SpacingKernels, greedy_halftone, spacing_kernel, thresholds_given_draw)
from tests.test_multistep_sampling import model  # noqa: E402

GRID, SIDE = 48, 2 * KERNEL_RADIUS + 1


def gaussian(sigma=1.5):
    offsets = torch.arange(SIDE) - KERNEL_RADIUS
    return torch.exp(-(offsets[:, None] ** 2 + offsets[None] ** 2) / (2 * sigma ** 2)).float()


def sampler(**kwargs):
    torch.manual_seed(0)
    return Sampler(sampler_type="loupe_2d", shape=(GRID, GRID), slope=5, selection="kernel_halftone", **kwargs)


def draw(net, kernels, budget=200, batch=2):
    net.next_spacing_kernels = kernels
    return net(torch.randn(batch, GRID, GRID, 2), torch.zeros(batch, 1, GRID, GRID), budget=budget)[0]


def test_greedy_matches_a_direct_search():
    generator = torch.Generator().manual_seed(3)
    p = 0.2 * torch.rand(1, GRID, GRID, generator=generator, dtype=torch.float64)
    available = torch.rand(1, GRID, GRID, generator=generator) > 0.3
    jitter = 0.1 * torch.rand(1, GRID, GRID, generator=generator, dtype=torch.float64)
    kernel = torch.rand(SIDE, SIDE, generator=generator)
    taken = greedy_halftone(kernel[None], p, available, torch.tensor([60]), jitter)[0]
    offsets = np.arange(-KERNEL_RADIUS, KERNEL_RADIUS + 1)
    full = np.zeros((GRID, GRID))
    full[np.ix_(offsets % GRID, offsets % GRID)] = kernel.double().numpy()
    masked = (p * available)[0].numpy()
    field = -np.fft.ifft2(np.fft.fft2(masked) * np.fft.fft2(full)).real + jitter[0].numpy()
    free, expected = available[0].numpy().copy(), np.zeros((GRID, GRID), bool)
    for _ in range(60):
        y, x = np.unravel_index(np.argmin(np.where(free, field, np.inf)), field.shape)
        expected[y, x], free[y, x] = True, False
        field = field + np.roll(full, (y, x), (0, 1))
    assert np.array_equal(taken.numpy(), expected)


def test_support_kernel_gives_a_checkerboard_for_a_diamond_object():
    """Levine & Hargreaves' known case: a diamond that tiles the plane at R = 2 on the checkerboard's lattice."""
    offsets = (torch.arange(GRID) - GRID // 2).abs()
    diamond = (offsets[:, None] + offsets[None] < GRID // 2).to(torch.complex64)
    kernel = spacing_kernel(diamond[None, None])
    p = torch.full((1, GRID, GRID), 0.5)
    taken = greedy_halftone(kernel, p, torch.ones_like(p), torch.tensor([GRID * GRID // 2]), 1e-6 * torch.rand(p.shape))[0].float()
    neighbours = [(taken * torch.roll(taken, shift, (0, 1))).sum() / taken.sum() for shift in ((0, 1), (1, 0), (1, 1), (1, -1))]
    assert neighbours[0] < 0.1 and neighbours[1] < 0.1 and neighbours[2] > 0.9 and neighbours[3] > 0.9


def test_exact_budget_per_slice_inside_the_free_acquired_region():
    net = sampler().train()
    old_mask, valid = torch.zeros(2, 1, GRID, GRID), torch.ones(2, 1, GRID, GRID)
    old_mask[..., 20:28, 20:28] = 1
    valid[1, ..., :10] = 0
    net.next_spacing_kernels = gaussian().repeat(2, 1, 1)
    mask, *_ = net(torch.randn(2, GRID, GRID, 2), old_mask, torch.tensor([150.0, 101.4], dtype=torch.float64), valid_mask=valid)
    assert (mask - old_mask).sum((1, 2, 3)).tolist() == [150, 101]
    assert (mask * old_mask).equal(old_mask) and (mask[1, 0] * (1 - valid[1, 0])).sum() == 0


def test_evaluation_draw_is_fixed_and_training_draws_differ():
    net, kernels = sampler(), gaussian().repeat(2, 1, 1)
    net.eval()
    first = draw(net, kernels)
    assert torch.equal(first, draw(net, kernels)) and torch.equal(first[0], first[1])
    net.train()
    second = draw(net, kernels)
    assert not torch.equal(second[0], second[1])


def test_the_kernel_changes_the_mask():
    net = sampler().eval()
    wide = gaussian(4.0)
    masks = draw(net, torch.stack([gaussian(), wide]))
    assert not torch.equal(masks[0], masks[1])


def test_each_draw_uses_up_its_kernels():
    net = sampler().eval()
    draw(net, gaussian().repeat(2, 1, 1))
    with pytest.raises(ValueError, match="one spacing kernel per slice"):
        net(torch.randn(2, GRID, GRID, 2), torch.zeros(2, 1, GRID, GRID), budget=100)
    with pytest.raises(ValueError, match="one spacing kernel per slice"):
        draw(net, gaussian()[None])


def test_thresholds_reproduce_the_mask_and_are_uniform_for_coin_flips():
    generator = torch.Generator().manual_seed(1)
    p = torch.full((200_000,), 0.3)
    taken = torch.rand(p.shape, generator=generator) < p
    thresholds = thresholds_given_draw(p, taken, torch.rand(p.shape, generator=generator))
    assert torch.equal(p > thresholds, taken)
    levels = torch.quantile(thresholds, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]))
    assert torch.allclose(levels, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]), atol=0.01)


def test_the_mask_parameters_get_a_gradient():
    net = sampler().train()
    mask = draw(net, gaussian().repeat(2, 1, 1))
    (mask * torch.randn_like(mask)).sum().backward()
    assert net.mask_net.mask.grad.abs().sum() > 0


def test_only_a_single_step_loupe_can_use_it():
    with pytest.raises(ValueError, match="kernel_halftone"):
        Sampler(sampler_type="seqmri_2d", shape=(GRID, GRID), selection="kernel_halftone")
    with pytest.raises(ValueError, match="num_step=1"):
        model("loupe_2d", num_step=2, selection="kernel_halftone")


def test_kernel_file_lookup(tmp_path):
    path = tmp_path / "kernels.npz"
    windows = torch.stack([gaussian(), gaussian(3.0)]).numpy()
    np.savez(path, windows=windows, keys=np.array(["a.h5:3", "b.h5:0", "a.h5:4"]), rows=np.array([1, 0, 1]))
    kernels = SpacingKernels(path)
    batch = kernels.batch(["b.h5", "/somewhere/a.h5"], torch.tensor([0, 4]))
    assert torch.equal(batch, torch.from_numpy(windows))
    with pytest.raises(KeyError, match="a.h5:5"):
        kernels.batch(["a.h5"], [5])


def test_the_run_options_need_each_other():
    assert _spacing_kernels(SimpleNamespace(selection="blue_noise", spacing_kernels=None)) is None
    with pytest.raises(ValueError, match="go together"):
        _spacing_kernels(SimpleNamespace(selection="blue_noise", spacing_kernels="x.npz"))
    with pytest.raises(ValueError, match="go together"):
        _spacing_kernels(SimpleNamespace(selection="kernel_halftone", spacing_kernels=None))
