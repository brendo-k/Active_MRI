"""Echo order rule and echo-train weighting of activemri/physics/echo_train.py.

Run with ``.venv/bin/python -m pytest tests/test_echo_train.py`` from the repo root.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from activemri.physics.echo_train import (CARTILAGE, EchoTrain, centre_out_echo_order, echo_index,  # noqa: E402
                                          echo_modulation, linear_echo_index, multi_tissue_kspace,
                                          normalised_radius, radius_rank, stepwise_echo_modulation, top_up_noise)
from activemri.utils.image_processing import fft_2d_img  # noqa: E402

SIZE = 64
ETL = 16


def variable_density_mask(size=SIZE, acceleration=4, seed=0):
    """[2, 1, H, W] Bernoulli masks with density falling off with |k|, budget about 1/acceleration."""
    radius = normalised_radius(size, size)
    density = (1 - radius / radius.max()) ** 4
    density = density * (size * size / acceleration) / density.sum()
    generator = torch.Generator().manual_seed(seed)
    return (torch.rand(2, 1, size, size, generator=generator) < density.clamp(max=1)).float()


def test_cube_train_matches_t2shuffling_readme():
    train = EchoTrain.cube_knee_t2shuffling()
    assert len(train.refocusing_flip_deg) == 83
    assert train.echo_times_s[0].item() == pytest.approx(3 * 6.168e-3)
    assert train.signal(CARTILAGE).shape == (80,)


@pytest.mark.parametrize('centre', [0, 5, ETL - 1])
def test_centre_out_order_is_permutation_starting_at_centre(centre):
    order = centre_out_echo_order(ETL, centre)
    assert order[0] == centre
    assert sorted(order.tolist()) == list(range(ETL))


def test_every_echo_holds_equal_share_of_a_variable_density_mask():
    mask = variable_density_mask()
    echoes = echo_index(mask, ETL, centre_echo=3)
    for slice_mask, slice_echoes in zip(mask, echoes):
        counts = torch.bincount(slice_echoes[slice_mask > 0], minlength=ETL)
        assert counts.max() - counts.min() <= 1


def test_kspace_centre_is_read_at_centre_echo_with_unit_weight():
    mask = variable_density_mask()
    mask[:, :, SIZE // 2, SIZE // 2] = 1
    signal = EchoTrain.cube_knee_t2shuffling().signal(CARTILAGE)
    centre = 4
    assert (echo_index(mask, signal.numel(), centre)[:, 0, SIZE // 2, SIZE // 2] == centre).all()
    modulation = echo_modulation(mask, signal, centre)
    torch.testing.assert_close(modulation[:, 0, SIZE // 2, SIZE // 2], torch.ones(2))
    assert (modulation[mask == 0] == 1).all()


def test_rank_increases_with_radius_among_acquired():
    mask = variable_density_mask()
    rank = radius_rank(mask)[0, 0][mask[0, 0] > 0]
    radius = normalised_radius(SIZE, SIZE)[mask[0, 0] > 0]
    assert torch.all(rank[torch.argsort(radius, stable=True)].diff() >= 0)


def test_rank_ignores_scale_of_mask():
    mask = variable_density_mask()
    torch.testing.assert_close(radius_rank(mask), radius_rank(0.5 * mask))


def test_stepwise_modulation_ranks_each_step_on_its_own():
    mask = variable_density_mask()
    signal = EchoTrain.cube_knee_t2shuffling().signal(CARTILAGE)[:ETL]
    torch.testing.assert_close(stepwise_echo_modulation([mask], signal, 2), echo_modulation(mask, signal, 2))
    split = torch.rand(mask.shape, generator=torch.Generator().manual_seed(3)) < 0.5
    steps = [mask * split, mask * ~split]
    combined = stepwise_echo_modulation(steps, signal, 2)
    for step in steps:
        torch.testing.assert_close(combined[step > 0], echo_modulation(step, signal, 2)[step > 0])


def test_linear_order_sweeps_columns_with_equal_shares():
    mask = variable_density_mask()
    echoes = linear_echo_index(mask, ETL)
    for slice_mask, slice_echoes in zip(mask, echoes):
        acquired = slice_mask[0] > 0
        counts = torch.bincount(slice_echoes[0][acquired], minlength=ETL)
        assert counts.max() - counts.min() <= 1
        columns = torch.arange(SIZE).expand(SIZE, SIZE)[acquired]
        assert torch.all(slice_echoes[0][acquired][torch.argsort(columns, stable=True)].diff() >= 0)
    assert abs(echoes[0, 0, SIZE // 2, SIZE // 2].item() - ETL // 2) <= 1


def test_one_tissue_multi_tissue_kspace_is_weighted_kspace():
    coil_images = torch.randn(1, 3, SIZE, SIZE, dtype=torch.complex64)
    signals = torch.linspace(1.0, 0.2, ETL)[None]
    echoes = echo_index(torch.ones(1, 1, SIZE, SIZE), ETL, 0)[0, 0]
    expected = fft_2d_img(coil_images[0]) * signals[0][echoes]
    torch.testing.assert_close(multi_tissue_kspace(coil_images, signals, echoes), expected)


def test_top_up_noise_restores_noise_level():
    noise_std, modulation = 0.3, torch.full((1, 1, 256, 256), 0.6)
    source = torch.complex(torch.randn(4, 1, 256, 256), torch.randn(4, 1, 256, 256)) * noise_std
    topped_up = top_up_noise(source * modulation, modulation, noise_std, torch.Generator().manual_seed(1))
    assert topped_up.real.std().item() == pytest.approx(noise_std, rel=0.02)
    unchanged = top_up_noise(source, torch.ones_like(modulation), noise_std)
    torch.testing.assert_close(unchanged, source)
