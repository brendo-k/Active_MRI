import csv
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from activemri.utils.image_processing import fft_2d_img, ifft_2d_img
from activemri.utils.rotation import acquired_box, fixed_region, rotate_images, rotate_kspace, slice_angle

N = 64
REPO = Path(__file__).resolve().parents[1]
FLAIR_ROOT = Path('/export/scratch/bkadota/fastmri_raw/brain')


def smooth_blob_images(coils=3, radius=0.35, seed=0):
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(coils, N, N, dtype=torch.complex128, generator=generator)
    rows, cols = torch.meshgrid(torch.arange(N) - N // 2, torch.arange(N) - N // 2, indexing='ij')
    disk = ((rows ** 2 + cols ** 2) < (radius * N) ** 2).to(torch.complex128)
    low_pass = ((rows.abs() < 8) & (cols.abs() < 8)).to(torch.complex128)
    return ifft_2d_img(fft_2d_img(noise) * low_pass) * disk


def test_quarter_turn_matches_exact_rotation():
    images = smooth_blob_images()
    exact = torch.roll(torch.rot90(images, 1, dims=(-2, -1)), 1, dims=-2)
    rotated = rotate_images(images, 90.0)
    assert (rotated - exact).abs().max() / exact.abs().max() < 1e-5


def test_positive_angle_is_counter_clockwise_as_displayed():
    image = torch.zeros(1, N, N, dtype=torch.complex128)
    image[0, N // 2 - 10, N // 2] = 1  # above the centre
    rotated = rotate_images(image, 90.0).abs()[0]
    assert tuple(np.unravel_index(int(rotated.argmax()), rotated.shape)) == (N // 2, N // 2 - 10)  # now on the left


def gaussian_bump(row, col, sigma, angle_deg=0.0):
    """exp(-|p - c|^2 / 2 sigma^2) on the N x N grid, with the centre c = (row, col) about pixel N // 2 turned
    counter-clockwise (as displayed) by angle_deg."""
    theta = np.radians(angle_deg)
    up, right = -row, col
    up, right = np.sin(theta) * right + np.cos(theta) * up, np.cos(theta) * right - np.sin(theta) * up
    rows, cols = torch.meshgrid(torch.arange(N, dtype=torch.float64) - N // 2,
                                torch.arange(N, dtype=torch.float64) - N // 2, indexing='ij')
    return torch.exp(-((rows + up) ** 2 + (cols - right) ** 2) / (2 * sigma ** 2)).to(torch.complex128)[None]


@pytest.mark.parametrize('angle', [3.0, -7.5, 15.0])
def test_rotation_matches_the_analytic_rotation(angle):
    rotated = rotate_images(gaussian_bump(-6.0, 2.0, 3.0), angle)
    assert (rotated - gaussian_bump(-6.0, 2.0, 3.0, angle)).abs().max() < 1e-6


@pytest.mark.parametrize('angle', [3.0, -7.5, 15.0])
def test_rotation_round_trip(angle):
    images = smooth_blob_images()
    images = ifft_2d_img(fft_2d_img(images))  # band-limited copy
    window = gaussian_bump(0.0, 0.0, 0.12 * N)
    images = images * window
    back = rotate_images(rotate_images(images, angle), -angle)
    assert (back - images).abs().max() / images.abs().max() < 1e-3


def test_angle_zero_only_applies_the_region():
    kspace = fft_2d_img(smooth_blob_images()).to(torch.complex64)
    kspace[..., :, :5] = 0
    region = fixed_region((N, N), acquired_box(kspace), 15.0)
    assert torch.equal(rotate_kspace(kspace, 0.0, 15.0), kspace * region.to(kspace.dtype))


def test_region_is_inside_the_box_and_full_at_zero_degrees():
    box = (0, N - 1, 6, N - 7)
    zero = fixed_region((N, N), box, 0.0)
    expected = torch.zeros(N, N, dtype=torch.bool)
    expected[:, 6:N - 6] = True
    assert torch.equal(zero, expected)
    region = fixed_region((N, N), box, 15.0)
    assert not (region & ~expected).any()
    assert 0.7 < region.sum() / expected.sum() < 0.95


@pytest.mark.parametrize('angle', [-15.0, -4.0, 0.0, 9.0, 15.0])
def test_support_does_not_depend_on_the_angle(angle):
    kspace = torch.randn(4, N, N, dtype=torch.complex64)
    kspace[..., :, :6] = 0
    kspace[..., :, N - 6:] = 0
    region = fixed_region((N, N), acquired_box(kspace), 15.0)
    rotated = rotate_kspace(kspace, angle, 15.0)
    assert torch.equal(rotated.abs().sum(0) > 0, region)


def test_slice_angles_are_fixed_and_uniform():
    assert slice_angle('file_brain_AXFLAIR_200_6002483.h5', 7, 15.0) == slice_angle('file_brain_AXFLAIR_200_6002483.h5', 7, 15.0)
    angles = np.array([slice_angle(f'volume_{v}.h5', s, 15.0) for v in range(50) for s in range(20)])
    assert np.all(np.abs(angles) <= 15.0)
    assert abs(angles.mean()) < 1.0 and 8.0 < angles.std() < 9.3  # uniform on ±15 has SD 8.66
    assert len(np.unique(angles)) == len(angles)


def local_flair_file():
    for row in csv.DictReader(open(REPO / 'configs/datasets/fastmri_local_v1/manifest.csv')):
        if row['cls'] == 'FLAIR' and row['split'] == 'val' and os.path.exists(FLAIR_ROOT / row['hpc_relpath']):
            return FLAIR_ROOT / row['hpc_relpath'], int(row['coils'])
    return None


@pytest.mark.skipif(local_flair_file() is None, reason='no local FLAIR volume')
def test_dataset_rotation_on_a_real_slice():
    from activemri.datasets.fastmri_data import FastMRIDataset
    path, coils = local_flair_file()

    def dataset(**rotation):
        return FastMRIDataset(path.parent, 'brain', [320, 320], num_coils=coils, min_energy_fraction=0,
                              file_names=[path.name], readout_crop=True, **rotation)

    index = len(dataset()) // 2
    upright = dataset()[index]
    rotated = dataset(rotation_max_deg=15.0)[index]
    assert rotated['rotation_deg'] == slice_angle(path.name, rotated['slice_id'], 15.0)
    kspace = torch.view_as_complex(rotated['kspace'])
    target = ifft_2d_img(kspace).abs().pow(2).sum(0).sqrt()
    assert torch.allclose(rotated['target'], target.float(), rtol=1e-4, atol=1e-6)

    zero = dataset(rotation_max_deg=15.0, rotation_angle_deg=0.0)[index]
    upright_kspace = torch.view_as_complex(upright['kspace'])
    region = fixed_region((320, 320), acquired_box(upright_kspace), 15.0)
    assert torch.equal(torch.view_as_complex(zero['kspace']), upright_kspace * region.to(upright_kspace.dtype))

    supports = [torch.view_as_complex(dataset(rotation_max_deg=15.0, rotation_angle_deg=angle)[index]['kspace'])
                .abs().sum(0) > 0 for angle in (-15.0, 0.0, 6.0, 15.0)]
    assert all(torch.equal(support, supports[0]) for support in supports)


def test_rotation_needs_readout_crop():
    from activemri.datasets.fastmri_data import FastMRIDataset
    with pytest.raises(ValueError):
        FastMRIDataset('/nonexistent', 'brain', [320, 320], rotation_max_deg=15.0)
    with pytest.raises(ValueError):
        FastMRIDataset('/nonexistent', 'brain', [320, 320], readout_crop=True, rotation_angle_deg=0.0)


def test_corner_noise_matches_the_coil_covariance_and_the_seed():
    from activemri.utils.rotation import correlated_noise
    mixing = torch.randn(4, 4, dtype=torch.complex128, generator=torch.Generator().manual_seed(1))
    covariance = mixing @ mixing.conj().T
    noise = correlated_noise(covariance, (20000,), seed=5, dtype=torch.complex128)
    estimate = noise @ noise.conj().T / noise.shape[1]
    assert (estimate - covariance).abs().max() / covariance.abs().max() < 0.05
    assert torch.equal(noise, correlated_noise(covariance, (20000,), seed=5, dtype=torch.complex128))


def test_rotated_in_corners_are_noise_not_zero():
    from activemri.utils.rotation import outside_field_of_view
    assert not outside_field_of_view(N, 0.0).any()
    corners = outside_field_of_view(N, 15.0)
    assert 0.05 < corners.float().mean() < 0.2
    kspace = torch.randn(4, N, N, dtype=torch.complex64, generator=torch.Generator().manual_seed(2))
    images = ifft_2d_img(rotate_kspace(kspace, 15.0, 15.0, seed=3))
    inner = ~outside_field_of_view(N, 15.0) & ~outside_field_of_view(N, -15.0)
    assert 0.5 < images[:, corners].abs().std() / images[:, inner].abs().std() < 1.5
    assert torch.equal(rotate_kspace(kspace, 15.0, 15.0, seed=3), rotate_kspace(kspace, 15.0, 15.0, seed=3))


@pytest.mark.parametrize('angle', [-15.0, 9.0])
def test_rotate_map_turns_kspace_maps_like_rotate_kspace(angle):
    from activemri.utils.rotation import rotate_map
    images = smooth_blob_images(coils=2) * gaussian_bump(-6.0, 4.0, 0.15 * N)
    kspace = fft_2d_img(images).to(torch.complex64)
    region = fixed_region((N, N), acquired_box(kspace), 15.0)
    magnitude = kspace.abs().sum(0)
    turned = rotate_kspace(kspace, angle, 15.0).abs().sum(0)
    mapped = rotate_map(magnitude, angle) * region
    other_way = rotate_map(magnitude, -angle) * region
    correlation = lambda a, b: float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1])
    assert correlation(turned, mapped) > 0.99
    assert correlation(turned, mapped) > correlation(turned, other_way) + 0.01


def test_rotate_map_quarter_turn_and_identity():
    from activemri.utils.rotation import rotate_map
    x = torch.rand(2, N, N)
    assert torch.allclose(rotate_map(x, 0.0), x, atol=1e-5)
    exact = torch.roll(torch.rot90(x, 1, dims=(-2, -1)), 1, dims=-2)
    assert torch.allclose(rotate_map(x, 90.0, mode='nearest')[:, 1:-1, 1:-1], exact[:, 1:-1, 1:-1], atol=1e-5)
