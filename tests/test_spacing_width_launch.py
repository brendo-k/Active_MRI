"""The loupe_training__spacing_width_r8 launcher (scripts/launch/hpc/loupe_training__spacing_width_r8/common.sh): each arm
composes to the blue-noise baseline of the same seed (null_region_s<seed> of sense_mask__loss_region_r8) with exactly the
changes the proposal names, as train.sbatch builds them on CoreHPC.

Run with ``.venv/bin/python -m pytest tests/test_spacing_width_launch.py`` from the repo root.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.data.build_blue_noise_kernel import blue_noise_kernel  # noqa: E402
from tests.test_multistep_launch import composed  # noqa: E402
from tests.test_seqmri_lr_bias_launch import leaves  # noqa: E402

LAUNCH = REPO / 'scripts' / 'launch'
NAMING = {'output.run_name', 'output.out_dir'}
CHANGES = {'sampler.selection', 'sampler.spacing_kernels', 'datasets.roots.hpc', 'datasets.roots.local_batch2'}


def arguments(settings, arm, exp_dir, home='/home/someone'):
    script = (f'source "{LAUNCH / settings}/common.sh" && arm_args "$1" && '
              'printf "%s\\0" "${RECIPE[@]}" "${ARM_ARGS[@]}"')
    built = subprocess.run(['bash', '-c', script, 'bash', arm], capture_output=True, text=True,
                           env={**os.environ, 'EXP_DIR': str(exp_dir), 'HOME': str(home)})
    assert built.returncode == 0, built.stderr
    return built.stdout.split('\0')[:-1] + [f'output.out_dir={exp_dir}/runs/{arm}']


def config(settings, arm, exp_dir):
    return leaves(OmegaConf.to_container(composed(arguments(settings, arm, exp_dir)), resolve=True))


@pytest.mark.parametrize('width', ['1.0px', '1.5px'])
@pytest.mark.parametrize('seed', [42, 43, 44])
def test_each_arm_is_the_baseline_with_the_greedy_draw(width, seed, tmp_path):
    arm = config('hpc/loupe_training__spacing_width_r8', f'width_{width}_s{seed}', tmp_path)
    baseline = config('local/sense_mask__loss_region_r8', f'null_region_s{seed}', tmp_path)
    assert {key for key in arm.keys() | baseline.keys() if arm.get(key) != baseline.get(key)} - NAMING == CHANGES
    assert (baseline['sampler.selection'], arm['sampler.selection']) == ('blue_noise', 'kernel_halftone')
    assert arm['sampler.spacing_kernels'] == f'{tmp_path}/kernels/width_{width}.npz'
    assert arm['datasets.roots.hpc'] == '/home/someone/scratch/data/fastmri/{anatomy}/data'
    assert arm['datasets.roots.local_batch2'] == '/home/someone/scratch/data/fastmri/knee/data'
    assert arm['training.seed'] == seed


@pytest.mark.parametrize('arm', ['width_0.87px_s42', 'width_1.0px_s45', 'width_1x0px_s42', 'null_region_s42'])
def test_other_names_are_refused(arm, tmp_path):
    with pytest.raises(AssertionError, match='unknown loupe_training__spacing_width_r8 arm'):
        config('hpc/loupe_training__spacing_width_r8', arm, tmp_path)


@pytest.mark.parametrize('sigma', [1.0, 1.5])
def test_the_kernel_is_a_gaussian_of_the_named_width(sigma):
    kernel = blue_noise_kernel(sigma)
    centre = len(kernel) // 2
    assert kernel[centre, centre] == 1 and np.allclose(kernel, kernel.T)
    assert np.isclose(kernel[centre, centre + 1], np.exp(-1 / (2 * sigma ** 2)))
    assert np.isclose(kernel[centre + 2, centre + 1], np.exp(-5 / (2 * sigma ** 2)))
