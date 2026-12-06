"""The loupe_training__seed_spread_r8 launcher (scripts/launch/hpc/loupe_training__seed_spread_r8/common.sh): each arm
composes to the joint run of the same seed with exactly the changes the proposal names, as train.sbatch builds them on
CoreHPC (`train.py "${RECIPE[@]}" "${ARM_ARGS[@]}" output.out_dir=...`).

Run with ``.venv/bin/python -m pytest tests/test_seed_spread_launch.py`` from the repo root.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from activemri.training.builders import build_train_config  # noqa: E402
from tests.test_multistep_launch import composed  # noqa: E402
from tests.test_seqmri_lr_bias_launch import leaves  # noqa: E402

LAUNCH = REPO / 'scripts' / 'launch' / 'hpc' / 'loupe_training__seed_spread_r8'
NAMING = {'output.run_name', 'output.out_dir'}
SCALE_CHANGES = {'datasets.limit_volumes', 'training.num_epochs', 'training.lr_step_size'}


def arguments(arm, exp_dir):
    env = {key: value for key, value in os.environ.items() if key not in ('LAB_SERVER_TEST', 'JOINT_RUNS_DIR', 'RUNS_DIR')}
    env.update(GPU_NAME='test', EXP_DIR=str(exp_dir))
    script = (f'source "{LAUNCH}/common.sh" && arm_args "$1" && '
              'printf "%s\\0" "${RECIPE[@]}" "${ARM_ARGS[@]}"')
    built = subprocess.run(['bash', '-c', script, 'bash', arm], env=env, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    return built.stdout.split('\0')[:-1] + [f'output.out_dir={exp_dir}/runs/{arm}']


def config(arm, exp_dir):
    return leaves(OmegaConf.to_container(composed(arguments(arm, exp_dir)), resolve=True))


def differing(a, b):
    return {key for key in a.keys() | b.keys() if a.get(key) != b.get(key)} - NAMING


@pytest.mark.parametrize('scale', ['', '_p20'])
@pytest.mark.parametrize('seed', [42, 43, 44])
def test_joint_arm_is_plain_loupe_at_the_frozen_recipe(seed, scale, tmp_path):
    cfg = config(f'J_s{seed}{scale}', tmp_path)
    assert cfg['sampler.sampler_type'] == 'loupe_2d'
    assert cfg['sampler.anatomy_conditioning'] is False
    assert cfg['sampler.loupe_vd_init_power'] == 0
    assert cfg['sampler.slope'] == 10
    assert cfg['sampler.lr'] == 0.001
    assert cfg['sampler.flat_mask_fraction'] == 0
    assert cfg['sampler.mask_train_mode'] == 'straight_through'
    assert cfg['sampler.preselect_num'] == 10
    assert cfg['sampler.budget_over'] == 'acquired'
    assert cfg['sampler.accelerations'] == [8.0]
    assert (cfg['recon.num_cascades'], cfg['recon.chans']) == (6, 18)
    assert cfg['training.optimizer'] == 'muon' and cfg['recon.norm'] == 'layer'
    assert (cfg['training.batch_size'], cfg['training.lr'], cfg['training.lr_scheduler']) == (16, 0.001, 'step')
    assert cfg['training.seed'] == seed
    expected = (0.2, 40, 36) if scale else (1, 100, 90)
    assert (cfg['datasets.limit_volumes'], cfg['training.num_epochs'], cfg['training.lr_step_size']) == expected


@pytest.mark.parametrize('scale', ['', '_p20'])
def test_p20_differs_from_full_only_in_data_and_schedule(scale, tmp_path):
    assert differing(config(f'J_s42{scale}', tmp_path), config('J_s42', tmp_path)) == (SCALE_CHANGES if scale else set())


@pytest.mark.parametrize('arm', ['C_s42', 'C_s43', 'C_s44', 'C_s42_rep', 'C_s43_p20', 'C_s42_rep_p20'])
def test_caipi_arm_is_the_joint_recipe_with_a_2x4_lattice(arm, tmp_path):
    seed, scale = arm[3:5], '_p20' if arm.endswith('_p20') else ''
    cfg = config(arm, tmp_path)
    assert differing(cfg, config(f'J_s{seed}{scale}', tmp_path)) == {
        'sampler.sampler_type', 'sampler.caipi_accel_z', 'sampler.lr'}
    assert (cfg['sampler.sampler_type'], cfg['sampler.caipi_accel_y'], cfg['sampler.caipi_accel_z']) == ('caipi_2d', 2, 4)


@pytest.mark.parametrize('scale', ['', '_p20'])
@pytest.mark.parametrize('mask_seed,varnet_seed', [(42, 42), (42, 44), (43, 42), (44, 43)])
def test_frozen_arm_freezes_its_joint_mask_in_every_slot(mask_seed, varnet_seed, scale, tmp_path):
    arm = f'F_m{mask_seed}_v{varnet_seed}{scale}'
    cfg = config(arm, tmp_path)
    source = f'{tmp_path}/runs/J_s{mask_seed}{scale}/last_model.pt'
    assert differing(cfg, config(f'J_s{varnet_seed}{scale}', tmp_path)) == {
        'sampler.anatomy_conditioning', 'sampler.lr', 'sampler.fixed_mask_checkpoints.brain',
        'sampler.fixed_mask_checkpoints.knee-PD', 'sampler.fixed_mask_checkpoints.knee-PDFS'}
    assert cfg['sampler.anatomy_conditioning'] is True
    assert {cfg[f'sampler.fixed_mask_checkpoints.{c}'] for c in ('brain', 'knee-PD', 'knee-PDFS')} == {source}
    options = build_train_config(composed(arguments(arm, tmp_path)))
    assert options.fixed_mask_checkpoints == {'brain': source, 'knee-PD': source, 'knee-PDFS': source}
    assert options.seed == varnet_seed


@pytest.mark.parametrize('arm', ['J_s45', 'C_s43_rep', 'F_m45_v42', 'F_m42_v41', 'X_s42', 'J_s42_p30', 'J_42'])
def test_other_names_are_refused(arm, tmp_path):
    with pytest.raises(AssertionError, match='unknown loupe_training__seed_spread_r8 arm|is not one of|only C_s42 has'):
        arguments(arm, tmp_path)
