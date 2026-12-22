"""The adaptivity_levers__variable_budget_stopping launcher changes only the training budget of the L_blue baseline.

Run with ``.venv/bin/python -m pytest tests/test_variable_budget_launch.py`` from the repo root.
"""
import os
import subprocess
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from tests.test_multistep_launch import composed

LAUNCH = Path(__file__).resolve().parent.parent / 'scripts' / 'launch' / 'hpc'
BASELINE = ('multistep_adaptivity__spaced_deterministic_draw', 'selection_arm_args')
BUDGETS = ('adaptivity_levers__variable_budget_stopping', 'budget_arm_args')


def config(launcher, arm):
    folder, function = launcher
    env = {key: value for key, value in os.environ.items() if key != 'LAB_SERVER_TEST'}
    env.update(GPU_NAME='test', EXP_DIR='/exp')
    script = f'source "{LAUNCH}/{folder}/common.sh" && {function} "$1" && printf "%s\\0" "${{ARM_ARGS[@]}}" "${{RECIPE[@]}}"'
    built = subprocess.run(['bash', '-c', script, 'bash', arm], env=env, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    return OmegaConf.to_container(composed(built.stdout.split('\0')[:-1]), resolve=False)


def differences(left, right, prefix=''):
    found = {}
    for key in left.keys() | right.keys():
        a, b = left.get(key), right.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            found.update(differences(a, b, f'{prefix}{key}.'))
        elif a != b:
            found[f'{prefix}{key}'] = b
    return found


@pytest.mark.parametrize('seed', [42, 43, 44])
def test_range_arm_is_the_blue_baseline_with_a_training_acceleration_range(seed):
    arm = f'L_range_s{seed}'
    assert differences(config(BASELINE, f'L_blue_s{seed}'), config(BUDGETS, arm)) == {
        'output.run_name': arm, 'sampler.acceleration_range': [4, 16]}


def test_r4_arm_is_the_blue_baseline_trained_at_r4():
    assert differences(config(BASELINE, 'L_blue_s42'), config(BUDGETS, 'L_R4_s42')) == {
        'output.run_name': 'L_R4_s42', 'sampler.accelerations': [4.0]}


def test_unknown_arms_are_refused():
    with pytest.raises(AssertionError, match='unknown'):
        config(BUDGETS, 'L_range_s45')
