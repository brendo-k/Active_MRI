"""The budget ladder's scorer and stopping rules (adaptivity_levers__variable_budget_stopping).

Run with ``.venv/bin/python -m pytest tests/test_budget_stopping.py`` from the repo root.
"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts' / 'eval')]

import analyze_budget_stopping as stopping  # noqa: E402
import score_budget_ladder as ladder_scorer  # noqa: E402
from activemri.datasets.fastmri_data import _manifest_split_rows  # noqa: E402

STEPS = len(ladder_scorer.BUDGETS)


def toy_ladder(scans=20, slices=6, informative=True, seed=0):
    """Slices whose SSIM saturates at a random step; the hold-out readout saturates there too, or at an unrelated one."""
    rng = np.random.default_rng(seed)
    count = scans * slices
    needed = rng.integers(1, STEPS - 3, count)
    shown = needed if informative else rng.permutation(needed)
    step = np.arange(STEPS)
    ssim = 0.95 - 0.02 * np.clip(needed[:, None] - step, 0, None)
    missed = 0.1 + 0.05 * np.clip(shown[:, None] - step, 0, None)
    files = np.array([f for f in stopping.pd.read_csv(stopping.STRATA).query("split == 'val'").file][:scans])
    return {'budgets': np.array(ladder_scorer.BUDGETS), 'volume': np.repeat(files, slices),
            'stratum': np.repeat(np.where(np.arange(scans) % 2, 'A', 'B'), slices), 'dataset_index': np.arange(count),
            'ssim': ssim, 'psnr': 30 + 10 * ssim + 0.01 * step,
            'image_snr_db': np.repeat(rng.normal(15, 3, count)[:, None], STEPS, 1),
            'outer_error': np.repeat(missed[..., None], 4, 2), 'outer_energy': np.ones((count, STEPS, 4)),
            'centre_error': np.full((count, 4), 0.05), 'centre_energy': np.ones((count, 4)),
            'centre_fit_error': np.full((count, STEPS), 0.02)}, needed


def test_ladder_budgets_include_r8_and_r4():
    assert STEPS == 16
    assert ladder_scorer.BUDGETS[0] == 1 / 16
    assert ladder_scorer.BUDGETS[stopping.R8_STEP] == 1 / 8
    assert ladder_scorer.BUDGETS[stopping.R4_STEP] == 1 / 4


def test_fold_labels_partition_locations_and_depend_only_on_the_slice():
    labels = ladder_scorer.fold_labels([3, 7], (32, 32), 'cpu')
    assert labels.shape == (ladder_scorer.SPLITS, 2, 1, 32, 32)
    assert sorted(labels.unique().tolist()) == list(range(ladder_scorer.FOLDS))
    torch.testing.assert_close(labels[:, 1:], ladder_scorer.fold_labels([7], (32, 32), 'cpu'))
    assert (labels[0] != labels[1]).any()


def test_carried_forward_keeps_earlier_samples_and_refuses_large_carries():
    low, high = torch.zeros(1, 1, 50, 50), torch.ones(1, 1, 50, 50)
    low[..., 0, 0] = 1
    high[..., 0, 0] = 0
    nested = ladder_scorer.carried_forward([low, high])
    assert (nested[1] >= nested[0]).all() and nested[1].sum() == 2500
    with pytest.raises(AssertionError, match='carries'):
        ladder_scorer.carried_forward([high, low])


def test_first_true_falls_back_to_the_last_step():
    condition = np.array([[False, True, True], [False, False, False]])
    assert stopping.first_true(condition).tolist() == [1, 2]


def test_plateau_statistic_waits_two_steps():
    values = stopping.statistic(np.array([[1.0, 0.5, 0.2, 0.2, 0.2]]), 'plateau')
    assert np.isinf(values[0, :2]).all()
    np.testing.assert_allclose(values[0, 2:], [0.8, 0.3, 0.0])


def test_every_policy_reaches_the_fixed_budgets_rate_on_the_slices_it_was_fitted_on():
    ladder, _ = toy_ladder()
    good, budgets = stopping.good_enough(ladder), ladder['budgets']
    step, target = stopping.fit_fixed(good)
    assert target >= stopping.TARGET_RATE and good[:, step - 1].mean() < stopping.TARGET_RATE
    snr = ladder['image_snr_db'][:, 0]
    edges, steps = stopping.fit_snr(snr, good, budgets, target)
    chosen = steps[stopping.snr_tertile(snr, edges)]
    assert stopping.picked(good, chosen).mean() >= target
    assert budgets[chosen].mean() <= budgets[step]


@pytest.mark.parametrize('informative, saves', [(True, True), (False, False)])
def test_an_informative_readout_saves_kspace_and_an_unrelated_one_does_not(informative, saves):
    ladder, needed = toy_ladder(informative=informative)
    good = stopping.good_enough(ladder)
    np.testing.assert_array_equal(stopping.first_true(good), needed)
    stops = stopping.leave_one_scan_out(ladder, good, stopping.residual_rules(ladder))
    table = stopping.policy_table(ladder, good, stops).query("group == 'all'").set_index('policy')
    rule = table.loc['minus_held:level']
    assert rule.good_enough_pct >= table.good_enough_pct['fixed'] - 2
    assert (table.mean_budget_pct['fixed'] - rule.mean_budget_pct > 2) == saves
    assert table.mean_budget_pct['oracle'] == table.mean_budget_pct.min()


def test_val_freezes_one_rule_that_test_applies_unchanged(tmp_path):
    arms = ['L_range_s42', 'L_range_s43']
    for seed, arm in enumerate(arms):
        for split in ('val', 'test'):
            ladder, _ = toy_ladder(seed=10 * seed + (split == 'test'))
            np.savez(tmp_path / f'{arm}__{split}.npz', **{k: v for k, v in ladder.items() if k != 'stratum'})
    args = Namespace(scores=tmp_path, arms=arms, controls=arms, out=tmp_path / 'analysis')
    stopping.run_val(args)
    frozen = (args.out / 'frozen_policies.json').read_text()
    checks = json.loads((args.out / 'criteria_val.json').read_text())
    assert checks['criterion_1']['met'] and checks['criterion_1']['r8_mean_difference_db'] == 0
    assert checks['criterion_2']['met']
    stopping.run_test(args)
    assert (args.out / 'frozen_policies.json').read_text() == frozen
    assert json.loads((args.out / 'criteria_test.json').read_text())['criterion_3']['met']


def test_val_split_loads_test_rows_only_when_asked():
    rows = [{'split': split, 'tier': 'S', 'anatomy': 'brain', 'cls': 'FLAIR', 'condition': 'brain', 'file': f'{split}.h5'}
            for split in ('train', 'val', 'test')]
    assert [row['file'] for row in _manifest_split_rows(rows)[1]] == ['val.h5']
    assert [row['file'] for row in _manifest_split_rows(rows, val_split='test')[1]] == ['test.h5']
    with pytest.raises(ValueError, match='val_split'):
        _manifest_split_rows(rows, val_split='train')
