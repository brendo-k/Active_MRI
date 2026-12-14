"""Selection rules of multistep_adaptivity__spaced_deterministic_draw: blue_noise, capped and capped_pair.

Run with ``.venv/bin/python -m pytest tests/test_selection_rules.py`` from the repo root.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from activemri.samplers.sampler import Sampler  # noqa: E402
from activemri.training.trainer import Sequential_Trainer  # noqa: E402
from activemri.utils.blue_noise import blue_noise_thresholds, shifted  # noqa: E402
from activemri.utils.mask_binarization import capped_probabilities, topk_per_slice  # noqa: E402
from activemri.utils.multistep import FIXED_DRAW, selection_thresholds  # noqa: E402
from tests.test_multistep_sampling import LABELS, SIZE, data, model  # noqa: E402

GRID = 32


def adjacent_pairs(mask):
    return float((mask * torch.roll(mask, 1, -1)).sum() + (mask * torch.roll(mask, 1, -2)).sum())


def loupe(selection, **kwargs):
    torch.manual_seed(0)
    return Sampler(sampler_type="loupe_2d", shape=(GRID, GRID), slope=5, selection=selection, **kwargs)


def test_blue_noise_thresholds_are_each_rank_once_and_space_a_sparse_level():
    thresholds = blue_noise_thresholds((GRID, GRID))
    count = GRID * GRID
    assert torch.allclose(thresholds.flatten().sort().values, (torch.arange(count) + 0.5) / count)
    sparse = (thresholds < 0.1).float()
    assert adjacent_pairs(sparse) == 0
    assert adjacent_pairs((torch.rand(GRID, GRID, generator=torch.Generator().manual_seed(0)) < 0.1).float()) > 0
    assert torch.equal(blue_noise_thresholds((GRID, GRID)), thresholds)


def test_shifted_rolls_each_slice_with_wrap():
    thresholds = blue_noise_thresholds((GRID, GRID))
    maps = shifted(thresholds, torch.tensor([[0, 0], [3, 5]]))
    assert torch.equal(maps[0, 0], thresholds)
    assert torch.equal(maps[1, 0], torch.roll(thresholds, (3, 5), dims=(0, 1)))


def test_blue_noise_loupe_is_fixed_in_evaluation_and_shifts_in_training():
    sampler = loupe("blue_noise")
    kspace, old_mask = torch.randn(2, GRID, GRID, 2), torch.zeros(2, 1, GRID, GRID)
    sampler.eval()
    first, *_ = sampler(kspace, old_mask, budget=100)
    second, *_ = sampler(kspace, old_mask, budget=100)
    assert torch.equal(first, second) and torch.equal(first[0], first[1])
    sampler.train()
    torch.manual_seed(1)
    drawn, *_ = sampler(kspace, old_mask, budget=100)
    assert not torch.equal(drawn[0], drawn[1])


def test_blue_noise_keeps_the_coin_flip_mean_and_fewer_neighbours():
    sampler = loupe("blue_noise").train()
    white = loupe("bernoulli").train()
    kspace, old_mask = torch.randn(64, GRID, GRID, 2), torch.zeros(64, 1, GRID, GRID)
    torch.manual_seed(2)
    blue, *_ = sampler(kspace, old_mask, budget=150)
    coin, *_ = white(kspace, old_mask, budget=150)
    assert blue.mean(0).sum().item() == pytest.approx(coin.mean(0).sum().item(), rel=0.03)
    assert adjacent_pairs(blue) < 0.5 * adjacent_pairs(coin)


def test_capped_probabilities_meet_the_budget_reach_one_and_ignore_a_uniform_shift():
    scores = torch.randn(2, 1, 8, 8)
    scores[0, 0, 0, 0] = 50.0
    available = torch.ones(2, 1, 8, 8)
    available[1, ..., :2] = 0
    budget = torch.tensor([10.0, 6.0])
    p = capped_probabilities(scores, budget, available, temperature=1.0)
    assert torch.allclose(p.flatten(1).sum(1), budget, atol=1e-4)
    assert p[0, 0, 0, 0].item() == pytest.approx(1.0, abs=1e-6)
    assert p[1, ..., :2].eq(0).all()
    assert torch.allclose(capped_probabilities(scores + 3.0, budget, available, 1.0), p, atol=1e-5)
    leaf = scores.clone().requires_grad_(True)
    capped_probabilities(leaf, budget, available, 1.0).sum().backward()
    assert leaf.grad.abs().max().item() < 1e-4  # the expected count is pinned to the budget


def test_topk_per_slice_takes_each_slices_own_count_within_its_available_locations():
    scores = torch.randn(2, 1, 8, 8)
    available = torch.ones(2, 1, 8, 8)
    available[1, ..., :4] = 0
    chosen = topk_per_slice(scores, torch.tensor([5.0, 3.0]), available)
    assert chosen.flatten(1).sum(1).tolist() == [5.0, 3.0]
    assert chosen[1, ..., :4].eq(0).all()
    assert torch.equal(chosen[0].flatten() > 0, scores[0].flatten() >= scores[0].flatten().topk(5).values[-1])


def test_capped_loupe_takes_the_exact_top_k_in_evaluation_and_draws_with_a_gradient_in_training():
    sampler = loupe("capped")
    kspace, old_mask = torch.randn(1, GRID, GRID, 2), torch.zeros(1, 1, GRID, GRID)
    sampler.eval()
    mask, *_ = sampler(kspace, old_mask, budget=100)
    assert mask.sum().item() == 100
    logits = sampler.mask_net.mask.detach().view(GRID, GRID)
    assert torch.equal(mask[0, 0] > 0, logits >= logits.flatten().topk(100).values[-1])
    sampler.train()
    drawn, *_ = sampler(kspace, old_mask, budget=100)
    (drawn * torch.randn_like(drawn)).sum().backward()
    assert sampler.mask_net.mask.grad.abs().sum() > 0


def test_capped_pair_with_a_zero_kernel_is_capped_and_a_repelling_kernel_spaces_the_samples():
    capped, pair = loupe("capped").eval(), loupe("capped_pair", pair_kernel_size=3).eval()
    kspace, old_mask = torch.randn(1, GRID, GRID, 2), torch.zeros(1, 1, GRID, GRID)
    assert torch.equal(capped(kspace, old_mask, budget=80)[0], pair(kspace, old_mask, budget=80)[0])
    assert adjacent_pairs(capped(kspace, old_mask, budget=80)[0]) > 0
    with torch.no_grad():
        pair.pair_kernel.fill_(100.0)
    pair.pair_rounds = 80
    spaced, *_ = pair(kspace, old_mask, budget=80)
    assert spaced.sum().item() == 80 and adjacent_pairs(spaced) == 0


def test_capped_pair_random_draws_take_the_budget_with_a_fresh_map_per_round():
    pair = loupe("capped_pair").eval()
    kspace, old_mask = torch.randn(4, GRID, GRID, 2), torch.zeros(4, 1, GRID, GRID)
    thresholds = selection_thresholds(pair, 1234, [0, 1, 2, 3], 1, (GRID, GRID))
    assert thresholds[0].shape == (4, pair.pair_rounds, GRID, GRID) and pair.draw_at_eval
    mask, *_ = pair(kspace, old_mask, budget=200, threshold=thresholds[0])
    assert mask.sum((1, 2, 3)).mean().item() == pytest.approx(200, rel=0.1)
    with pytest.raises(ValueError, match="own U"):
        pair(kspace, old_mask, budget=200, threshold=thresholds[0][:, :1])


def test_capped_pair_kernel_gets_a_gradient_in_training():
    sampler = loupe("capped_pair").train()
    old_mask = torch.zeros(2, 1, GRID, GRID)
    old_mask[..., :4, :4] = 1
    mask, *_ = sampler(torch.randn(2, GRID, GRID, 2), old_mask, budget=100)
    (mask * torch.randn_like(mask)).sum().backward()
    assert sampler.pair_kernel.grad.abs().sum() > 0


def test_the_trainer_anneals_the_temperature_geometrically_then_holds_it():
    sampler = loupe("capped")
    trainer = SimpleNamespace(model=SimpleNamespace(sampler=sampler),
                              options=SimpleNamespace(selection='capped', capped_tau_start=1.0, capped_tau_end=0.01,
                                                      capped_tau_epochs=10))
    for epoch, expected in ((0, 1.0), (5, 0.1), (10, 0.01), (50, 0.01)):
        Sequential_Trainer._anneal_selection_temperature(trainer, epoch)
        assert sampler.selection_temperature.item() == pytest.approx(expected, rel=1e-5)


def test_the_new_rules_refuse_samplers_they_do_not_cover():
    with pytest.raises(ValueError):
        Sampler(sampler_type="conv_2d", shape=(GRID, GRID), selection="blue_noise")
    with pytest.raises(ValueError):
        Sampler(sampler_type="loupe_2d", shape=(GRID, GRID), selection="capped", mask_draws=2)


def test_selection_thresholds_follow_the_rule():
    blue, capped, white = loupe("blue_noise"), loupe("capped"), loupe("bernoulli")
    fixed = selection_thresholds(blue, FIXED_DRAW, [3, 4], 2, (GRID, GRID))
    assert len(fixed) == 2 and fixed[0] is fixed[1] and torch.equal(fixed[0][0, 0], blue.blue_noise)
    again = selection_thresholds(blue, 1234, [3, 4], 2, (GRID, GRID))
    assert torch.equal(again[0], selection_thresholds(blue, 1234, [3, 4], 2, (GRID, GRID))[0])
    assert not torch.equal(again[0][0], again[0][1])
    assert selection_thresholds(capped, FIXED_DRAW, [3], 2, (GRID, GRID)) is None and not capped.draw_at_eval
    assert selection_thresholds(capped, 1234, [3], 2, (GRID, GRID)) is not None and capped.draw_at_eval
    with pytest.raises(ValueError):
        selection_thresholds(white, FIXED_DRAW, [3], 2, (GRID, GRID))


def test_seqmri_blue_noise_trajectory_is_fixed_in_evaluation_and_meets_the_budget():
    sampling_model = model(sampler_type='seqmri_2d', num_step=4, sampler_chans=4, sampler_depth=2,
                           selection='blue_noise').eval()
    kspace, maps, _ = data()
    with torch.no_grad():
        first, _ = sampling_model.sample_trajectory(kspace, LABELS, sense_maps=maps)
        second, _ = sampling_model.sample_trajectory(kspace, LABELS, sense_maps=maps)
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    assert all((after >= before).all() and (after > before).any() for before, after in zip(first, first[1:]))
    assert first[-1].shape == (2, 1, SIZE, SIZE)


def test_nested_blue_noise_steps_meet_each_budget_and_fill_the_earlier_gaps():
    from activemri.utils.blue_noise import nested_step_threshold
    base = blue_noise_thresholds((GRID, GRID))[None, None]
    taken, consumed = torch.zeros_like(base), torch.zeros_like(base)
    for _ in range(4):
        p = torch.full_like(base, 0.05 * GRID * GRID) / (1 - taken).sum() * (1 - taken)
        new = (p > nested_step_threshold(base, consumed)).float() * (1 - taken)
        assert new.sum().item() == pytest.approx(0.05 * GRID * GRID, rel=0.1)
        taken, consumed = taken + new, consumed + p * (1 - consumed)
    assert adjacent_pairs(taken[0, 0]) <= 0.2 * adjacent_pairs((torch.rand(GRID, GRID, generator=torch.Generator().manual_seed(3)) < 0.2).float())


def test_blue_noise_takes_exactly_the_budget_even_when_p_follows_the_thresholds():
    sampler = loupe("blue_noise").eval()
    old_mask = torch.zeros(2, 1, GRID, GRID)
    with torch.no_grad():  # high p where the threshold map is low: an independent draw's count would overshoot
        sampler.mask_net.mask.copy_((1 - sampler.blue_noise).view_as(sampler.mask_net.mask))
    mask, *_ = sampler(torch.randn(2, GRID, GRID, 2), old_mask, budget=torch.tensor([100.0, 60.0]))
    assert mask.flatten(1).sum(1).tolist() == [100.0, 60.0]


def test_seqmri_blue_noise_steps_take_exactly_their_budgets():
    sampling_model = model(sampler_type='seqmri_2d', num_step=4, sampler_chans=4, sampler_depth=2,
                           selection='blue_noise').eval()
    kspace, maps, _ = data()
    with torch.no_grad():
        masks, _ = sampling_model.sample_trajectory(kspace, LABELS, sense_maps=maps)
        calibration, valid = sampling_model._initial_masks(kspace)
        budget = (sampling_model.mask_budget(calibration, valid) / 4).round()
    for before, after in zip([calibration] + masks[:-1], masks):
        assert torch.equal((after - before).flatten(1).sum(1), budget)
