"""LOUPE routed by each slice's acquired k-space extent (sampler.extent_routes), and scoring the manifest's test split.

Run with ``.venv/bin/python -m pytest tests/test_extent_routes.py`` from the repo root.

A routed loupe_2d keeps one learned map per listed (columns, rows) acquired span plus one for every other slice, and
picks a slice's map from its own k-space, so the route needs no label (multistep_adaptivity__extent_routed_loupe).
"""
import csv
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from activemri.datasets.fastmri_data import _manifest_split_rows  # noqa: E402
from activemri.models.sequential_sampling import SequentialSampling  # noqa: E402
from activemri.samplers.loupe import extent_route  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / 'configs' / 'datasets' / 'fastmri_local_v1' / 'manifest.csv'
GRID = 320
ROUTE = (198, 320)


def acquired(columns, rows, grid=GRID, first_column=None):
    """[1, 1, grid, grid] mask of a centred `rows` x `columns` acquired block (or one starting at `first_column`)."""
    mask = torch.zeros(1, 1, grid, grid)
    top = (grid - rows) // 2
    left = (grid - columns) // 2 if first_column is None else first_column
    mask[..., top:top + rows, left:left + columns] = 1
    return mask


def test_route_is_one_only_for_the_listed_span():
    valid = torch.cat([acquired(198, 320), acquired(224, 320), acquired(198, 256), acquired(176, 256),
                       acquired(320, 320), acquired(197, 320)])
    assert extent_route(valid, [ROUTE]).tolist() == [1, 0, 0, 0, 0, 0]


def test_span_counts_gaps_inside_the_acquired_block():
    valid = acquired(198, 320)
    valid[..., (GRID - 198) // 2 + 50] = 0
    valid[..., 100, :] = 0
    assert extent_route(valid, [ROUTE]).tolist() == [1]


def test_off_centre_block_routes_by_span_not_position():
    assert extent_route(acquired(198, 320, first_column=0), [ROUTE]).tolist() == [1]


def test_first_matching_route_wins_and_later_routes_get_their_own_index():
    valid = torch.cat([acquired(198, 320), acquired(224, 320), acquired(170, 256)])
    assert extent_route(valid, [ROUTE, (224, 320), ROUTE]).tolist() == [1, 2, 0]


def test_empty_slice_takes_route_zero():
    assert extent_route(torch.zeros(1, 1, GRID, GRID), [ROUTE]).tolist() == [0]


def routed_model(size=64, routes=((30, 64),), **kwargs):
    return SequentialSampling(nn.Identity(), shape=(size, size), sparsity=0.125, sampler_type='loupe_2d', num_step=1,
                              preselect_num=4, recon_type='varnet', budget_over='acquired',
                              extent_routes=[list(route) for route in routes], **kwargs)


def test_routed_loupe_has_one_map_per_route_plus_the_rest():
    model = routed_model()
    assert model.sampler.mask_net.mask.shape[0] == 2
    assert model.sampler.mask_net.num_conditioning_classes == 2


def test_each_slice_reads_its_routes_map_whatever_label_it_carries():
    model = routed_model()
    mask_net = model.sampler.mask_net
    with torch.no_grad():
        mask_net.mask[0].fill_(-0.5)
        mask_net.mask[1].fill_(0.5)
    valid = torch.cat([acquired(30, 64, grid=64), acquired(40, 64, grid=64)])
    old = model._init_mask(torch.zeros(2))
    kspace = torch.zeros(2, 64, 64, 2)
    labels = torch.tensor([0, 1])
    probabilities, *_ = model.sampler.unscaled_probabilities(kspace, old, anatomy_labels=extent_route(valid, [(30, 64)]))
    outside = (1 - old)[:, 0] > 0
    assert torch.all(probabilities[0, 0][outside[0]] > 0.5)
    assert torch.all(probabilities[1, 0][outside[1]] < 0.5)
    _, data, *_ = model.sampler(kspace, old, 40, valid_mask=valid, anatomy_labels=labels.flip(0))
    torch.testing.assert_close(data['prob_mask'], probabilities[0, 0])


def test_routes_refuse_other_samplers_and_anatomy_conditioning():
    with pytest.raises(ValueError, match='loupe_2d'):
        SequentialSampling(nn.Identity(), shape=(64, 64), sparsity=0.125, sampler_type='loupe_1d', num_step=1,
                           preselect_num=4, recon_type='varnet', extent_routes=[[30, 64]])
    with pytest.raises(ValueError, match='anatomy conditioning'):
        routed_model(num_conditioning_classes=2)


def test_routed_sampler_needs_the_acquired_region():
    model = routed_model()
    old = model._init_mask(torch.zeros(1))
    with pytest.raises(ValueError, match='valid_mask'):
        model.sampler(torch.zeros(1, 64, 64, 2), old, 40, valid_mask=None)


def manifest_rows():
    with open(MANIFEST) as f:
        return [row for row in csv.DictReader(f) if row['cls'] == 'FLAIR']


def test_test_split_scores_the_test_rows_and_leaves_val_and_train_alone():
    rows = manifest_rows()
    train_val, val = _manifest_split_rows(rows, 'S')
    train_test, test = _manifest_split_rows(rows, 'S', val_split='test')
    assert train_val == train_test
    assert {row['split'] for row in val} == {'val'} and {row['split'] for row in test} == {'test'}
    assert len(test) == 40 and not {row['file'] for row in test} & {row['file'] for row in val}


def test_val_split_rejects_anything_but_val_or_test():
    with pytest.raises(ValueError, match='val_split'):
        _manifest_split_rows(manifest_rows(), 'S', val_split='train')


def test_hydra_override_reaches_the_train_config():
    from hydra import compose, initialize_config_dir

    from activemri.training.builders import build_train_config
    with initialize_config_dir(config_dir=str(REPO / 'configs'), version_base=None):
        routed = compose('config', overrides=['datasets=fastmri_local_v1_flair', 'sampler.sampler_type=loupe_2d',
                                              'sampler.extent_routes=[[198,320]]'])
        shared = compose('config', overrides=['datasets=fastmri_local_v1_flair', 'sampler.sampler_type=loupe_2d'])
    assert build_train_config(routed).extent_routes == [[198, 320]]
    assert build_train_config(shared).extent_routes == []


def test_only_the_routes_map_gets_a_gradient():
    model = routed_model()
    valid = torch.cat([acquired(30, 64, grid=64), acquired(30, 64, grid=64)])
    old = model._init_mask(torch.zeros(2))
    mask, *_ = model.sampler(torch.zeros(2, 64, 64, 2), old, 40, valid_mask=valid)
    mask.sum().backward()
    gradient = model.sampler.mask_net.mask.grad
    assert gradient[1].abs().sum() > 0 and gradient[0].abs().sum() == 0
