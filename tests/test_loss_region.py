"""loss.loss_region: whole keeps the L1 over every pixel; metric takes it only inside each slice's metric mask."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir

from activemri.models.sequential_sampling import masked_l1
from activemri.training.builders import build_train_config
from activemri.training.trainer import Sequential_Trainer, build_model

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
SMALL_LOUPE_VARNET = ['recon=varnet', 'recon.num_cascades=1', 'recon.chans=8', 'sampler.sampler_type=loupe_2d',
                      'misc.resolution=[64,64]', 'sampler.accelerations=[8.0]', 'training.num_step=1']
META = {'recon_weight': 1.0, 'kspace_weight': 0.0, 'uncertainty_weight': 0.0, 'anatomy_weight': 0.0}


def options_from_yaml(*overrides):
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        return build_train_config(compose('config', overrides=[*SMALL_LOUPE_VARNET, *overrides]))


def images(seed=0):
    generator = torch.Generator().manual_seed(seed)
    pred = torch.rand(2, 1, 8, 8, generator=generator, requires_grad=True)
    target = torch.rand(2, 8, 8, generator=generator)
    mask = torch.zeros(2, 1, 8, 8)
    mask[0, :, 2:6, 1:7] = 1
    mask[1, :, 0:3, 0:8] = 1
    return pred, target, mask


def test_default_region_is_whole_and_metric_is_one_override_away():
    assert options_from_yaml().loss_region == 'whole'
    assert options_from_yaml('loss.loss_region=metric').loss_region == 'metric'


def test_masked_l1_is_the_mean_error_inside_the_mask_pooled_over_the_batch():
    pred, target, mask = images()
    error = (pred - target.unsqueeze(1)).abs()
    expected = error[mask.bool()].mean()
    assert torch.allclose(masked_l1(pred, target.unsqueeze(1), mask), expected)
    assert torch.allclose(masked_l1(pred, target.unsqueeze(1), torch.ones_like(mask)),
                          F.l1_loss(pred, target.unsqueeze(1)))


def test_pixels_outside_the_mask_get_no_gradient():
    pred, target, mask = images()
    masked_l1(pred, target.unsqueeze(1), mask).backward()
    assert torch.count_nonzero(pred.grad[~mask.bool()]) == 0
    assert torch.count_nonzero(pred.grad[mask.bool()]) == int(mask.sum())


def model_loss(target_dict, loss_type='l1'):
    model = build_model(options_from_yaml())
    pred, target, mask = images()
    pred_dict = {'output': pred, 'zero_filled_recon': [None]}
    return model.loss(pred_dict, {'target': target, 'kspace': None, **target_dict}, META, loss_type)[0], pred, target, mask


def test_model_loss_without_a_mask_is_the_whole_image_l1():
    loss, pred, target, _ = model_loss({})
    assert torch.equal(loss, F.l1_loss(pred, target.unsqueeze(1)))


def test_model_loss_with_a_mask_is_the_masked_l1():
    *_, mask = images()
    loss, pred, target, _ = model_loss({'loss_mask': mask})
    assert torch.equal(loss, masked_l1(pred, target.unsqueeze(1), mask))


def test_a_restricted_loss_refuses_other_loss_types():
    *_, mask = images()
    with pytest.raises(ValueError):
        model_loss({'loss_mask': mask}, loss_type='ssim')


def trainer_stub(loss_region):
    mask = torch.ones(1, 1, 4, 4)
    return SimpleNamespace(options=SimpleNamespace(loss_region=loss_region, pseudo_target=False),
                           _metric_mask=lambda batch: mask, _anatomy_labels=lambda batch: None), mask


@pytest.mark.parametrize('loss_region, has_mask', [('whole', False), ('metric', True)])
def test_target_dict_carries_the_metric_mask_only_for_the_metric_region(loss_region, has_mask):
    stub, mask = trainer_stub(loss_region)
    target_dict = Sequential_Trainer._target_dict(stub, {}, torch.zeros(1, 4, 4), None)
    assert ('loss_mask' in target_dict) == has_mask
    if has_mask:
        assert target_dict['loss_mask'] is mask


def test_options_pickled_before_the_field_existed_use_the_whole_image():
    stub, _ = trainer_stub('whole')
    stub.options = SimpleNamespace(pseudo_target=False)
    assert 'loss_mask' not in Sequential_Trainer._target_dict(stub, {}, torch.zeros(1, 4, 4), None)


def test_unknown_region_is_rejected():
    stub, _ = trainer_stub('background')
    with pytest.raises(ValueError):
        Sequential_Trainer._target_dict(stub, {}, torch.zeros(1, 4, 4), None)
