"""loss.cascade_weight: a loss on every VarNet cascade's image but the last, each decoded as the output is.

reports/sense_mask__cascade_supervision_r8/proposal.md. The default (0) must leave the forward and the loss as they were.
"""
import copy
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra import compose, initialize_config_dir

from activemri.models.sequential_sampling import SequentialSampling, masked_l1
from activemri.reconstructors.VarNet import VarNet
from activemri.training.builders import build_train_config
from activemri.utils.image_processing import fft_2d_img, ifft_2d_img

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
META = {'recon_weight': 1.0, 'kspace_weight': 0.0, 'uncertainty_weight': 0.0, 'anatomy_weight': 0.0}
CASCADES = 3
DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


def scan(batch=2, coils=4, size=32, seed=0, device='cpu', dtype=torch.complex64):
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(batch, coils, size, size, dtype=torch.complex64, generator=generator)
    maps = torch.randn(batch, coils, size, size, dtype=torch.complex64, generator=generator)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    kspace = torch.fft.fftshift(torch.fft.fft2(images, norm='ortho'), dim=(-2, -1))
    mask = (torch.rand(batch, 1, size, size, generator=generator) < 0.3).float()
    return kspace.to(device, dtype), maps.to(device, dtype), mask.to(device)


def varnet(fused, device, cascades=CASCADES, dtype=torch.float32):
    torch.manual_seed(0)
    return VarNet(num_cascades=cascades, chans=8, pools=2, fused_coil_ops=fused).to(device, dtype)


def truncated(net, cascades):
    short = copy.deepcopy(net)
    short.cascades = nn.ModuleList(list(short.cascades)[:cascades])
    return short


@pytest.mark.parametrize('device', DEVICES)
def test_each_cascade_image_is_the_output_of_the_network_cut_after_that_cascade(device):
    kspace, maps, mask = scan(device=device)
    net = varnet(fused=device == 'cuda', device=device)
    images = []
    with torch.no_grad():
        output = net(kspace * mask, maps, mask, cascade_images=images)
        assert torch.equal(output, net(kspace * mask, maps, mask))
        assert len(images) == CASCADES - 1
        for index, image in enumerate(images):
            assert torch.equal(image, truncated(net, index + 1)(kspace * mask, maps, mask)), f'cascade {index + 1}'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the fused kernels run on the GPU')
def test_fused_and_eager_cascade_images_and_gradients_agree_in_float64():
    kspace, maps, mask = scan(device='cuda', dtype=torch.complex128)
    results = []
    for fused in (False, True):
        net = varnet(fused, 'cuda', dtype=torch.float64)
        leaf_maps, leaf_mask = maps.clone().requires_grad_(True), mask.double().requires_grad_(True)
        images = []
        output = net(kspace * leaf_mask, leaf_maps, leaf_mask, cascade_images=images)
        loss = sum(image.abs().square().mean() for image in images) + output.abs().mean()
        loss.backward()
        grads = torch.cat([p.grad.flatten() for p in net.parameters()])
        results.append((torch.cat([image.flatten() for image in images]), grads, leaf_maps.grad, leaf_mask.grad))
    for name, eager, fused in zip(('images', 'weight grads', 'map grads', 'mask grads'), *results):
        relative = ((fused - eager).norm() / eager.norm()).item()
        assert relative < 1e-12, f'{name}: relative difference {relative:.2e}'


def test_default_weight_is_zero_and_one_override_sets_it():
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        assert build_train_config(compose('config')).cascade_loss_weight == 0.0
        assert build_train_config(compose('config', overrides=['loss.cascade_weight=1'])).cascade_loss_weight == 1.0


def model(weight, size=32):
    return SequentialSampling(varnet(fused=False, device='cpu'), shape=(size, size), sparsity=0.25,
                              sampler_type='loupe_2d', num_step=1, preselect_num=4, recon_type='varnet',
                              sense_mask_method=None, cascade_loss_weight=weight)


def model_inputs(size=32):
    _, maps, _ = scan(size=size)
    image = torch.randn(2, 1, size, size, dtype=torch.complex64, generator=torch.Generator().manual_seed(3))
    kspace = fft_2d_img(image * maps)
    target = ifft_2d_img(kspace).abs().pow(2).sum(dim=1, keepdim=True).sqrt()
    loss_mask = (target > target.mean()).float()
    return target, torch.view_as_real(kspace), maps, loss_mask


def forward(net, seed=0):
    target, kspace, maps, loss_mask = model_inputs()
    torch.manual_seed(seed)
    return net(target, kspace, sense_maps=maps), target, loss_mask


def test_training_forward_decodes_every_cascade_but_the_last_as_the_output():
    net = model(1.0).train()
    pred, target, _ = forward(net)
    outputs = pred['cascade_outputs']
    assert len(outputs) == CASCADES - 1
    assert all(image.shape == pred['output'].shape and image.dtype == pred['output'].dtype for image in outputs)
    assert all(image.requires_grad for image in outputs)


def test_loss_adds_the_weighted_mean_of_the_cascade_losses():
    weight = 0.5
    net = model(weight).train()
    pred, target, loss_mask = forward(net)
    target_dict = {'target': target.squeeze(1), 'kspace': None, 'loss_mask': loss_mask}
    loss, log = net.loss(pred, target_dict, META, 'l1')
    final = masked_l1(pred['output'], target, loss_mask)
    cascades = torch.stack([masked_l1(image, target, loss_mask) for image in pred['cascade_outputs']])
    torch.testing.assert_close(loss, final + weight * cascades.mean(), rtol=0, atol=0)
    assert log['Cascade Losses'] == pytest.approx(cascades.tolist())

    whole = net.loss(pred, {'target': target.squeeze(1), 'kspace': None}, META, 'l1')[0]
    expected = F.l1_loss(pred['output'], target) + weight * torch.stack(
        [F.l1_loss(image, target) for image in pred['cascade_outputs']]).mean()
    torch.testing.assert_close(whole, expected, rtol=0, atol=0)


def test_off_by_default_and_in_evaluation():
    pred, *_ = forward(model(0.0).train())
    assert pred['cascade_outputs'] is None
    with torch.no_grad():
        pred, *_ = forward(model(1.0).eval())
    assert pred['cascade_outputs'] is None


def test_weight_zero_leaves_the_forward_and_loss_unchanged():
    reference, target, loss_mask = forward(model(0.0).train())
    flagged, *_ = forward(model(1.0).train())
    assert torch.equal(reference['output'], flagged['output'])
    target_dict = {'target': target.squeeze(1), 'kspace': None, 'loss_mask': loss_mask}
    loss, log = model(0.0).loss(reference, target_dict, META, 'l1')
    assert torch.equal(loss, masked_l1(reference['output'], target, loss_mask))
    assert 'Cascade Losses' not in log


def test_refuses_a_multistep_or_non_varnet_model():
    with pytest.raises(ValueError):
        SequentialSampling(varnet(False, 'cpu'), shape=(32, 32), sparsity=0.25, sampler_type='loupe_2d', num_step=2,
                           preselect_num=4, recon_type='varnet', sense_mask_method=None, cascade_loss_weight=1.0)
    with pytest.raises(ValueError):
        SequentialSampling(nn.Identity(), shape=(32, 32), sparsity=0.25, sampler_type='loupe_2d', num_step=1,
                           preselect_num=4, recon_type='unet', sense_mask_method=None, cascade_loss_weight=1.0)


def test_refuses_other_loss_types():
    net = model(1.0).train()
    pred, target, _ = forward(net)
    with pytest.raises(ValueError):
        net.loss(pred, {'target': target.squeeze(1), 'kspace': None}, META, 'ssim')
