"""sense_mask_method='pre_outline': the filled outline of the calibration RSS (OutlineRule), reaching the model from config."""
from pathlib import Path

import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir

from activemri.reconstructors.SensetivityModel_mc import OutlineRule, SensetivityModel_mc, outline_support
from activemri.training.builders import build_train_config
from activemri.training.trainer import build_model
from activemri.utils.image_processing import ifft_2d_img, root_sum_of_squares
from activemri.utils.metric_mask import _close, _dilate, _disk, _fill_holes, _largest_component

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
SMALL_LOUPE_VARNET = ['recon=varnet', 'recon.num_cascades=1', 'recon.chans=8', 'sampler.sampler_type=loupe_2d',
                      'misc.resolution=[64,64]', 'sampler.accelerations=[8.0]', 'training.num_step=1']


def reference_outline(rss, rule):
    """The rule with metric_mask's GPU-style propagation for hole filling and the largest component."""
    mask = (rss > rule.fraction * rss.amax(dim=(-2, -1), keepdim=True)).unsqueeze(1)
    if rule.close_radius:
        mask = _close(mask, rule.close_radius)
    mask = _largest_component(_fill_holes(mask))
    if rule.dilate_radius:
        mask = _dilate(mask.float(), _disk(rule.dilate_radius, mask.device))
    return mask.float()


def blobs(seed, size=96):
    """Smooth random fields with rings (holes) and separate islands, as calibration RSS images look."""
    generator = torch.Generator().manual_seed(seed)
    noise = torch.rand(4, 1, size // 8, size // 8, generator=generator)
    field = F.interpolate(noise, size=(size, size), mode='bicubic', align_corners=False)[:, 0].clamp(min=0)
    y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing='ij')
    radius = ((y - size / 2) ** 2 + (x - size / 2) ** 2).sqrt()
    field[0] = ((radius > 15) & (radius < 30)).float() + 0.01 * field[0]
    field[1] = ((radius < 10) | ((y - 10).abs() < 4) & ((x - 80).abs() < 4)).float() + 0.01 * field[1]
    return field


def test_scipy_outline_equals_the_metric_mask_propagation():
    for seed in range(5):
        rss = blobs(seed)
        for rule in (OutlineRule(), OutlineRule(0.1, 0, 0), OutlineRule(0.3, 4, 2), OutlineRule(0.6, 8, 0)):
            assert torch.equal(outline_support(rss, rule), reference_outline(rss, rule)), (seed, rule)


def test_outline_fills_a_ring_and_keeps_only_the_largest_island():
    support = outline_support(blobs(0), OutlineRule(0.5, 0, 0))
    assert support[0, 0, 48, 48] == 1  # the ring's hole is filled
    assert support[1, 0, 48, 48] == 1 and support[1, 0, 10, 80] == 0  # the small island is dropped


def test_pre_outline_zeroes_the_maps_outside_the_outline_and_leaves_pre_network_alone():
    torch.manual_seed(0)
    model = SensetivityModel_mc(2, 2, 8, outline_rule=OutlineRule(0.05, 4, 2)).eval()
    kspace = torch.randn(2, 4, 64, 64, dtype=torch.complex64)
    with torch.no_grad():
        outline_maps, outline_mask = model(kspace, mask_method='pre_outline')
        pre_maps, pre_mask = model(kspace, mask_method='pre_network')
        free_maps, _ = model(kspace, mask_method=None)
    centre = torch.zeros_like(kspace)
    centre[..., 27:37, 27:37] = 1
    rss = root_sum_of_squares(ifft_2d_img(kspace * centre, axes=[-1, -2]), coil_dim=1)
    assert torch.equal(outline_mask, outline_support(rss, OutlineRule(0.05, 4, 2)))
    assert torch.equal(outline_maps, free_maps * outline_mask)
    assert torch.equal(pre_mask, (rss > 0.1 * rss.amax(dim=(-2, -1), keepdim=True)).float().unsqueeze(1))
    assert torch.equal(pre_maps, free_maps * pre_mask)


def options_from_yaml(*overrides):
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        return build_train_config(compose('config', overrides=[*SMALL_LOUPE_VARNET, *overrides]))


def test_the_rule_reaches_the_sensitivity_net_from_config():
    default = build_model(options_from_yaml('sampler.sense_mask_method=pre_outline'))
    assert default.sense_mask_method == 'pre_outline'
    assert default.sensetivity_net.outline_rule == OutlineRule(0.05, 8, 4)
    custom = build_model(options_from_yaml('sampler.sense_mask_method=pre_outline', 'sampler.sense_outline_fraction=0.1',
                                           'sampler.sense_outline_close=0', 'sampler.sense_outline_dilate=2'))
    assert custom.sensetivity_net.outline_rule == OutlineRule(0.1, 0, 2)
