"""Candidate support rules of the training-free screen, on the GPU.

r = RSS of the IFFT of the 10 x 10 k-space centre (the image pre_network thresholds). Rules:
  t0.10 (current)    r > 0.1 max(r): the pre_network support
  t0.10 fill         the same with its holes filled
  f<a> close<c> dil<d>  r > a max(r), binary closing with a disk of radius c px (none if 0), fill holes, keep the largest
                     component, dilate with a disk of radius d px (none if 0)
The frozen outline is f0.05 close8 dil4; the production code (SensetivityModel_mc.outline_support, scipy per slice) is
checked against this torch version on every val slice by screen.py.
"""
import torch
import torch.nn.functional as F

from activemri.utils.image_processing import ifft_2d_img
from activemri.utils.metric_mask import _close, _disk, _fill_holes, _largest_component

CURRENT = 't0.10 (current)'
OUTLINE = 'f0.05 close8 dil4'
TIGHT = 'f0.1 close8 dil4'
KEY_RULES = (CURRENT, 't0.10 fill', TIGHT, OUTLINE, 'f0.075 close0 dil0')
GRID = tuple((fraction, radius, dilation) for fraction in (0.1, 0.075, 0.05, 0.03) for radius in (0, 8)
             for dilation in (0, 4, 8))


def calibration_rss(kspace):
    """kspace: complex [B, C, H, W], centred."""
    centre = torch.zeros_like(kspace)
    h, w = kspace.shape[-2] // 2, kspace.shape[-1] // 2
    centre[..., h - 5:h + 5, w - 5:w + 5] = 1
    return ifft_2d_img(kspace * centre, axes=[-1, -2]).abs().pow(2).sum(dim=1, keepdim=True).sqrt()


def threshold(r, fraction):
    return r > fraction * r.amax(dim=(-2, -1), keepdim=True)


def dilate(mask, radius):
    if radius == 0:
        return mask
    return F.conv2d(mask.float(), _disk(radius, mask.device), padding=radius) > 0


def outline(r, fraction, radius, dilation):
    mask = threshold(r, fraction)
    if radius:
        mask = _close(mask, radius)
    return dilate(_largest_component(_fill_holes(mask)), dilation)


def rule_name(fraction, radius, dilation):
    return f'f{fraction} close{radius} dil{dilation}'


def all_rules(r):
    out = {CURRENT: threshold(r, 0.1), 't0.10 fill': _fill_holes(threshold(r, 0.1))}
    for params in GRID:
        out[rule_name(*params)] = outline(r, *params)
    return out


def trainer_psnr(output, target, region):
    """Per-slice PSNR (dB) in `region`, peak = the slice's target max, as the trainer and the parked scorer."""
    peak = target.amax(dim=(1, 2, 3))
    weights = region.float()
    mse = ((output - target).pow(2) * weights).sum(dim=(1, 2, 3)) / weights.sum(dim=(1, 2, 3)).clamp(min=1)
    return 10 * torch.log10(peak ** 2 / mse.clamp(min=1e-20))


def support_stats(support, trainer, target):
    """area = support / FOV; background_zeroed = share of the FOV outside the metric mask the support zeroes;
    cut_area = metric-mask pixels outside the support / metric-mask pixels; cut_energy = the same for target^2."""
    cut = trainer & ~support
    energy = target.pow(2)
    dims = (1, 2, 3)
    return {'area': support.float().mean(dim=dims),
            'background_zeroed': (~trainer & ~support).float().sum(dim=dims) / (~trainer).float().sum(dim=dims),
            'cut_area': cut.float().sum(dim=dims) / trainer.float().sum(dim=dims),
            'cut_energy': (energy * cut).sum(dim=dims) / (energy * trainer).sum(dim=dims)}
