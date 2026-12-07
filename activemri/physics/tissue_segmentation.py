"""Soft tissue maps of a fully sampled slice, for echo-train option B (each tissue read with its own echo amplitudes).

v1 is intensity-only: a 1D Gaussian mixture on the log of the coil-RSS image inside the trainer's metric-mask body
region, one component per tissue, the components ordered by mean intensity and matched to the contrast's tissues in
the order the config lists them (darkest first). That order is a per-contrast heuristic (e.g. knee PD: fat and fluid
are both bright, and the bright class is called fat). A better segmentation (SynthSeg for brain, a knee network) can
replace `soft_tissue_maps` as long as it returns maps [B, T, H, W] with sum over T at most 1.
"""
import torch

from activemri.utils.image_processing import ifft_2d_img
from activemri.utils.metric_mask import metric_mask_from_real_kspace

MIXTURE_ITERATIONS = 50
VARIANCE_FLOOR = 1e-4  # in log-intensity squared, so a component cannot collapse onto a few pixels
INTENSITY_FLOOR = 1e-6  # relative to the slice peak, before the log


def gaussian_mixture_1d(values, inside, components, iterations=MIXTURE_ITERATIONS):
    """Responsibilities [B, K, N] of a K-component 1D Gaussian mixture fitted to each row of `values` [B, N] over the
    entries where `inside` [B, N] is True, components ordered by increasing mean. Deterministic: the means start at
    the (k + 0.5) / K quantiles of each row's inside values."""
    weights = inside.to(values.dtype)
    counts = weights.sum(dim=1, keepdim=True).clamp(min=1)
    quantiles = (torch.arange(components, device=values.device, dtype=values.dtype) + 0.5) / components
    filled = torch.where(inside, values, torch.nan)
    means = torch.nan_to_num(torch.nanquantile(filled, quantiles, dim=1).T)  # [B, K]; a row with nothing inside gets zero maps
    spread = ((values - (values * weights).sum(1, keepdim=True) / counts) ** 2 * weights).sum(1, keepdim=True) / counts
    variances = (spread / components ** 2).expand(-1, components).clamp(min=VARIANCE_FLOOR).clone()
    priors = torch.full_like(means, 1.0 / components)
    for _ in range(iterations):
        log_density = (-0.5 * (values[:, None] - means[..., None]) ** 2 / variances[..., None]
                       - 0.5 * torch.log(2 * torch.pi * variances[..., None]) + torch.log(priors[..., None]))
        responsibilities = torch.softmax(log_density, dim=1) * weights[:, None]
        mass = responsibilities.sum(dim=2).clamp(min=1e-8)
        means = (responsibilities * values[:, None]).sum(dim=2) / mass
        variances = ((responsibilities * (values[:, None] - means[..., None]) ** 2).sum(dim=2) / mass).clamp(min=VARIANCE_FLOOR)
        priors = mass / counts
    order = means.argsort(dim=1)
    return responsibilities.gather(1, order[..., None].expand_as(responsibilities))


@torch.no_grad()
def soft_tissue_maps(full_kspace, anatomies, tissue_counts):
    """Soft tissue maps [B, T_max, H, W] of fully sampled k-space [B, C, H, W, 2]: slice b gets `tissue_counts[b]`
    intensity classes (darkest first) inside its metric-mask body region (`anatomies[b]`: 'brain' or 'knee'); the
    remaining channels and everything outside the body are zero."""
    image = ifft_2d_img(torch.view_as_complex(full_kspace.contiguous())).abs().pow(2).sum(dim=1).sqrt()  # [B, H, W]
    body = metric_mask_from_real_kspace(full_kspace, anatomies)[:, 0] > 0.5
    peak = image.flatten(1).amax(dim=1).view(-1, 1, 1)
    log_image = torch.log(image / peak + INTENSITY_FLOOR)
    maps = torch.zeros(image.shape[0], max(tissue_counts), *image.shape[1:], device=image.device)
    for count in set(tissue_counts):
        rows = [i for i, n in enumerate(tissue_counts) if n == count]
        responsibilities = gaussian_mixture_1d(log_image[rows].flatten(1), body[rows].flatten(1), count)
        maps[rows, :count] = responsibilities.view(len(rows), count, *image.shape[1:])
    return maps
