"""Port of the original SeqMRI models (root commit cf503ae) to torch.fft, 2D point sampling only.

Sources, kept line-for-line in behaviour:
- activemri/baselines/loupe_codes/layers.py: ConvBlock, ProbMask, RescaleProbMap, ThresholdRandomMaskSigmoidV1
- activemri/baselines/loupe_codes/reconstructors.py: LOUPEUNet
- activemri/baselines/loupe_codes/samplers.py: LOUPESampler (2D, preselect)
- activemri/baselines/loupe.py: LOUPE
- activemri/baselines/sequential_sampling_codes/sampler2d.py: Sampler2D
- activemri/baselines/differential_sampler.py: Sampler, SequentialUnet
- activemri/envs/util.py: SSIMLoss, compute_ssim_torch

Tensors follow the original layout: k-space NHW2 (real/imag last) with DC at index [0, 0] (ifftshifted),
images NCHW, masks N1HW. FFTs are unnormalised forward / 1/N inverse, as torch.fft/torch.ifft with normalized=False.
"""
import torch
from torch import nn
from torch.autograd import Function
from torch.nn import functional as F


def fft2(data):
    return torch.view_as_real(torch.fft.fft2(torch.view_as_complex(data.contiguous()), dim=(-2, -1)))


def ifft2(data):
    return torch.view_as_real(torch.fft.ifft2(torch.view_as_complex(data.contiguous()), dim=(-2, -1)))


def fftshift(x, dim):
    return torch.roll(x, [x.shape[d] // 2 for d in dim], dim)


def ifftshift(x, dim):
    return torch.roll(x, [(x.shape[d] + 1) // 2 for d in dim], dim)


def complex_abs(data):
    return (data ** 2).sum(dim=-1).sqrt()


def real_image_kspace(image):
    """FFT of a real one-channel image NCHW, as the original: cat zero imaginary, ifftshift, fft. Returns NHW2."""
    image = torch.cat([image, torch.zeros_like(image)], dim=1).permute(0, 2, 3, 1)
    return fft2(ifftshift(image, dim=(1, 2)))


def zero_filled_image(masked_kspace):
    """fftshift(ifft2(k)) as NCHW with 2 channels (real, imag)."""
    return fftshift(ifft2(masked_kspace), dim=(1, 2)).permute(0, 3, 1, 2)


class ConvBlock(nn.Module):
    def __init__(self, in_chans, out_chans, drop_prob):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_chans, out_chans, kernel_size=3, padding=1),
            nn.InstanceNorm2d(out_chans),
            nn.ReLU(),
            nn.Dropout2d(drop_prob),
            nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1),
            nn.InstanceNorm2d(out_chans),
            nn.ReLU(),
            nn.Dropout2d(drop_prob),
        )

    def forward(self, x):
        return self.layers(x)


class _UNetBody(nn.Module):
    def __init__(self, in_chans, out_chans, chans, num_pool_layers, drop_prob):
        super().__init__()
        self.down_sample_layers = nn.ModuleList([ConvBlock(in_chans, chans, drop_prob)])
        ch = chans
        for _ in range(num_pool_layers - 1):
            self.down_sample_layers += [ConvBlock(ch, ch * 2, drop_prob)]
            ch *= 2
        self.conv = ConvBlock(ch, ch, drop_prob)
        self.up_sample_layers = nn.ModuleList()
        for _ in range(num_pool_layers - 1):
            self.up_sample_layers += [ConvBlock(ch * 2, ch // 2, drop_prob)]
            ch //= 2
        self.up_sample_layers += [ConvBlock(ch * 2, ch, drop_prob)]
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch // 2, kernel_size=1),
            nn.Conv2d(ch // 2, out_chans, kernel_size=1),
            nn.Conv2d(out_chans, out_chans, kernel_size=1),
        )

    def body(self, output):
        stack = []
        for layer in self.down_sample_layers:
            output = layer(output)
            stack.append(output)
            output = F.max_pool2d(output, kernel_size=2)
        output = self.conv(output)
        for layer in self.up_sample_layers:
            skip = stack.pop()
            output = F.interpolate(output, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            output = layer(torch.cat([output, skip], dim=1))
        return self.conv2(output)


class LOUPEUNet(_UNetBody):
    """Complex zero-filled image (2 channels) -> real image: residual over |zero-filled|."""

    def __init__(self, in_chans=2, out_chans=1, chans=64, num_pool_layers=4, drop_prob=0.0):
        super().__init__(in_chans, out_chans, chans, num_pool_layers, drop_prob)
        nn.init.normal_(self.conv2[-1].weight, mean=0, std=0.001)
        self.conv2[-1].bias.data.fill_(0)

    def forward(self, x):
        return self.body(x)[:, :1] + torch.norm(x, dim=1, keepdim=True)


class Sampler2D(_UNetBody):
    """5-channel input (pred k-space re/im, measured k-space re/im, mask) -> next-step scores, 0 on sampled points."""

    def __init__(self, fixed_input=False, shape=(128, 128)):
        super().__init__(5, 1, 64, 4, 0.0)
        self.fixed_input = fixed_input
        if fixed_input:
            self.fixed_input_tensor = nn.Parameter(torch.randn(size=[1, 5, *shape]), requires_grad=False)

    def forward(self, x, mask):
        x = torch.cat([x.permute(0, 3, 1, 2), mask], dim=1)
        if self.fixed_input:
            x = self.fixed_input_tensor
        out = F.softplus(self.body(x))
        out = out / torch.max(out.reshape(out.shape[0], -1), dim=1)[0].reshape(-1, 1, 1, 1)
        return out * (1 - mask)


def rescale_prob_map(batch_x, sparsity):
    """RescaleProbMap: per example, scale x (or 1 - x) so that its mean is `sparsity`."""
    xbar = batch_x.reshape(batch_x.shape[0], -1).mean(dim=1).reshape(-1, *([1] * (batch_x.dim() - 1)))
    r = sparsity / xbar
    beta = (1 - sparsity) / (1 - xbar)
    le = torch.le(r, 1).float()
    return le * batch_x * r + (1 - le) * (1 - (1 - batch_x) * beta)


class ThresholdRandomMaskSigmoidV1(Function):
    """Bernoulli draw x > u, redrawn per example until the drawn fraction is within 1e-3 of mean(x);
    backward is the derivative of sigmoid(10 (x - u))."""

    @staticmethod
    def forward(ctx, input):
        probs, results = [], []
        for i in range(len(input)):
            x = input[i:i + 1]
            for _ in range(1001):
                prob = torch.rand_like(x)
                result = (x > prob).float()
                if torch.isclose(result.mean(), x.mean(), atol=1e-3):
                    break
            else:
                raise RuntimeError(f'no draw matched the budget: {x.mean().item():.5f}')
            probs.append(prob)
            results.append(result)
        prob = torch.cat(probs, dim=0)
        ctx.save_for_backward(input, prob)
        return torch.cat(results, dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        slope = 10
        input, prob = ctx.saved_tensors
        e = torch.exp(-slope * (input - prob))
        return slope * e / (e + 1) ** 2 * grad_output


binarize = ThresholdRandomMaskSigmoidV1.apply


def turn_centred_maps(maps, angles, mode='bilinear'):
    """Turn ifftshifted maps NHW by degrees (N,), as scipy.ndimage.rotate(centred map, angle, reshape=False, order=1,
    mode='nearest') turns them: bilinear, about the array centre, edges repeated. Differentiable in `maps`.
    mode='nearest' copies the nearest value instead, which does not blur."""
    n, h, w = maps.shape
    rad = torch.deg2rad(angles.to(maps))
    y, x = torch.meshgrid(torch.arange(h, device=maps.device) - (h - 1) / 2,
                          torch.arange(w, device=maps.device) - (w - 1) / 2, indexing='ij')
    cos, sin = torch.cos(rad)[:, None, None], torch.sin(rad)[:, None, None]
    source_y, source_x = cos * y + sin * x, -sin * y + cos * x
    grid = torch.stack([source_x * 2 / (w - 1), source_y * 2 / (h - 1)], dim=-1)
    turned = F.grid_sample(fftshift(maps, (1, 2))[:, None], grid, mode=mode, padding_mode='border',
                           align_corners=True)
    return ifftshift(turned[:, 0], (1, 2))


class SharedThresholdMask(Function):
    """ThresholdRandomMaskSigmoidV1 for per-slice maps with one threshold field for the whole batch (as LOUPE's single
    map shares one draw), redrawn until the batch's drawn fraction is within 1e-3 of its mean probability."""

    @staticmethod
    def forward(ctx, input):
        for _ in range(1001):
            prob = torch.rand_like(input[:1]).expand_as(input)
            result = (input > prob).float()
            if torch.isclose(result.mean(), input.mean(), atol=1e-3):
                break
        else:
            raise RuntimeError(f'no draw matched the budget: {input.mean().item():.5f}')
        ctx.save_for_backward(input, prob)
        return result

    backward = ThresholdRandomMaskSigmoidV1.backward


def corner_square(shape, preselect_num, device=None):
    """The centred preselect_num x preselect_num square in ifftshifted layout (four corner blocks), 1HW bool."""
    half = preselect_num // 2
    square = torch.zeros(shape, dtype=torch.bool, device=device)
    for rows in (slice(None, half), slice(-half, None)):
        for cols in (slice(None, half), slice(-half, None)):
            square[rows, cols] = True
    return square


class ProbMask(nn.Module):
    def __init__(self, shape, slope=5, preselect_num=0):
        super().__init__()
        self.slope = slope
        eps = 1e-2
        temp = torch.zeros(shape).uniform_(eps, 1 - eps)
        logits = (-torch.log(1. / temp - 1.) / slope).reshape(1, *shape, 1)
        if preselect_num:
            logits[0, :, :, 0][corner_square(shape, preselect_num)] = -1e2
        self.mask = nn.Parameter(logits)

    def forward(self):
        return torch.sigmoid(self.slope * self.mask)  # 1HW1


class LOUPE(nn.Module):
    """One learned probability map + U-Net. sparsity excludes the preselected centre."""

    def __init__(self, shape=(128, 128), acceleration=8, preselect_num=16, slope=5):
        super().__init__()
        self.shape = tuple(shape)
        self.preselect_num = preselect_num
        self.sparsity = 1.0 / acceleration - preselect_num ** 2 / (shape[0] * shape[1])
        self.gen_mask = ProbMask(self.shape, slope, preselect_num)
        self.reconstructor = LOUPEUNet()

    def prob_map(self):
        return self.gen_mask()  # 1HW1, before rescaling

    def draw(self, batch_size, prob_map=None, per_example=False):
        """Binary mask NHW1 including the centre. As in the original, one draw is shared by the whole batch unless
        per_example (scoring) or prob_map has one map per example (NHW1)."""
        prob = self.prob_map() if prob_map is None else prob_map
        if per_example and prob.shape[0] == 1:
            prob = prob.expand(batch_size, *self.shape, 1)
        mask = binarize(rescale_prob_map(prob, self.sparsity))
        centre = corner_square(self.shape, self.preselect_num, mask.device)
        mask = torch.where(centre[None, :, :, None], torch.ones_like(mask), mask)
        return mask.expand(batch_size, *self.shape, 1)

    def forward(self, kspace, prob_map=None, per_example=False):
        mask = self.draw(kspace.shape[0], prob_map, per_example)
        masked = mask * kspace
        recon = self.reconstructor(zero_filled_image(masked))
        return {'output': [recon.norm(dim=1, keepdim=True)], 'mask': mask.permute(0, 3, 1, 2), 'step_scores': []}


class TurnedLOUPE(LOUPE):
    """LOUPE whose one learned map is turned by turn_sign x each slice's known tilt before the draw. The preselected
    centre is cleared after the turn, so the map has no hole that would turn with it."""

    def __init__(self, turn_sign, shape=(128, 128), acceleration=8, preselect_num=16, slope=5):
        super().__init__(shape, acceleration, preselect_num, slope)
        self.gen_mask = ProbMask(self.shape, slope, preselect_num=0)
        self.turn_sign = turn_sign

    def turned_prob_map(self, angles):
        """NHW1 for tilts in degrees (N,), 0 in the preselected centre."""
        base = self.prob_map()[..., 0].expand(len(angles), *self.shape)
        turned = turn_centred_maps(base, self.turn_sign * angles)
        centre = corner_square(self.shape, self.preselect_num, turned.device)
        return turned.masked_fill(centre, 0)[..., None]

    def forward(self, kspace, angles):
        mask = SharedThresholdMask.apply(rescale_prob_map(self.turned_prob_map(angles), self.sparsity))
        centre = corner_square(self.shape, self.preselect_num, mask.device)
        mask = torch.where(centre[None, :, :, None], torch.ones_like(mask), mask)
        recon = self.reconstructor(zero_filled_image(mask * kspace))
        return {'output': [recon.norm(dim=1, keepdim=True)], 'mask': mask.permute(0, 3, 1, 2), 'step_scores': []}


class SequentialUnet(nn.Module):
    """SeqMRI: preselect the centre, reconstruct, then num_step times: score with Sampler2D, draw budget/num_step
    new points, reconstruct. Mask detached between steps; reconstructions are not."""

    def __init__(self, shape=(128, 128), acceleration=8, preselect_num=16, num_step=4, fixed_input=False):
        super().__init__()
        self.shape = tuple(shape)
        self.num_step = num_step
        self.preselect_num = preselect_num
        sparsity = 1.0 / acceleration - preselect_num ** 2 / (shape[0] * shape[1])
        self.budget = sparsity * shape[0] * shape[1]
        self.reconstructor = LOUPEUNet()
        self.mask_net = Sampler2D(fixed_input=fixed_input, shape=self.shape)

    def sample_step(self, full_kspace, pred_kspace, old_mask, budget):
        observed = full_kspace * old_mask.permute(0, 2, 3, 1)
        scores = self.mask_net(torch.cat([pred_kspace, observed], dim=-1), old_mask)
        sparsity = budget / (self.shape[0] * self.shape[1])
        new = binarize(rescale_prob_map(scores, sparsity))
        mask = torch.clamp(old_mask + new, min=0, max=1)
        return mask, scores

    def forward(self, full_kspace, return_scores=False):
        n = full_kspace.shape[0]
        old_mask = corner_square(self.shape, self.preselect_num, full_kspace.device)[None, None].float().expand(
            n, 1, *self.shape).contiguous()
        init = self.reconstructor(zero_filled_image(full_kspace * old_mask.permute(0, 2, 3, 1)))
        pred_kspace = real_image_kspace(init)
        reconstructions, step_scores = [], []
        for _ in range(self.num_step):
            mask, scores = self.sample_step(full_kspace, pred_kspace, old_mask, self.budget / self.num_step)
            recon = self.reconstructor(zero_filled_image(mask.permute(0, 2, 3, 1) * full_kspace))
            reconstructions.append(recon)
            if return_scores:
                step_scores.append(scores.detach())
            old_mask = mask.detach()
            pred_kspace = real_image_kspace(recon)
        return {'output': reconstructions, 'mask': old_mask, 'step_scores': step_scores}


class SSIMLoss(nn.Module):
    """Uniform 7x7 window SSIM map averaged per image (valid convolution); data_range per example."""

    def __init__(self, win_size=7, k1=0.01, k2=0.03):
        super().__init__()
        self.k1, self.k2 = k1, k2
        self.register_buffer('w', torch.ones(1, 1, win_size, win_size) / win_size ** 2)
        np_ = win_size ** 2
        self.cov_norm = np_ / (np_ - 1)

    def forward(self, x, y, data_range):
        data_range = data_range[:, None, None, None]
        c1, c2 = (self.k1 * data_range) ** 2, (self.k2 * data_range) ** 2
        ux, uy = F.conv2d(x, self.w), F.conv2d(y, self.w)
        uxx, uyy, uxy = F.conv2d(x * x, self.w), F.conv2d(y * y, self.w), F.conv2d(x * y, self.w)
        vx = self.cov_norm * (uxx - ux * ux)
        vy = self.cov_norm * (uyy - uy * uy)
        vxy = self.cov_norm * (uxy - ux * uy)
        s = (2 * ux * uy + c1) * (2 * vxy + c2) / ((ux ** 2 + uy ** 2 + c1) * (vx + vy + c2))
        return s.mean(dim=(1, 2, 3))


def ssim_loss(ssim_module, pred, target):
    data_range = target.reshape(target.shape[0], -1).max(dim=1)[0].detach()
    return -ssim_module(pred, target, data_range).mean()
