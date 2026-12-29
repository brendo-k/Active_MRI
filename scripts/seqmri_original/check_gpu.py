"""Stop unless torch 1.7.1's GPU FFT, inverse FFT and convolution gradient agree with the CPU (its CUDA 11.0 libraries
predate CoreHPC's GPUs)."""
import copy

import torch


def relative_error(a, b):
    return ((a.cpu() - b).norm() / b.norm()).item()


torch.manual_seed(0)
x = torch.randn(16, 128, 128, 2)
conv = torch.nn.Sequential(torch.nn.Conv2d(2, 64, 3, padding=1), torch.nn.InstanceNorm2d(64), torch.nn.ReLU(),
                           torch.nn.Conv2d(64, 1, 3, padding=1))
gpu_conv = copy.deepcopy(conv).cuda()
conv(x.permute(0, 3, 1, 2)).pow(2).mean().backward()
gpu_conv(x.permute(0, 3, 1, 2).cuda()).pow(2).mean().backward()
errors = {'fft': relative_error(torch.fft(x.cuda(), 2), torch.fft(x, 2)),
          'ifft': relative_error(torch.ifft(x.cuda(), 2), torch.ifft(x, 2)),
          'conv_grad': relative_error(gpu_conv[0].weight.grad, conv[0].weight.grad)}
print(torch.__version__, torch.cuda.get_device_name(0), errors)
assert max(errors.values()) < 1e-4, errors
