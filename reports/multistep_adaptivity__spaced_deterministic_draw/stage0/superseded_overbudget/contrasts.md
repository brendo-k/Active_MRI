| Readout | Score (draws) | PSNR, dB [95% CI] | SSIM | PSNR SD over draws, dB | Sampled fraction |
|---|---|---|---|---|---|
| L_coin | L_fscr1__bernoulli (8) | 33.347 [32.639, 34.031] | 0.8907 | 0.003 | 0.1250 |
| L_blue_fixed | L_fscr1__blue_noise:fixed (1) | 33.423 [32.702, 34.122] | 0.8922 | 0.000 | 0.1256 |
| L_blue_random | L_fscr1__blue_noise:random (8) | 33.414 [32.693, 34.112] | 0.8920 | 0.002 | 0.1250 |
| L_topk | L_fscr1__capped:fixed (1) | 32.366 [31.653, 33.062] | 0.8856 | 0.000 | 0.1250 |
| Flrs_coin | F_lrs__bernoulli (8) | 33.517 [32.893, 34.136] | 0.8969 | 0.003 | 0.1250 |
| Flrs_blue_fixed | F_lrs__blue_noise:fixed (1) | 33.672 [33.037, 34.301] | 0.8998 | 0.000 | 0.1400 |
| Flrs_blue_random | F_lrs__blue_noise:random (8) | 33.674 [33.039, 34.302] | 0.8998 | 0.002 | 0.1403 |
| Flrs_topk | F_lrs__capped:fixed (1) | 32.860 [32.297, 33.412] | 0.8882 | 0.000 | 0.1250 |
| Ff_coin | F_fscr1__bernoulli (8) | 33.509 [32.889, 34.125] | 0.8971 | 0.001 | 0.1250 |
| Ff_blue_fixed | F_fscr1__blue_noise:fixed (1) | 33.732 [33.090, 34.362] | 0.9010 | 0.000 | 0.1386 |
| Ff_blue_random | F_fscr1__blue_noise:random (8) | 33.730 [33.088, 34.361] | 0.9010 | 0.003 | 0.1388 |
| Ff_topk | F_fscr1__capped:fixed (1) | 31.795 [31.313, 32.286] | 0.8751 | 0.000 | 0.1250 |

| Contrast | PSNR, dB [95% CI] | SSIM [95% CI] |
|---|---|---|
| L_blue_fixed-L_coin | +0.076 [+0.054, +0.102] | +0.0015 [+0.0012, +0.0019] |
| L_blue_random-L_coin | +0.066 [+0.047, +0.089] | +0.0013 [+0.0010, +0.0016] |
| L_topk-L_coin | -0.981 [-1.285, -0.719] | -0.0051 [-0.0084, -0.0017] |
| L_blue_fixed-L_blue_random | +0.010 [+0.005, +0.015] | +0.0002 [+0.0001, +0.0003] |
| Flrs_blue_fixed-Flrs_coin | +0.154 [+0.117, +0.194] | +0.0029 [+0.0025, +0.0034] |
| Flrs_blue_random-Flrs_coin | +0.157 [+0.121, +0.195] | +0.0029 [+0.0026, +0.0033] |
| Flrs_topk-Flrs_coin | -0.657 [-0.784, -0.531] | -0.0087 [-0.0105, -0.0069] |
| Flrs_blue_fixed-Flrs_blue_random | -0.003 [-0.008, +0.003] | -0.0000 [-0.0002, +0.0001] |
| Ff_blue_fixed-Ff_coin | +0.222 [+0.181, +0.264] | +0.0039 [+0.0034, +0.0044] |
| Ff_blue_random-Ff_coin | +0.221 [+0.181, +0.260] | +0.0039 [+0.0035, +0.0044] |
| Ff_topk-Ff_coin | -1.714 [-2.072, -1.387] | -0.0220 [-0.0272, -0.0172] |
| Ff_blue_fixed-Ff_blue_random | +0.002 [-0.004, +0.007] | -0.0000 [-0.0002, +0.0001] |
| Flrs_coin-L_coin | +0.170 [+0.006, +0.374] | +0.0062 [+0.0018, +0.0116] |
| Flrs_blue_random-L_blue_random | +0.261 [+0.102, +0.456] | +0.0078 [+0.0033, +0.0132] |
| Ff_coin-L_coin | +0.162 [+0.003, +0.362] | +0.0064 [+0.0021, +0.0117] |
| Ff_blue_random-L_blue_random | +0.316 [+0.166, +0.504] | +0.0090 [+0.0046, +0.0143] |
