| Readout | Score (draws) | PSNR, dB [95% CI] | SSIM | PSNR SD over draws, dB | Sampled fraction |
|---|---|---|---|---|---|
| L_fscr1_coin | L_fscr1__bernoulli (8) | 33.347 [32.639, 34.031] | 0.8907 | 0.003 | 0.1250 |
| L_fscr1_blue_fixed | L_fscr1__blue_noise:fixed (1) | 33.413 [32.691, 34.111] | 0.8920 | 0.000 | 0.1250 |
| L_fscr1_blue_random | L_fscr1__blue_noise:random (8) | 33.414 [32.694, 34.112] | 0.8920 | 0.002 | 0.1250 |
| L_fscr1_topk | L_fscr1__capped:fixed (1) | 32.366 [31.653, 33.062] | 0.8856 | 0.000 | 0.1250 |
| F_lrs_coin | F_lrs__bernoulli (8) | 33.517 [32.893, 34.136] | 0.8969 | 0.003 | 0.1250 |
| F_lrs_blue_fixed | F_lrs__blue_noise:fixed (1) | 33.519 [32.899, 34.136] | 0.8969 | 0.000 | 0.1250 |
| F_lrs_blue_random | F_lrs__blue_noise:random (8) | 33.516 [32.895, 34.132] | 0.8968 | 0.003 | 0.1250 |
| F_lrs_topk | F_lrs__capped:fixed (1) | 32.860 [32.297, 33.412] | 0.8882 | 0.000 | 0.1250 |
| F_fscr1_coin | F_fscr1__bernoulli (8) | 33.509 [32.889, 34.125] | 0.8971 | 0.001 | 0.1250 |
| F_fscr1_blue_fixed | F_fscr1__blue_noise:fixed (1) | 33.538 [32.915, 34.157] | 0.8976 | 0.000 | 0.1250 |
| F_fscr1_blue_random | F_fscr1__blue_noise:random (8) | 33.532 [32.910, 34.150] | 0.8974 | 0.002 | 0.1250 |
| F_fscr1_topk | F_fscr1__capped:fixed (1) | 31.795 [31.313, 32.286] | 0.8751 | 0.000 | 0.1250 |

| Contrast | PSNR, dB [95% CI] | SSIM [95% CI] |
|---|---|---|
| L_fscr1_blue_fixed-L_fscr1_coin | +0.065 [+0.045, +0.089] | +0.0013 [+0.0010, +0.0017] |
| L_fscr1_blue_random-L_fscr1_coin | +0.067 [+0.048, +0.089] | +0.0013 [+0.0011, +0.0016] |
| L_fscr1_topk-L_fscr1_coin | -0.981 [-1.285, -0.719] | -0.0051 [-0.0084, -0.0017] |
| L_fscr1_blue_fixed-L_fscr1_blue_random | -0.001 [-0.006, +0.003] | +0.0000 [-0.0001, +0.0001] |
| F_lrs_blue_fixed-F_lrs_coin | +0.002 [-0.009, +0.013] | +0.0000 [-0.0002, +0.0002] |
| F_lrs_blue_random-F_lrs_coin | -0.002 [-0.012, +0.009] | -0.0001 [-0.0002, +0.0001] |
| F_lrs_topk-F_lrs_coin | -0.657 [-0.784, -0.531] | -0.0087 [-0.0105, -0.0069] |
| F_lrs_blue_fixed-F_lrs_blue_random | +0.004 [-0.001, +0.008] | +0.0001 [-0.0000, +0.0002] |
| F_fscr1_blue_fixed-F_fscr1_coin | +0.028 [+0.016, +0.040] | +0.0005 [+0.0002, +0.0007] |
| F_fscr1_blue_random-F_fscr1_coin | +0.023 [+0.012, +0.033] | +0.0003 [+0.0002, +0.0005] |
| F_fscr1_topk-F_fscr1_coin | -1.714 [-2.072, -1.387] | -0.0220 [-0.0272, -0.0172] |
| F_fscr1_blue_fixed-F_fscr1_blue_random | +0.006 [+0.001, +0.010] | +0.0001 [-0.0000, +0.0003] |
| F_lrs_coin-L_fscr1_coin | +0.170 [+0.006, +0.374] | +0.0062 [+0.0018, +0.0116] |
| F_lrs_blue_fixed-L_fscr1_blue_fixed | +0.107 [-0.064, +0.324] | +0.0049 [+0.0003, +0.0106] |
| F_fscr1_coin-L_fscr1_coin | +0.162 [+0.003, +0.362] | +0.0064 [+0.0021, +0.0117] |
| F_fscr1_blue_fixed-L_fscr1_blue_fixed | +0.125 [-0.042, +0.338] | +0.0056 [+0.0010, +0.0111] |
