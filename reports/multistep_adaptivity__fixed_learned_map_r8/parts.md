| Contrast | PSNR (dB) | Each repeat (dB) | Volumes above 0 |
|---|---|---|---|
| LOUPE fixed: masks | -0.253 [-0.315, -0.197] | -0.261, -0.273, -0.225 | 0/20 |
| LOUPE fixed: VarNet | -0.030 [-0.038, -0.023] | -0.033, -0.029, -0.027 | 0/20 |
| LOUPE learned: masks | +0.057 [+0.041, +0.072] | +0.066, +0.051, +0.054 | 17/20 |
| LOUPE learned: VarNet | -0.018 [-0.023, -0.014] | -0.019, -0.017, -0.019 | 0/20 |
| LOUPE control with the better draw - control | +0.162 [+0.130, +0.196] | +0.164, +0.157, +0.165 | 20/20 |
| LOUPE control with the better draw - learned map | +0.111 [+0.086, +0.137] | +0.104, +0.110, +0.117 | 20/20 |
| SeqMRI fixed: masks | +0.010 [+0.004, +0.017] | +0.037, -0.016 | 17/20 |
| SeqMRI fixed: VarNet | -0.017 [-0.021, -0.013] | -0.020, -0.013 | 1/20 |
| SeqMRI learned: masks | -0.042 [-0.067, -0.022] | +0.014, -0.098 | 3/20 |
| SeqMRI learned: VarNet | -0.019 [-0.025, -0.013] | -0.023, -0.015 | 1/20 |
| SeqMRI control with the better draw - control | +0.064 [+0.051, +0.077] | +0.069, +0.058 | 20/20 |
| SeqMRI control with the better draw - learned map | +0.088 [+0.062, +0.119] | +0.042, +0.134 | 20/20 |

SeqMRI repeat noise: the two repeats differ by 0.061, 0.006, 0.042 dB (shifted, fixed, learned), an SD of 0.030 dB per run; 6 paired repeats would be needed to see 0.05 dB.
