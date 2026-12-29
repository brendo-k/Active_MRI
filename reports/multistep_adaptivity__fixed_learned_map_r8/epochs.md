Validation PSNR in the training loop minus the control's of the same repeat (dB), after each epoch.

| Sampler | Version | Repeat | Epochs 1 to 10 | Mean | SD over epochs | Last |
|---|---|---|---|---|---|---|
| LOUPE | fixed | s42 | -0.02 -0.06 -0.10 -0.14 -0.16 -0.18 -0.19 -0.19 -0.17 -0.16 | -0.137 | 0.058 | -0.16 |
| LOUPE | fixed | s43 | -0.01 -0.04 -0.08 -0.14 -0.15 -0.16 -0.19 -0.20 -0.17 -0.19 | -0.133 | 0.067 | -0.19 |
| LOUPE | fixed | s44 | -0.02 -0.05 -0.09 -0.11 -0.13 -0.15 -0.17 -0.18 -0.19 -0.16 | -0.125 | 0.057 | -0.16 |
| LOUPE | learned | s42 | +0.01 +0.02 +0.03 +0.03 +0.04 +0.04 +0.04 +0.03 +0.04 +0.04 | +0.032 | 0.010 | +0.04 |
| LOUPE | learned | s43 | +0.02 +0.02 +0.03 +0.03 +0.02 +0.03 +0.03 +0.03 +0.03 +0.03 | +0.027 | 0.005 | +0.03 |
| LOUPE | learned | s44 | +0.02 +0.02 +0.03 +0.04 +0.02 +0.03 +0.03 +0.03 +0.03 +0.02 | +0.027 | 0.007 | +0.02 |
| SeqMRI | fixed | r1 | +0.04 +0.01 -0.01 -0.01 -0.01 -0.01 +0.00 +0.03 +0.02 +0.03 | +0.009 | 0.020 | +0.03 |
| SeqMRI | fixed | r2 | +0.01 -0.04 +0.03 -0.03 +0.00 -0.02 +0.01 -0.01 -0.01 -0.02 | -0.008 | 0.021 | -0.02 |
| SeqMRI | learned | r1 | +0.05 +0.02 +0.02 +0.08 -0.02 +0.00 -0.02 +0.04 +0.03 +0.02 | +0.022 | 0.031 | +0.02 |
| SeqMRI | learned | r2 | +0.04 -0.01 +0.04 +0.00 +0.00 +0.00 +0.01 -0.06 -0.05 -0.06 | -0.009 | 0.037 | -0.06 |

Scatter of one run: SD of its validation PSNR over the eight epochs at full rates (dB).

| Run | Scatter (dB) |
|---|---|
| L_shifted_s42 | 0.007 |
| L_shifted_s43 | 0.008 |
| L_shifted_s44 | 0.005 |
| L_fixed_s42 | 0.071 |
| L_fixed_s43 | 0.078 |
| L_fixed_s44 | 0.061 |
| L_learned_s42 | 0.005 |
| L_learned_s43 | 0.005 |
| L_learned_s44 | 0.005 |
| F_shifted_r1 | 0.029 |
| F_shifted_r2 | 0.014 |
| F_fixed_r1 | 0.031 |
| F_fixed_r2 | 0.013 |
| F_learned_r1 | 0.016 |
| F_learned_r2 | 0.024 |
| L_blue_s42, its own last 10 epochs | 0.000 |
| L_blue_s43, its own last 10 epochs | 0.006 |
| L_blue_s44, its own last 10 epochs | 0.000 |
| F_blue_s42, its own last 10 epochs | 0.004 |
