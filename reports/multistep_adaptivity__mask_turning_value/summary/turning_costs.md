# Turning costs, exploratory (scripts/seqmri_paper/summarize_turning_costs.py)

Largest per-slice unturned PSNR mismatch between the two scorers: 0.0476 dB

| Contrast | PSNR (dB), mean of seeds | Seeds 42 / 43 / 44 | SSIM x100 |
|---|---|---|---|
| Fb: direction, holed bilinear (frozen part A) | +0.15 [+0.12, +0.18] | +0.12 [+0.10, +0.15] / +0.16 [+0.13, +0.19] / +0.18 [+0.14, +0.21] | +0.31 [+0.26, +0.37] |
| Fb: direction, filled bilinear | +0.04 [+0.03, +0.06] | +0.01 [+0.00, +0.03] / +0.05 [+0.03, +0.07] / +0.07 [+0.05, +0.09] | +0.06 [+0.05, +0.08] |
| Fb: direction, filled nearest | +0.08 [+0.06, +0.09] | +0.04 [+0.03, +0.05] / +0.09 [+0.07, +0.11] / +0.10 [+0.08, +0.13] | +0.08 [+0.07, +0.09] |
| Fb: hole cost (holed - filled, aligned bilinear) | -0.16 [-0.18, -0.14] | -0.16 [-0.18, -0.14] / -0.16 [-0.18, -0.14] / -0.16 [-0.18, -0.14] | -0.29 [-0.33, -0.26] |
| Fb: hole cost (holed - filled, anti bilinear) | -0.27 [-0.30, -0.23] | -0.27 [-0.30, -0.23] / -0.26 [-0.30, -0.23] / -0.26 [-0.30, -0.23] | -0.54 [-0.61, -0.47] |
| Fb: blur cost (bilinear - nearest, aligned) | -0.72 [-0.79, -0.66] | -0.71 [-0.77, -0.65] / -0.84 [-0.92, -0.77] / -0.61 [-0.67, -0.56] | -0.95 [-1.00, -0.89] |
| Fb: turned without blur or hole - unturned | -0.21 [-0.23, -0.19] | -0.26 [-0.29, -0.23] / -0.21 [-0.23, -0.19] / -0.17 [-0.18, -0.15] | -0.17 [-0.18, -0.16] |
| Fb: there and back - unturned | -0.96 [-1.04, -0.87] | -0.94 [-1.03, -0.86] / -1.12 [-1.22, -1.02] / -0.81 [-0.89, -0.73] | -1.24 [-1.32, -1.16] |
| F: direction, holed bilinear (frozen part A) | +0.13 [+0.10, +0.15] | +0.06 [+0.04, +0.08] / +0.16 [+0.13, +0.20] / +0.16 [+0.13, +0.19] | +0.32 [+0.26, +0.39] |
| F: direction, filled bilinear | +0.01 [+0.00, +0.02] | -0.06 [-0.08, -0.05] / +0.05 [+0.03, +0.07] / +0.05 [+0.04, +0.06] | +0.02 [+0.01, +0.02] |
| F: direction, filled nearest | +0.01 [+0.00, +0.02] | -0.07 [-0.09, -0.05] / +0.04 [+0.03, +0.06] / +0.05 [+0.04, +0.06] | +0.02 [+0.01, +0.03] |
| F: hole cost (holed - filled, aligned bilinear) | -0.18 [-0.21, -0.16] | -0.17 [-0.20, -0.15] / -0.19 [-0.22, -0.16] / -0.18 [-0.21, -0.16] | -0.42 [-0.48, -0.36] |
| F: hole cost (holed - filled, anti bilinear) | -0.30 [-0.34, -0.25] | -0.29 [-0.34, -0.25] / -0.31 [-0.35, -0.26] / -0.29 [-0.34, -0.25] | -0.73 [-0.84, -0.62] |
| F: blur cost (bilinear - nearest, aligned) | -0.04 [-0.04, -0.03] | -0.03 [-0.03, -0.02] / -0.07 [-0.07, -0.06] / -0.02 [-0.03, -0.02] | -0.01 [-0.01, -0.00] |
| F: turned without blur or hole - unturned | -0.44 [-0.48, -0.41] | -0.56 [-0.60, -0.51] / -0.41 [-0.44, -0.38] / -0.37 [-0.40, -0.34] | -0.45 [-0.49, -0.42] |
| F: there and back - unturned | -0.16 [-0.16, -0.15] | -0.16 [-0.17, -0.15] / -0.21 [-0.22, -0.20] / -0.10 [-0.11, -0.10] | -0.15 [-0.16, -0.14] |
| L: direction, holed bilinear (frozen part A) | +0.23 [+0.20, +0.27] | +0.24 [+0.20, +0.27] / +0.23 [+0.20, +0.27] / +0.23 [+0.19, +0.26] | +0.41 [+0.35, +0.48] |
| L: direction, filled bilinear | +0.10 [+0.09, +0.12] | +0.11 [+0.09, +0.12] / +0.10 [+0.09, +0.12] / +0.10 [+0.08, +0.12] | +0.10 [+0.09, +0.11] |
| L: direction, filled nearest | +0.11 [+0.09, +0.13] | +0.12 [+0.10, +0.14] / +0.11 [+0.09, +0.12] / +0.11 [+0.09, +0.13] | +0.11 [+0.09, +0.13] |
| L: hole cost (holed - filled, aligned bilinear) | -0.38 [-0.45, -0.32] | -0.38 [-0.45, -0.32] / -0.38 [-0.45, -0.32] / -0.38 [-0.46, -0.32] | -0.93 [-1.17, -0.75] |
| L: hole cost (holed - filled, anti bilinear) | -0.51 [-0.59, -0.43] | -0.51 [-0.59, -0.43] / -0.51 [-0.59, -0.43] / -0.51 [-0.60, -0.44] | -1.25 [-1.51, -1.03] |
| L: blur cost (bilinear - nearest, aligned) | -0.43 [-0.45, -0.41] | -0.43 [-0.44, -0.41] / -0.44 [-0.46, -0.42] / -0.43 [-0.45, -0.41] | -0.27 [-0.30, -0.24] |
| L: turned without blur or hole - unturned | -0.25 [-0.26, -0.23] | -0.25 [-0.26, -0.23] / -0.23 [-0.25, -0.21] / -0.26 [-0.29, -0.24] | -0.17 [-0.20, -0.15] |
| L: there and back - unturned | -0.74 [-0.77, -0.71] | -0.73 [-0.76, -0.70] / -0.75 [-0.79, -0.72] / -0.74 [-0.77, -0.71] | -0.53 [-0.56, -0.50] |
| T: direction, holed bilinear (frozen part A) | +0.34 [+0.30, +0.38] | +0.33 [+0.29, +0.37] / +0.36 [+0.32, +0.41] / +0.33 [+0.29, +0.36] | +0.45 [+0.39, +0.51] |
| T: direction, filled bilinear | +0.22 [+0.20, +0.24] | +0.20 [+0.18, +0.22] / +0.25 [+0.22, +0.27] / +0.21 [+0.19, +0.23] | +0.16 [+0.15, +0.17] |
| T: direction, filled nearest | +0.22 [+0.20, +0.25] | +0.20 [+0.17, +0.23] / +0.24 [+0.21, +0.28] / +0.22 [+0.20, +0.24] | +0.15 [+0.11, +0.18] |
| T: hole cost (holed - filled, aligned bilinear) | -0.40 [-0.47, -0.33] | -0.41 [-0.49, -0.35] / -0.40 [-0.47, -0.33] / -0.38 [-0.45, -0.32] | -0.91 [-1.15, -0.72] |
| T: hole cost (holed - filled, anti bilinear) | -0.52 [-0.61, -0.44] | -0.54 [-0.63, -0.46] / -0.51 [-0.60, -0.44] / -0.50 [-0.58, -0.42] | -1.19 [-1.45, -0.98] |
| T: blur cost (bilinear - nearest, aligned) | -0.14 [-0.16, -0.13] | -0.14 [-0.15, -0.12] / -0.14 [-0.16, -0.12] / -0.15 [-0.16, -0.14] | -0.03 [-0.06, +0.01] |
| T: turned without blur or hole - unturned | -0.02 [-0.03, -0.01] | -0.02 [-0.05, -0.01] / -0.02 [-0.05, -0.00] / -0.01 [-0.01, -0.00] | -0.05 [-0.08, -0.02] |
| T: there and back - unturned | -0.26 [-0.27, -0.25] | -0.25 [-0.27, -0.24] / -0.27 [-0.29, -0.26] / -0.25 [-0.26, -0.24] | -0.14 [-0.15, -0.13] |
| T turned nearest - L unturned | -0.11 [-0.14, -0.09] | -0.05 [-0.09, -0.01] / -0.12 [-0.15, -0.09] / -0.17 [-0.20, -0.14] | +0.01 [-0.02, +0.04] |
| T unturned - L unturned | -0.10 [-0.12, -0.07] | -0.03 [-0.06, +0.01] / -0.09 [-0.12, -0.07] / -0.16 [-0.20, -0.13] | +0.06 [+0.04, +0.08] |

Part B without the 16 slices with NMSE > 0.2 in any run, PSNR (dB): T-L -0.25 [-0.27, -0.22]; T-An +0.06 [+0.05, +0.08]; An-L -0.31 [-0.34, -0.29]

| Contrast | Group | PSNR (dB) | SSIM x100 |
|---|---|---|---|
| Fb: direction, holed bilinear (frozen part A) | acquisition PD | +0.24 [+0.21, +0.27] | +0.44 [+0.38, +0.50] |
| Fb: direction, holed bilinear (frozen part A) | acquisition PDFS | +0.07 [+0.05, +0.08] | +0.19 [+0.16, +0.22] |
| Fb: direction, holed bilinear (frozen part A) | scanner Biograph_mMR | +0.17 [+0.09, +0.26] | +0.30 [+0.20, +0.40] |
| Fb: direction, holed bilinear (frozen part A) | scanner Prisma_fit | +0.08 [+0.08, +0.08] | +0.21 [+0.21, +0.21] |
| Fb: direction, holed bilinear (frozen part A) | scanner Skyra | +0.15 [+0.12, +0.18] | +0.32 [+0.26, +0.38] |
| Fb: direction, holed bilinear (frozen part A) | abs_angle 0-5 deg | +0.01 [+0.00, +0.02] | +0.04 [+0.02, +0.05] |
| Fb: direction, holed bilinear (frozen part A) | abs_angle 5-10 deg | +0.10 [+0.07, +0.14] | +0.19 [+0.13, +0.26] |
| Fb: direction, holed bilinear (frozen part A) | abs_angle 10-15 deg | +0.33 [+0.27, +0.39] | +0.69 [+0.59, +0.80] |
| Fb: direction, filled bilinear | acquisition PD | +0.08 [+0.06, +0.10] | +0.08 [+0.07, +0.10] |
| Fb: direction, filled bilinear | acquisition PDFS | +0.01 [-0.00, +0.02] | +0.05 [+0.04, +0.06] |
| Fb: direction, filled bilinear | scanner Biograph_mMR | +0.08 [+0.04, +0.13] | +0.08 [+0.07, +0.11] |
| Fb: direction, filled bilinear | scanner Prisma_fit | -0.02 [-0.02, -0.02] | +0.03 [+0.03, +0.03] |
| Fb: direction, filled bilinear | scanner Skyra | +0.04 [+0.02, +0.05] | +0.06 [+0.05, +0.07] |
| Fb: direction, filled bilinear | abs_angle 0-5 deg | +0.00 [-0.00, +0.01] | +0.01 [+0.00, +0.02] |
| Fb: direction, filled bilinear | abs_angle 5-10 deg | +0.03 [+0.01, +0.05] | +0.04 [+0.02, +0.05] |
| Fb: direction, filled bilinear | abs_angle 10-15 deg | +0.10 [+0.07, +0.13] | +0.14 [+0.12, +0.17] |
| Fb: direction, filled nearest | acquisition PD | +0.11 [+0.09, +0.13] | +0.09 [+0.07, +0.10] |
| Fb: direction, filled nearest | acquisition PDFS | +0.04 [+0.03, +0.05] | +0.08 [+0.07, +0.09] |
| Fb: direction, filled nearest | scanner Biograph_mMR | +0.10 [+0.06, +0.15] | +0.09 [+0.07, +0.11] |
| Fb: direction, filled nearest | scanner Prisma_fit | +0.03 [+0.03, +0.03] | +0.08 [+0.08, +0.08] |
| Fb: direction, filled nearest | scanner Skyra | +0.07 [+0.06, +0.09] | +0.08 [+0.07, +0.09] |
| Fb: direction, filled nearest | abs_angle 0-5 deg | +0.01 [+0.00, +0.01] | +0.01 [+0.00, +0.01] |
| Fb: direction, filled nearest | abs_angle 5-10 deg | +0.06 [+0.05, +0.08] | +0.06 [+0.04, +0.07] |
| Fb: direction, filled nearest | abs_angle 10-15 deg | +0.16 [+0.13, +0.20] | +0.18 [+0.16, +0.20] |
| Fb: hole cost (holed - filled, aligned bilinear) | acquisition PD | -0.20 [-0.23, -0.17] | -0.38 [-0.43, -0.34] |
| Fb: hole cost (holed - filled, aligned bilinear) | acquisition PDFS | -0.11 [-0.13, -0.10] | -0.20 [-0.23, -0.17] |
| Fb: hole cost (holed - filled, aligned bilinear) | scanner Biograph_mMR | -0.16 [-0.23, -0.10] | -0.28 [-0.39, -0.18] |
| Fb: hole cost (holed - filled, aligned bilinear) | scanner Prisma_fit | -0.11 [-0.11, -0.11] | -0.22 [-0.22, -0.22] |
| Fb: hole cost (holed - filled, aligned bilinear) | scanner Skyra | -0.16 [-0.18, -0.14] | -0.29 [-0.33, -0.26] |
| Fb: hole cost (holed - filled, aligned bilinear) | abs_angle 0-5 deg | -0.04 [-0.04, -0.03] | -0.05 [-0.07, -0.04] |
| Fb: hole cost (holed - filled, aligned bilinear) | abs_angle 5-10 deg | -0.15 [-0.17, -0.12] | -0.25 [-0.29, -0.22] |
| Fb: hole cost (holed - filled, aligned bilinear) | abs_angle 10-15 deg | -0.28 [-0.32, -0.25] | -0.55 [-0.63, -0.48] |
| Fb: hole cost (holed - filled, anti bilinear) | acquisition PD | -0.36 [-0.39, -0.32] | -0.74 [-0.82, -0.66] |
| Fb: hole cost (holed - filled, anti bilinear) | acquisition PDFS | -0.17 [-0.19, -0.15] | -0.34 [-0.39, -0.30] |
| Fb: hole cost (holed - filled, anti bilinear) | scanner Biograph_mMR | -0.25 [-0.34, -0.17] | -0.49 [-0.68, -0.32] |
| Fb: hole cost (holed - filled, anti bilinear) | scanner Prisma_fit | -0.21 [-0.21, -0.21] | -0.40 [-0.40, -0.40] |
| Fb: hole cost (holed - filled, anti bilinear) | scanner Skyra | -0.27 [-0.31, -0.24] | -0.56 [-0.64, -0.48] |
| Fb: hole cost (holed - filled, anti bilinear) | abs_angle 0-5 deg | -0.05 [-0.05, -0.04] | -0.08 [-0.10, -0.06] |
| Fb: hole cost (holed - filled, anti bilinear) | abs_angle 5-10 deg | -0.22 [-0.25, -0.18] | -0.41 [-0.48, -0.34] |
| Fb: hole cost (holed - filled, anti bilinear) | abs_angle 10-15 deg | -0.52 [-0.58, -0.46] | -1.10 [-1.25, -0.96] |
| Fb: blur cost (bilinear - nearest, aligned) | acquisition PD | -0.91 [-0.97, -0.85] | -1.09 [-1.16, -1.03] |
| Fb: blur cost (bilinear - nearest, aligned) | acquisition PDFS | -0.53 [-0.56, -0.50] | -0.80 [-0.85, -0.75] |
| Fb: blur cost (bilinear - nearest, aligned) | scanner Biograph_mMR | -0.66 [-0.84, -0.51] | -0.88 [-1.00, -0.75] |
| Fb: blur cost (bilinear - nearest, aligned) | scanner Prisma_fit | -0.59 [-0.59, -0.59] | -0.89 [-0.89, -0.89] |
| Fb: blur cost (bilinear - nearest, aligned) | scanner Skyra | -0.74 [-0.81, -0.67] | -0.96 [-1.03, -0.90] |
| Fb: blur cost (bilinear - nearest, aligned) | abs_angle 0-5 deg | -0.77 [-0.84, -0.69] | -0.93 [-0.99, -0.87] |
| Fb: blur cost (bilinear - nearest, aligned) | abs_angle 5-10 deg | -0.74 [-0.81, -0.66] | -0.94 [-1.00, -0.88] |
| Fb: blur cost (bilinear - nearest, aligned) | abs_angle 10-15 deg | -0.66 [-0.72, -0.61] | -0.96 [-1.05, -0.88] |
| Fb: turned without blur or hole - unturned | acquisition PD | -0.26 [-0.29, -0.23] | -0.18 [-0.19, -0.16] |
| Fb: turned without blur or hole - unturned | acquisition PDFS | -0.17 [-0.19, -0.15] | -0.16 [-0.17, -0.15] |
| Fb: turned without blur or hole - unturned | scanner Biograph_mMR | -0.17 [-0.21, -0.14] | -0.14 [-0.16, -0.12] |
| Fb: turned without blur or hole - unturned | scanner Prisma_fit | -0.21 [-0.21, -0.21] | -0.20 [-0.20, -0.20] |
| Fb: turned without blur or hole - unturned | scanner Skyra | -0.22 [-0.25, -0.20] | -0.17 [-0.19, -0.16] |
| Fb: turned without blur or hole - unturned | abs_angle 0-5 deg | -0.04 [-0.04, -0.03] | -0.03 [-0.03, -0.02] |
| Fb: turned without blur or hole - unturned | abs_angle 5-10 deg | -0.18 [-0.21, -0.16] | -0.14 [-0.16, -0.13] |
| Fb: turned without blur or hole - unturned | abs_angle 10-15 deg | -0.41 [-0.45, -0.38] | -0.33 [-0.35, -0.31] |
| Fb: there and back - unturned | acquisition PD | -1.21 [-1.30, -1.13] | -1.45 [-1.54, -1.37] |
| Fb: there and back - unturned | acquisition PDFS | -0.70 [-0.74, -0.66] | -1.03 [-1.09, -0.97] |
| Fb: there and back - unturned | scanner Biograph_mMR | -0.88 [-1.12, -0.68] | -1.16 [-1.33, -0.98] |
| Fb: there and back - unturned | scanner Prisma_fit | -0.77 [-0.77, -0.77] | -1.14 [-1.14, -1.14] |
| Fb: there and back - unturned | scanner Skyra | -0.98 [-1.07, -0.88] | -1.26 [-1.35, -1.17] |
| Fb: there and back - unturned | abs_angle 0-5 deg | -0.96 [-1.05, -0.87] | -1.20 [-1.28, -1.11] |
| Fb: there and back - unturned | abs_angle 5-10 deg | -0.97 [-1.07, -0.87] | -1.23 [-1.31, -1.15] |
| Fb: there and back - unturned | abs_angle 10-15 deg | -0.95 [-1.03, -0.86] | -1.29 [-1.40, -1.19] |
| F: direction, holed bilinear (frozen part A) | acquisition PD | +0.19 [+0.16, +0.22] | +0.48 [+0.38, +0.59] |
| F: direction, holed bilinear (frozen part A) | acquisition PDFS | +0.06 [+0.05, +0.08] | +0.16 [+0.12, +0.20] |
| F: direction, holed bilinear (frozen part A) | scanner Biograph_mMR | +0.12 [+0.08, +0.17] | +0.23 [+0.15, +0.31] |
| F: direction, holed bilinear (frozen part A) | scanner Prisma_fit | +0.07 [+0.07, +0.07] | +0.19 [+0.19, +0.19] |
| F: direction, holed bilinear (frozen part A) | scanner Skyra | +0.13 [+0.10, +0.16] | +0.35 [+0.27, +0.43] |
| F: direction, holed bilinear (frozen part A) | abs_angle 0-5 deg | +0.01 [+0.00, +0.02] | +0.02 [+0.00, +0.03] |
| F: direction, holed bilinear (frozen part A) | abs_angle 5-10 deg | +0.07 [+0.04, +0.10] | +0.16 [+0.10, +0.23] |
| F: direction, holed bilinear (frozen part A) | abs_angle 10-15 deg | +0.29 [+0.23, +0.34] | +0.76 [+0.61, +0.92] |
| F: direction, filled bilinear | acquisition PD | +0.01 [+0.00, +0.02] | +0.02 [+0.01, +0.03] |
| F: direction, filled bilinear | acquisition PDFS | +0.01 [-0.00, +0.02] | +0.01 [+0.01, +0.02] |
| F: direction, filled bilinear | scanner Biograph_mMR | +0.03 [+0.02, +0.04] | +0.02 [+0.02, +0.03] |
| F: direction, filled bilinear | scanner Prisma_fit | -0.01 [-0.01, -0.01] | -0.01 [-0.01, -0.01] |
| F: direction, filled bilinear | scanner Skyra | +0.01 [-0.00, +0.01] | +0.02 [+0.01, +0.02] |
| F: direction, filled bilinear | abs_angle 0-5 deg | +0.00 [-0.00, +0.01] | +0.00 [-0.00, +0.01] |
| F: direction, filled bilinear | abs_angle 5-10 deg | +0.01 [-0.01, +0.02] | +0.00 [-0.01, +0.01] |
| F: direction, filled bilinear | abs_angle 10-15 deg | +0.02 [+0.01, +0.04] | +0.04 [+0.03, +0.06] |
| F: direction, filled nearest | acquisition PD | +0.01 [+0.00, +0.02] | +0.02 [+0.01, +0.03] |
| F: direction, filled nearest | acquisition PDFS | +0.01 [-0.00, +0.02] | +0.02 [+0.01, +0.03] |
| F: direction, filled nearest | scanner Biograph_mMR | +0.03 [+0.02, +0.05] | +0.03 [+0.01, +0.04] |
| F: direction, filled nearest | scanner Prisma_fit | -0.01 [-0.01, -0.01] | +0.01 [+0.01, +0.01] |
| F: direction, filled nearest | scanner Skyra | +0.00 [-0.00, +0.01] | +0.02 [+0.01, +0.03] |
| F: direction, filled nearest | abs_angle 0-5 deg | +0.00 [-0.00, +0.01] | +0.00 [-0.00, +0.01] |
| F: direction, filled nearest | abs_angle 5-10 deg | -0.00 [-0.01, +0.01] | +0.01 [-0.01, +0.02] |
| F: direction, filled nearest | abs_angle 10-15 deg | +0.02 [+0.01, +0.04] | +0.05 [+0.04, +0.07] |
| F: hole cost (holed - filled, aligned bilinear) | acquisition PD | -0.25 [-0.29, -0.21] | -0.57 [-0.65, -0.51] |
| F: hole cost (holed - filled, aligned bilinear) | acquisition PDFS | -0.12 [-0.13, -0.10] | -0.27 [-0.31, -0.23] |
| F: hole cost (holed - filled, aligned bilinear) | scanner Biograph_mMR | -0.18 [-0.26, -0.12] | -0.39 [-0.54, -0.25] |
| F: hole cost (holed - filled, aligned bilinear) | scanner Prisma_fit | -0.12 [-0.12, -0.12] | -0.27 [-0.27, -0.27] |
| F: hole cost (holed - filled, aligned bilinear) | scanner Skyra | -0.18 [-0.21, -0.16] | -0.43 [-0.50, -0.37] |
| F: hole cost (holed - filled, aligned bilinear) | abs_angle 0-5 deg | -0.03 [-0.04, -0.02] | -0.05 [-0.06, -0.04] |
| F: hole cost (holed - filled, aligned bilinear) | abs_angle 5-10 deg | -0.16 [-0.19, -0.13] | -0.34 [-0.39, -0.29] |
| F: hole cost (holed - filled, aligned bilinear) | abs_angle 10-15 deg | -0.34 [-0.39, -0.30] | -0.85 [-0.99, -0.73] |
| F: hole cost (holed - filled, anti bilinear) | acquisition PD | -0.42 [-0.47, -0.37] | -1.04 [-1.17, -0.91] |
| F: hole cost (holed - filled, anti bilinear) | acquisition PDFS | -0.17 [-0.20, -0.15] | -0.42 [-0.49, -0.35] |
| F: hole cost (holed - filled, anti bilinear) | scanner Biograph_mMR | -0.28 [-0.39, -0.17] | -0.59 [-0.80, -0.39] |
| F: hole cost (holed - filled, anti bilinear) | scanner Prisma_fit | -0.21 [-0.21, -0.21] | -0.47 [-0.47, -0.47] |
| F: hole cost (holed - filled, anti bilinear) | scanner Skyra | -0.30 [-0.35, -0.26] | -0.77 [-0.90, -0.64] |
| F: hole cost (holed - filled, anti bilinear) | abs_angle 0-5 deg | -0.04 [-0.05, -0.03] | -0.06 [-0.08, -0.05] |
| F: hole cost (holed - filled, anti bilinear) | abs_angle 5-10 deg | -0.23 [-0.27, -0.19] | -0.50 [-0.60, -0.41] |
| F: hole cost (holed - filled, anti bilinear) | abs_angle 10-15 deg | -0.60 [-0.69, -0.52] | -1.57 [-1.82, -1.33] |
| F: blur cost (bilinear - nearest, aligned) | acquisition PD | -0.03 [-0.04, -0.03] | +0.00 [-0.01, +0.01] |
| F: blur cost (bilinear - nearest, aligned) | acquisition PDFS | -0.05 [-0.05, -0.04] | -0.02 [-0.02, -0.02] |
| F: blur cost (bilinear - nearest, aligned) | scanner Biograph_mMR | -0.03 [-0.04, -0.02] | -0.01 [-0.02, -0.00] |
| F: blur cost (bilinear - nearest, aligned) | scanner Prisma_fit | -0.04 [-0.04, -0.04] | -0.02 [-0.02, -0.02] |
| F: blur cost (bilinear - nearest, aligned) | scanner Skyra | -0.04 [-0.04, -0.04] | -0.01 [-0.01, -0.00] |
| F: blur cost (bilinear - nearest, aligned) | abs_angle 0-5 deg | -0.06 [-0.06, -0.05] | -0.03 [-0.04, -0.02] |
| F: blur cost (bilinear - nearest, aligned) | abs_angle 5-10 deg | -0.03 [-0.04, -0.03] | -0.00 [-0.01, +0.01] |
| F: blur cost (bilinear - nearest, aligned) | abs_angle 10-15 deg | -0.03 [-0.03, -0.02] | +0.00 [-0.00, +0.01] |
| F: turned without blur or hole - unturned | acquisition PD | -0.52 [-0.56, -0.47] | -0.45 [-0.51, -0.39] |
| F: turned without blur or hole - unturned | acquisition PDFS | -0.37 [-0.40, -0.34] | -0.46 [-0.50, -0.43] |
| F: turned without blur or hole - unturned | scanner Biograph_mMR | -0.40 [-0.49, -0.31] | -0.38 [-0.44, -0.32] |
| F: turned without blur or hole - unturned | scanner Prisma_fit | -0.37 [-0.37, -0.37] | -0.48 [-0.48, -0.48] |
| F: turned without blur or hole - unturned | scanner Skyra | -0.46 [-0.49, -0.42] | -0.47 [-0.51, -0.44] |
| F: turned without blur or hole - unturned | abs_angle 0-5 deg | -0.15 [-0.16, -0.14] | -0.18 [-0.19, -0.16] |
| F: turned without blur or hole - unturned | abs_angle 5-10 deg | -0.46 [-0.50, -0.42] | -0.48 [-0.52, -0.44] |
| F: turned without blur or hole - unturned | abs_angle 10-15 deg | -0.71 [-0.77, -0.65] | -0.70 [-0.75, -0.65] |
| F: there and back - unturned | acquisition PD | -0.16 [-0.17, -0.15] | -0.13 [-0.15, -0.12] |
| F: there and back - unturned | acquisition PDFS | -0.15 [-0.16, -0.14] | -0.16 [-0.18, -0.15] |
| F: there and back - unturned | scanner Biograph_mMR | -0.14 [-0.16, -0.12] | -0.13 [-0.15, -0.11] |
| F: there and back - unturned | scanner Prisma_fit | -0.15 [-0.15, -0.15] | -0.19 [-0.19, -0.19] |
| F: there and back - unturned | scanner Skyra | -0.16 [-0.17, -0.15] | -0.15 [-0.16, -0.14] |
| F: there and back - unturned | abs_angle 0-5 deg | -0.15 [-0.16, -0.14] | -0.13 [-0.15, -0.12] |
| F: there and back - unturned | abs_angle 5-10 deg | -0.16 [-0.18, -0.15] | -0.16 [-0.17, -0.14] |
| F: there and back - unturned | abs_angle 10-15 deg | -0.16 [-0.16, -0.15] | -0.16 [-0.17, -0.14] |
| L: direction, holed bilinear (frozen part A) | acquisition PD | +0.33 [+0.29, +0.36] | +0.56 [+0.49, +0.65] |
| L: direction, holed bilinear (frozen part A) | acquisition PDFS | +0.14 [+0.12, +0.16] | +0.26 [+0.22, +0.30] |
| L: direction, holed bilinear (frozen part A) | scanner Biograph_mMR | +0.22 [+0.14, +0.31] | +0.38 [+0.24, +0.53] |
| L: direction, holed bilinear (frozen part A) | scanner Prisma_fit | +0.17 [+0.17, +0.17] | +0.36 [+0.36, +0.36] |
| L: direction, holed bilinear (frozen part A) | scanner Skyra | +0.24 [+0.20, +0.27] | +0.42 [+0.36, +0.50] |
| L: direction, holed bilinear (frozen part A) | abs_angle 0-5 deg | +0.03 [+0.02, +0.05] | +0.04 [+0.02, +0.07] |
| L: direction, holed bilinear (frozen part A) | abs_angle 5-10 deg | +0.18 [+0.14, +0.22] | +0.25 [+0.18, +0.33] |
| L: direction, holed bilinear (frozen part A) | abs_angle 10-15 deg | +0.47 [+0.40, +0.54] | +0.92 [+0.78, +1.07] |
| L: direction, filled bilinear | acquisition PD | +0.14 [+0.12, +0.16] | +0.11 [+0.09, +0.13] |
| L: direction, filled bilinear | acquisition PDFS | +0.07 [+0.06, +0.08] | +0.10 [+0.08, +0.11] |
| L: direction, filled bilinear | scanner Biograph_mMR | +0.12 [+0.08, +0.17] | +0.11 [+0.08, +0.15] |
| L: direction, filled bilinear | scanner Prisma_fit | +0.05 [+0.05, +0.05] | +0.10 [+0.10, +0.10] |
| L: direction, filled bilinear | scanner Skyra | +0.10 [+0.09, +0.12] | +0.10 [+0.09, +0.11] |
| L: direction, filled bilinear | abs_angle 0-5 deg | +0.01 [+0.00, +0.02] | +0.01 [+0.00, +0.01] |
| L: direction, filled bilinear | abs_angle 5-10 deg | +0.09 [+0.07, +0.10] | +0.07 [+0.06, +0.09] |
| L: direction, filled bilinear | abs_angle 10-15 deg | +0.21 [+0.18, +0.24] | +0.22 [+0.19, +0.24] |
| L: direction, filled nearest | acquisition PD | +0.15 [+0.13, +0.17] | +0.12 [+0.10, +0.15] |
| L: direction, filled nearest | acquisition PDFS | +0.07 [+0.06, +0.09] | +0.09 [+0.06, +0.12] |
| L: direction, filled nearest | scanner Biograph_mMR | +0.12 [+0.08, +0.16] | +0.12 [+0.08, +0.17] |
| L: direction, filled nearest | scanner Prisma_fit | +0.07 [+0.07, +0.07] | +0.10 [+0.10, +0.10] |
| L: direction, filled nearest | scanner Skyra | +0.11 [+0.09, +0.13] | +0.11 [+0.08, +0.13] |
| L: direction, filled nearest | abs_angle 0-5 deg | +0.01 [+0.00, +0.02] | +0.03 [+0.01, +0.06] |
| L: direction, filled nearest | abs_angle 5-10 deg | +0.09 [+0.07, +0.11] | +0.07 [+0.01, +0.11] |
| L: direction, filled nearest | abs_angle 10-15 deg | +0.23 [+0.19, +0.26] | +0.22 [+0.19, +0.26] |
| L: hole cost (holed - filled, aligned bilinear) | acquisition PD | -0.49 [-0.61, -0.40] | -1.20 [-1.63, -0.88] |
| L: hole cost (holed - filled, aligned bilinear) | acquisition PDFS | -0.27 [-0.31, -0.23] | -0.67 [-0.80, -0.54] |
| L: hole cost (holed - filled, aligned bilinear) | scanner Biograph_mMR | -0.47 [-0.63, -0.32] | -1.11 [-1.56, -0.70] |
| L: hole cost (holed - filled, aligned bilinear) | scanner Prisma_fit | -0.28 [-0.28, -0.28] | -0.67 [-0.67, -0.67] |
| L: hole cost (holed - filled, aligned bilinear) | scanner Skyra | -0.36 [-0.44, -0.30] | -0.90 [-1.18, -0.69] |
| L: hole cost (holed - filled, aligned bilinear) | abs_angle 0-5 deg | -0.12 [-0.15, -0.09] | -0.28 [-0.45, -0.15] |
| L: hole cost (holed - filled, aligned bilinear) | abs_angle 5-10 deg | -0.42 [-0.56, -0.31] | -1.03 [-1.52, -0.69] |
| L: hole cost (holed - filled, aligned bilinear) | abs_angle 10-15 deg | -0.60 [-0.69, -0.51] | -1.47 [-1.76, -1.21] |
| L: hole cost (holed - filled, anti bilinear) | acquisition PD | -0.68 [-0.81, -0.57] | -1.66 [-2.10, -1.32] |
| L: hole cost (holed - filled, anti bilinear) | acquisition PDFS | -0.34 [-0.39, -0.30] | -0.83 [-0.98, -0.70] |
| L: hole cost (holed - filled, anti bilinear) | scanner Biograph_mMR | -0.57 [-0.76, -0.40] | -1.38 [-1.89, -0.92] |
| L: hole cost (holed - filled, anti bilinear) | scanner Prisma_fit | -0.39 [-0.39, -0.39] | -0.94 [-0.94, -0.94] |
| L: hole cost (holed - filled, anti bilinear) | scanner Skyra | -0.50 [-0.60, -0.41] | -1.22 [-1.54, -0.98] |
| L: hole cost (holed - filled, anti bilinear) | abs_angle 0-5 deg | -0.14 [-0.18, -0.11] | -0.31 [-0.49, -0.19] |
| L: hole cost (holed - filled, anti bilinear) | abs_angle 5-10 deg | -0.51 [-0.67, -0.39] | -1.21 [-1.71, -0.85] |
| L: hole cost (holed - filled, anti bilinear) | abs_angle 10-15 deg | -0.86 [-0.96, -0.76] | -2.17 [-2.50, -1.87] |
| L: blur cost (bilinear - nearest, aligned) | acquisition PD | -0.46 [-0.48, -0.43] | -0.22 [-0.26, -0.18] |
| L: blur cost (bilinear - nearest, aligned) | acquisition PDFS | -0.41 [-0.43, -0.39] | -0.32 [-0.36, -0.28] |
| L: blur cost (bilinear - nearest, aligned) | scanner Biograph_mMR | -0.40 [-0.44, -0.36] | -0.25 [-0.34, -0.15] |
| L: blur cost (bilinear - nearest, aligned) | scanner Prisma_fit | -0.44 [-0.44, -0.44] | -0.34 [-0.34, -0.34] |
| L: blur cost (bilinear - nearest, aligned) | scanner Skyra | -0.44 [-0.46, -0.42] | -0.28 [-0.30, -0.25] |
| L: blur cost (bilinear - nearest, aligned) | abs_angle 0-5 deg | -0.52 [-0.54, -0.50] | -0.34 [-0.36, -0.31] |
| L: blur cost (bilinear - nearest, aligned) | abs_angle 5-10 deg | -0.44 [-0.47, -0.42] | -0.26 [-0.32, -0.19] |
| L: blur cost (bilinear - nearest, aligned) | abs_angle 10-15 deg | -0.34 [-0.36, -0.33] | -0.22 [-0.26, -0.18] |
| L: turned without blur or hole - unturned | acquisition PD | -0.28 [-0.31, -0.26] | -0.18 [-0.22, -0.14] |
| L: turned without blur or hole - unturned | acquisition PDFS | -0.20 [-0.22, -0.19] | -0.17 [-0.20, -0.15] |
| L: turned without blur or hole - unturned | scanner Biograph_mMR | -0.21 [-0.24, -0.18] | -0.16 [-0.21, -0.13] |
| L: turned without blur or hole - unturned | scanner Prisma_fit | -0.23 [-0.23, -0.23] | -0.18 [-0.18, -0.18] |
| L: turned without blur or hole - unturned | scanner Skyra | -0.25 [-0.28, -0.23] | -0.18 [-0.21, -0.15] |
| L: turned without blur or hole - unturned | abs_angle 0-5 deg | -0.08 [-0.08, -0.07] | -0.05 [-0.06, -0.04] |
| L: turned without blur or hole - unturned | abs_angle 5-10 deg | -0.23 [-0.26, -0.21] | -0.19 [-0.26, -0.14] |
| L: turned without blur or hole - unturned | abs_angle 10-15 deg | -0.42 [-0.45, -0.39] | -0.28 [-0.32, -0.25] |
| L: there and back - unturned | acquisition PD | -0.81 [-0.85, -0.77] | -0.47 [-0.50, -0.43] |
| L: there and back - unturned | acquisition PDFS | -0.67 [-0.70, -0.64] | -0.58 [-0.62, -0.55] |
| L: there and back - unturned | scanner Biograph_mMR | -0.68 [-0.74, -0.62] | -0.49 [-0.60, -0.40] |
| L: there and back - unturned | scanner Prisma_fit | -0.72 [-0.72, -0.72] | -0.62 [-0.62, -0.62] |
| L: there and back - unturned | scanner Skyra | -0.75 [-0.79, -0.72] | -0.53 [-0.56, -0.50] |
| L: there and back - unturned | abs_angle 0-5 deg | -0.73 [-0.76, -0.70] | -0.50 [-0.53, -0.47] |
| L: there and back - unturned | abs_angle 5-10 deg | -0.76 [-0.80, -0.71] | -0.54 [-0.58, -0.50] |
| L: there and back - unturned | abs_angle 10-15 deg | -0.73 [-0.77, -0.70] | -0.54 [-0.58, -0.51] |
| T: direction, holed bilinear (frozen part A) | acquisition PD | +0.45 [+0.40, +0.50] | +0.59 [+0.52, +0.67] |
| T: direction, holed bilinear (frozen part A) | acquisition PDFS | +0.23 [+0.21, +0.26] | +0.31 [+0.27, +0.35] |
| T: direction, holed bilinear (frozen part A) | scanner Biograph_mMR | +0.30 [+0.22, +0.41] | +0.39 [+0.28, +0.53] |
| T: direction, holed bilinear (frozen part A) | scanner Prisma_fit | +0.31 [+0.31, +0.31] | +0.42 [+0.42, +0.42] |
| T: direction, holed bilinear (frozen part A) | scanner Skyra | +0.35 [+0.31, +0.40] | +0.46 [+0.40, +0.54] |
| T: direction, holed bilinear (frozen part A) | abs_angle 0-5 deg | +0.05 [+0.04, +0.07] | +0.06 [+0.04, +0.08] |
| T: direction, holed bilinear (frozen part A) | abs_angle 5-10 deg | +0.28 [+0.23, +0.32] | +0.29 [+0.23, +0.36] |
| T: direction, holed bilinear (frozen part A) | abs_angle 10-15 deg | +0.67 [+0.59, +0.76] | +0.97 [+0.83, +1.11] |
| T: direction, filled bilinear | acquisition PD | +0.27 [+0.24, +0.29] | +0.17 [+0.15, +0.19] |
| T: direction, filled bilinear | acquisition PDFS | +0.17 [+0.15, +0.19] | +0.16 [+0.15, +0.17] |
| T: direction, filled bilinear | scanner Biograph_mMR | +0.21 [+0.16, +0.26] | +0.16 [+0.13, +0.20] |
| T: direction, filled bilinear | scanner Prisma_fit | +0.21 [+0.21, +0.21] | +0.18 [+0.18, +0.18] |
| T: direction, filled bilinear | scanner Skyra | +0.22 [+0.20, +0.24] | +0.16 [+0.16, +0.18] |
| T: direction, filled bilinear | abs_angle 0-5 deg | +0.03 [+0.02, +0.04] | +0.02 [+0.02, +0.03] |
| T: direction, filled bilinear | abs_angle 5-10 deg | +0.19 [+0.17, +0.21] | +0.13 [+0.12, +0.14] |
| T: direction, filled bilinear | abs_angle 10-15 deg | +0.43 [+0.38, +0.47] | +0.33 [+0.31, +0.35] |
| T: direction, filled nearest | acquisition PD | +0.27 [+0.25, +0.30] | +0.15 [+0.10, +0.19] |
| T: direction, filled nearest | acquisition PDFS | +0.17 [+0.14, +0.20] | +0.14 [+0.07, +0.20] |
| T: direction, filled nearest | scanner Biograph_mMR | +0.17 [+0.09, +0.25] | +0.05 [-0.10, +0.17] |
| T: direction, filled nearest | scanner Prisma_fit | +0.23 [+0.23, +0.23] | +0.29 [+0.29, +0.29] |
| T: direction, filled nearest | scanner Skyra | +0.23 [+0.21, +0.26] | +0.17 [+0.13, +0.20] |
| T: direction, filled nearest | abs_angle 0-5 deg | +0.03 [+0.02, +0.04] | +0.01 [-0.01, +0.03] |
| T: direction, filled nearest | abs_angle 5-10 deg | +0.21 [+0.18, +0.23] | +0.16 [+0.13, +0.21] |
| T: direction, filled nearest | abs_angle 10-15 deg | +0.42 [+0.36, +0.47] | +0.26 [+0.15, +0.35] |
| T: hole cost (holed - filled, aligned bilinear) | acquisition PD | -0.52 [-0.64, -0.42] | -1.19 [-1.62, -0.86] |
| T: hole cost (holed - filled, aligned bilinear) | acquisition PDFS | -0.27 [-0.32, -0.23] | -0.63 [-0.77, -0.51] |
| T: hole cost (holed - filled, aligned bilinear) | scanner Biograph_mMR | -0.49 [-0.66, -0.32] | -1.11 [-1.58, -0.69] |
| T: hole cost (holed - filled, aligned bilinear) | scanner Prisma_fit | -0.29 [-0.29, -0.29] | -0.67 [-0.67, -0.67] |
| T: hole cost (holed - filled, aligned bilinear) | scanner Skyra | -0.38 [-0.46, -0.31] | -0.87 [-1.15, -0.66] |
| T: hole cost (holed - filled, aligned bilinear) | abs_angle 0-5 deg | -0.12 [-0.16, -0.09] | -0.28 [-0.46, -0.15] |
| T: hole cost (holed - filled, aligned bilinear) | abs_angle 5-10 deg | -0.44 [-0.59, -0.33] | -1.00 [-1.49, -0.67] |
| T: hole cost (holed - filled, aligned bilinear) | abs_angle 10-15 deg | -0.62 [-0.72, -0.53] | -1.42 [-1.72, -1.16] |
| T: hole cost (holed - filled, anti bilinear) | acquisition PD | -0.70 [-0.84, -0.59] | -1.61 [-2.05, -1.27] |
| T: hole cost (holed - filled, anti bilinear) | acquisition PDFS | -0.33 [-0.38, -0.29] | -0.78 [-0.93, -0.65] |
| T: hole cost (holed - filled, anti bilinear) | scanner Biograph_mMR | -0.58 [-0.77, -0.40] | -1.35 [-1.85, -0.90] |
| T: hole cost (holed - filled, anti bilinear) | scanner Prisma_fit | -0.39 [-0.39, -0.39] | -0.90 [-0.90, -0.90] |
| T: hole cost (holed - filled, anti bilinear) | scanner Skyra | -0.50 [-0.61, -0.42] | -1.17 [-1.49, -0.92] |
| T: hole cost (holed - filled, anti bilinear) | abs_angle 0-5 deg | -0.14 [-0.19, -0.11] | -0.32 [-0.50, -0.18] |
| T: hole cost (holed - filled, anti bilinear) | abs_angle 5-10 deg | -0.52 [-0.69, -0.40] | -1.17 [-1.67, -0.81] |
| T: hole cost (holed - filled, anti bilinear) | abs_angle 10-15 deg | -0.87 [-0.98, -0.76] | -2.06 [-2.38, -1.76] |
| T: blur cost (bilinear - nearest, aligned) | acquisition PD | -0.16 [-0.17, -0.14] | -0.02 [-0.05, +0.03] |
| T: blur cost (bilinear - nearest, aligned) | acquisition PDFS | -0.13 [-0.15, -0.11] | -0.04 [-0.08, +0.03] |
| T: blur cost (bilinear - nearest, aligned) | scanner Biograph_mMR | -0.11 [-0.15, -0.06] | +0.04 [-0.07, +0.19] |
| T: blur cost (bilinear - nearest, aligned) | scanner Prisma_fit | -0.14 [-0.14, -0.14] | -0.09 [-0.09, -0.09] |
| T: blur cost (bilinear - nearest, aligned) | scanner Skyra | -0.15 [-0.16, -0.14] | -0.04 [-0.07, -0.01] |
| T: blur cost (bilinear - nearest, aligned) | abs_angle 0-5 deg | -0.17 [-0.18, -0.16] | -0.07 [-0.08, -0.04] |
| T: blur cost (bilinear - nearest, aligned) | abs_angle 5-10 deg | -0.16 [-0.17, -0.14] | -0.06 [-0.08, -0.03] |
| T: blur cost (bilinear - nearest, aligned) | abs_angle 10-15 deg | -0.11 [-0.13, -0.07] | +0.04 [-0.04, +0.14] |
| T: turned without blur or hole - unturned | acquisition PD | -0.02 [-0.03, -0.01] | -0.04 [-0.09, -0.01] |
| T: turned without blur or hole - unturned | acquisition PDFS | -0.02 [-0.05, -0.00] | -0.05 [-0.11, -0.01] |
| T: turned without blur or hole - unturned | scanner Biograph_mMR | -0.04 [-0.11, +0.00] | -0.11 [-0.26, -0.00] |
| T: turned without blur or hole - unturned | scanner Prisma_fit | +0.01 [+0.01, +0.01] | +0.01 [+0.01, +0.01] |
| T: turned without blur or hole - unturned | scanner Skyra | -0.01 [-0.02, -0.00] | -0.03 [-0.07, -0.01] |
| T: turned without blur or hole - unturned | abs_angle 0-5 deg | -0.02 [-0.02, -0.01] | -0.02 [-0.04, -0.00] |
| T: turned without blur or hole - unturned | abs_angle 5-10 deg | -0.02 [-0.03, -0.00] | -0.02 [-0.05, -0.01] |
| T: turned without blur or hole - unturned | abs_angle 10-15 deg | -0.02 [-0.06, +0.01] | -0.10 [-0.20, -0.01] |
| T: there and back - unturned | acquisition PD | -0.28 [-0.30, -0.27] | -0.13 [-0.14, -0.12] |
| T: there and back - unturned | acquisition PDFS | -0.23 [-0.25, -0.22] | -0.15 [-0.16, -0.14] |
| T: there and back - unturned | scanner Biograph_mMR | -0.24 [-0.27, -0.21] | -0.13 [-0.16, -0.11] |
| T: there and back - unturned | scanner Prisma_fit | -0.23 [-0.23, -0.23] | -0.15 [-0.15, -0.15] |
| T: there and back - unturned | scanner Skyra | -0.26 [-0.28, -0.25] | -0.14 [-0.15, -0.13] |
| T: there and back - unturned | abs_angle 0-5 deg | -0.25 [-0.26, -0.24] | -0.13 [-0.13, -0.12] |
| T: there and back - unturned | abs_angle 5-10 deg | -0.27 [-0.28, -0.25] | -0.14 [-0.15, -0.13] |
| T: there and back - unturned | abs_angle 10-15 deg | -0.26 [-0.27, -0.24] | -0.15 [-0.16, -0.14] |
| T turned nearest - L unturned | acquisition PD | -0.04 [-0.07, -0.02] | +0.05 [-0.00, +0.09] |
| T turned nearest - L unturned | acquisition PDFS | -0.18 [-0.21, -0.15] | -0.02 [-0.07, +0.02] |
| T turned nearest - L unturned | scanner Biograph_mMR | -0.14 [-0.23, -0.06] | -0.05 [-0.18, +0.07] |
| T turned nearest - L unturned | scanner Prisma_fit | -0.16 [-0.16, -0.16] | +0.01 [+0.01, +0.01] |
| T turned nearest - L unturned | scanner Skyra | -0.11 [-0.13, -0.08] | +0.03 [-0.00, +0.05] |
| T turned nearest - L unturned | abs_angle 0-5 deg | -0.11 [-0.13, -0.08] | +0.04 [+0.01, +0.06] |
| T turned nearest - L unturned | abs_angle 5-10 deg | -0.11 [-0.14, -0.08] | +0.03 [-0.00, +0.06] |
| T turned nearest - L unturned | abs_angle 10-15 deg | -0.13 [-0.17, -0.09] | -0.03 [-0.13, +0.05] |
| T unturned - L unturned | acquisition PD | -0.03 [-0.05, -0.01] | +0.09 [+0.08, +0.11] |
| T unturned - L unturned | acquisition PDFS | -0.16 [-0.19, -0.14] | +0.03 [-0.00, +0.06] |
| T unturned - L unturned | scanner Biograph_mMR | -0.10 [-0.17, -0.04] | +0.06 [-0.01, +0.14] |
| T unturned - L unturned | scanner Prisma_fit | -0.17 [-0.17, -0.17] | +0.00 [+0.00, +0.00] |
| T unturned - L unturned | scanner Skyra | -0.09 [-0.12, -0.07] | +0.06 [+0.04, +0.08] |
| T unturned - L unturned | abs_angle 0-5 deg | -0.09 [-0.12, -0.06] | +0.06 [+0.03, +0.08] |
| T unturned - L unturned | abs_angle 5-10 deg | -0.09 [-0.12, -0.06] | +0.05 [+0.03, +0.08] |
| T unturned - L unturned | abs_angle 10-15 deg | -0.10 [-0.13, -0.07] | +0.07 [+0.04, +0.09] |
