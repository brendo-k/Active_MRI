# Summary (scripts/seqmri_paper/summarize_turning.py)

Tilted test split; PSNR in dB, SSIM x100; [95% volume-cluster bootstrap].

L rescored SSIM x100: {42: 94.77653492524031, 43: 94.77130119529325, 44: 94.7896768175164}; within 0.05 of the parked report: True

| Criterion (mean >= +0.10 dB and every seed interval above 0) | Mean of seeds | Seeds 42 / 43 / 44 | Verdict |
|---|---|---|---|
| A: Fb aligned-anti PSNR | +0.15 [+0.12, +0.18] | +0.12 [+0.10, +0.15] / +0.16 [+0.13, +0.19] / +0.18 [+0.14, +0.21] | met |
| B: T-L PSNR | -0.25 [-0.27, -0.22] | -0.19 [-0.23, -0.16] / -0.24 [-0.26, -0.21] / -0.31 [-0.34, -0.28] | not met |

| Run | SSIM x100 | PSNR (dB) |
|---|---|---|
| T_s42 | 94.75 | 36.32 |
| T_s43 | 94.79 | 36.35 |
| T_s44 | 94.78 | 36.28 |
| An_s42 | 94.75 | 36.31 |
| An_s43 | 94.73 | 36.25 |
| An_s44 | 94.72 | 36.27 |
| L_s42 | 94.78 | 36.51 |
| L_s43 | 94.77 | 36.59 |
| L_s44 | 94.79 | 36.58 |

| Part | Contrast | Group | SSIM x100 | PSNR (dB) |
|---|---|---|---|---|
| A | Fb: aligned-anti | s42 | +0.28 [+0.24, +0.33] | +0.12 [+0.10, +0.15] |
| A | Fb: aligned-anti | s43 | +0.32 [+0.27, +0.38] | +0.16 [+0.13, +0.19] |
| A | Fb: aligned-anti | s44 | +0.33 [+0.28, +0.39] | +0.18 [+0.14, +0.21] |
| A | Fb: aligned-anti | mean of seeds | +0.31 [+0.26, +0.37] | +0.15 [+0.12, +0.18] |
| A | Fb: aligned-anti | acquisition PD | +0.44 [+0.38, +0.50] | +0.24 [+0.21, +0.27] |
| A | Fb: aligned-anti | acquisition PDFS | +0.19 [+0.16, +0.22] | +0.07 [+0.05, +0.08] |
| A | Fb: aligned-anti | scanner Biograph_mMR | +0.30 [+0.20, +0.40] | +0.17 [+0.09, +0.26] |
| A | Fb: aligned-anti | scanner Prisma_fit | +0.21 [+0.21, +0.21] | +0.08 [+0.08, +0.08] |
| A | Fb: aligned-anti | scanner Skyra | +0.32 [+0.26, +0.38] | +0.15 [+0.12, +0.18] |
| A | Fb: aligned-anti | abs_angle 0-5 deg | +0.04 [+0.02, +0.05] | +0.01 [+0.00, +0.02] |
| A | Fb: aligned-anti | abs_angle 5-10 deg | +0.19 [+0.13, +0.26] | +0.10 [+0.07, +0.14] |
| A | Fb: aligned-anti | abs_angle 10-15 deg | +0.69 [+0.59, +0.80] | +0.33 [+0.27, +0.39] |
| A | Fb: aligned-fixed | s42 | -1.41 [-1.50, -1.32] | -1.13 [-1.23, -1.03] |
| A | Fb: aligned-fixed | s43 | -1.58 [-1.68, -1.47] | -1.21 [-1.32, -1.11] |
| A | Fb: aligned-fixed | s44 | -1.22 [-1.30, -1.15] | -0.93 [-1.02, -0.85] |
| A | Fb: aligned-fixed | mean of seeds | -1.40 [-1.49, -1.31] | -1.09 [-1.19, -1.00] |
| A | Fb: aligned-fixed | acquisition PD | -1.65 [-1.74, -1.57] | -1.37 [-1.47, -1.27] |
| A | Fb: aligned-fixed | acquisition PDFS | -1.15 [-1.23, -1.08] | -0.81 [-0.87, -0.76] |
| A | Fb: aligned-fixed | scanner Biograph_mMR | -1.30 [-1.51, -1.08] | -1.00 [-1.26, -0.77] |
| A | Fb: aligned-fixed | scanner Prisma_fit | -1.31 [-1.31, -1.31] | -0.91 [-0.91, -0.91] |
| A | Fb: aligned-fixed | scanner Skyra | -1.43 [-1.53, -1.33] | -1.12 [-1.23, -1.02] |
| A | Fb: aligned-fixed | abs_angle 0-5 deg | -1.01 [-1.08, -0.94] | -0.84 [-0.92, -0.76] |
| A | Fb: aligned-fixed | abs_angle 5-10 deg | -1.33 [-1.42, -1.25] | -1.06 [-1.17, -0.96] |
| A | Fb: aligned-fixed | abs_angle 10-15 deg | -1.84 [-1.99, -1.69] | -1.36 [-1.48, -1.24] |
| A | F: aligned-anti | s42 | +0.28 [+0.21, +0.35] | +0.06 [+0.04, +0.08] |
| A | F: aligned-anti | s43 | +0.35 [+0.28, +0.43] | +0.16 [+0.13, +0.20] |
| A | F: aligned-anti | s44 | +0.33 [+0.27, +0.40] | +0.16 [+0.13, +0.19] |
| A | F: aligned-anti | mean of seeds | +0.32 [+0.26, +0.39] | +0.13 [+0.10, +0.15] |
| A | F: aligned-anti | acquisition PD | +0.48 [+0.38, +0.59] | +0.19 [+0.16, +0.22] |
| A | F: aligned-anti | acquisition PDFS | +0.16 [+0.12, +0.20] | +0.06 [+0.05, +0.08] |
| A | F: aligned-anti | scanner Biograph_mMR | +0.23 [+0.15, +0.31] | +0.12 [+0.08, +0.17] |
| A | F: aligned-anti | scanner Prisma_fit | +0.19 [+0.19, +0.19] | +0.07 [+0.07, +0.07] |
| A | F: aligned-anti | scanner Skyra | +0.35 [+0.27, +0.43] | +0.13 [+0.10, +0.16] |
| A | F: aligned-anti | abs_angle 0-5 deg | +0.02 [+0.00, +0.03] | +0.01 [+0.00, +0.02] |
| A | F: aligned-anti | abs_angle 5-10 deg | +0.16 [+0.10, +0.23] | +0.07 [+0.04, +0.10] |
| A | F: aligned-anti | abs_angle 10-15 deg | +0.76 [+0.61, +0.92] | +0.29 [+0.23, +0.34] |
| A | F: aligned-fixed | s42 | -0.95 [-1.02, -0.88] | -0.76 [-0.82, -0.70] |
| A | F: aligned-fixed | s43 | -0.88 [-0.95, -0.80] | -0.67 [-0.72, -0.62] |
| A | F: aligned-fixed | s44 | -0.84 [-0.91, -0.77] | -0.57 [-0.62, -0.52] |
| A | F: aligned-fixed | mean of seeds | -0.89 [-0.96, -0.82] | -0.66 [-0.72, -0.61] |
| A | F: aligned-fixed | acquisition PD | -1.02 [-1.13, -0.92] | -0.79 [-0.86, -0.73] |
| A | F: aligned-fixed | acquisition PDFS | -0.75 [-0.81, -0.69] | -0.53 [-0.58, -0.49] |
| A | F: aligned-fixed | scanner Biograph_mMR | -0.77 [-0.92, -0.62] | -0.62 [-0.76, -0.47] |
| A | F: aligned-fixed | scanner Prisma_fit | -0.78 [-0.78, -0.78] | -0.54 [-0.54, -0.54] |
| A | F: aligned-fixed | scanner Skyra | -0.92 [-1.00, -0.84] | -0.68 [-0.74, -0.62] |
| A | F: aligned-fixed | abs_angle 0-5 deg | -0.25 [-0.28, -0.23] | -0.24 [-0.25, -0.22] |
| A | F: aligned-fixed | abs_angle 5-10 deg | -0.82 [-0.88, -0.76] | -0.66 [-0.72, -0.60] |
| A | F: aligned-fixed | abs_angle 10-15 deg | -1.55 [-1.71, -1.40] | -1.08 [-1.17, -0.98] |
| A | L: aligned-anti | s42 | +0.41 [+0.35, +0.48] | +0.24 [+0.20, +0.27] |
| A | L: aligned-anti | s43 | +0.41 [+0.35, +0.48] | +0.23 [+0.20, +0.27] |
| A | L: aligned-anti | s44 | +0.42 [+0.36, +0.48] | +0.23 [+0.19, +0.26] |
| A | L: aligned-anti | mean of seeds | +0.41 [+0.35, +0.48] | +0.23 [+0.20, +0.27] |
| A | L: aligned-anti | acquisition PD | +0.56 [+0.49, +0.65] | +0.33 [+0.29, +0.36] |
| A | L: aligned-anti | acquisition PDFS | +0.26 [+0.22, +0.30] | +0.14 [+0.12, +0.16] |
| A | L: aligned-anti | scanner Biograph_mMR | +0.38 [+0.24, +0.53] | +0.22 [+0.14, +0.31] |
| A | L: aligned-anti | scanner Prisma_fit | +0.36 [+0.36, +0.36] | +0.17 [+0.17, +0.17] |
| A | L: aligned-anti | scanner Skyra | +0.42 [+0.36, +0.50] | +0.24 [+0.20, +0.27] |
| A | L: aligned-anti | abs_angle 0-5 deg | +0.04 [+0.02, +0.07] | +0.03 [+0.02, +0.05] |
| A | L: aligned-anti | abs_angle 5-10 deg | +0.25 [+0.18, +0.33] | +0.18 [+0.14, +0.22] |
| A | L: aligned-anti | abs_angle 10-15 deg | +0.92 [+0.78, +1.07] | +0.47 [+0.40, +0.54] |
| A | L: aligned-fixed | s42 | -1.36 [-1.59, -1.19] | -1.05 [-1.13, -0.98] |
| A | L: aligned-fixed | s43 | -1.38 [-1.61, -1.19] | -1.05 [-1.13, -0.97] |
| A | L: aligned-fixed | s44 | -1.39 [-1.62, -1.21] | -1.07 [-1.16, -1.00] |
| A | L: aligned-fixed | mean of seeds | -1.38 [-1.61, -1.20] | -1.06 [-1.14, -0.98] |
| A | L: aligned-fixed | acquisition PD | -1.60 [-2.02, -1.28] | -1.24 [-1.34, -1.14] |
| A | L: aligned-fixed | acquisition PDFS | -1.16 [-1.30, -1.03] | -0.88 [-0.95, -0.82] |
| A | L: aligned-fixed | scanner Biograph_mMR | -1.52 [-1.94, -1.10] | -1.08 [-1.27, -0.89] |
| A | L: aligned-fixed | scanner Prisma_fit | -1.20 [-1.20, -1.20] | -0.95 [-0.95, -0.95] |
| A | L: aligned-fixed | scanner Skyra | -1.35 [-1.63, -1.15] | -1.06 [-1.15, -0.97] |
| A | L: aligned-fixed | abs_angle 0-5 deg | -0.66 [-0.83, -0.55] | -0.71 [-0.76, -0.66] |
| A | L: aligned-fixed | abs_angle 5-10 deg | -1.48 [-1.97, -1.15] | -1.10 [-1.24, -0.98] |
| A | L: aligned-fixed | abs_angle 10-15 deg | -1.97 [-2.26, -1.72] | -1.36 [-1.47, -1.25] |
| B | T-L | s42 | -0.02 [-0.04, -0.00] | -0.19 [-0.23, -0.16] |
| B | T-L | s43 | +0.02 [+0.00, +0.04] | -0.24 [-0.26, -0.21] |
| B | T-L | s44 | -0.01 [-0.04, +0.01] | -0.31 [-0.34, -0.28] |
| B | T-L | mean of seeds | -0.00 [-0.02, +0.01] | -0.25 [-0.27, -0.22] |
| B | T-L | acquisition PD | +0.04 [+0.02, +0.06] | -0.19 [-0.21, -0.16] |
| B | T-L | acquisition PDFS | -0.05 [-0.07, -0.03] | -0.31 [-0.33, -0.28] |
| B | T-L | scanner Biograph_mMR | +0.00 [-0.07, +0.07] | -0.24 [-0.31, -0.18] |
| B | T-L | scanner Prisma_fit | -0.07 [-0.07, -0.07] | -0.30 [-0.30, -0.30] |
| B | T-L | scanner Skyra | -0.00 [-0.02, +0.01] | -0.24 [-0.27, -0.22] |
| B | T-L | abs_angle 0-5 deg | -0.03 [-0.05, -0.01] | -0.27 [-0.30, -0.24] |
| B | T-L | abs_angle 5-10 deg | -0.02 [-0.04, +0.01] | -0.25 [-0.28, -0.23] |
| B | T-L | abs_angle 10-15 deg | +0.03 [+0.00, +0.05] | -0.22 [-0.25, -0.19] |
| B | T-An | s42 | +0.01 [-0.01, +0.02] | +0.01 [-0.02, +0.03] |
| B | T-An | s43 | +0.06 [+0.05, +0.07] | +0.11 [+0.08, +0.13] |
| B | T-An | s44 | +0.05 [+0.04, +0.06] | +0.00 [-0.02, +0.03] |
| B | T-An | mean of seeds | +0.04 [+0.03, +0.05] | +0.04 [+0.02, +0.06] |
| B | T-An | acquisition PD | +0.03 [+0.01, +0.04] | +0.06 [+0.03, +0.09] |
| B | T-An | acquisition PDFS | +0.05 [+0.04, +0.06] | +0.02 [-0.00, +0.03] |
| B | T-An | scanner Biograph_mMR | +0.05 [+0.03, +0.06] | +0.06 [+0.01, +0.11] |
| B | T-An | scanner Prisma_fit | +0.02 [+0.02, +0.02] | -0.15 [-0.15, -0.15] |
| B | T-An | scanner Skyra | +0.04 [+0.02, +0.05] | +0.04 [+0.02, +0.06] |
| B | T-An | abs_angle 0-5 deg | +0.02 [+0.01, +0.03] | +0.00 [-0.03, +0.03] |
| B | T-An | abs_angle 5-10 deg | +0.03 [+0.02, +0.05] | +0.04 [-0.00, +0.06] |
| B | T-An | abs_angle 10-15 deg | +0.06 [+0.05, +0.08] | +0.08 [+0.05, +0.10] |
| B | An-L | s42 | -0.03 [-0.06, -0.00] | -0.20 [-0.24, -0.16] |
| B | An-L | s43 | -0.04 [-0.06, -0.02] | -0.34 [-0.37, -0.32] |
| B | An-L | s44 | -0.07 [-0.09, -0.04] | -0.31 [-0.34, -0.29] |
| B | An-L | mean of seeds | -0.04 [-0.07, -0.02] | -0.28 [-0.31, -0.26] |
| B | An-L | acquisition PD | +0.01 [-0.01, +0.03] | -0.25 [-0.28, -0.22] |
| B | An-L | acquisition PDFS | -0.10 [-0.13, -0.08] | -0.32 [-0.36, -0.29] |
| B | An-L | scanner Biograph_mMR | -0.05 [-0.12, +0.02] | -0.30 [-0.35, -0.25] |
| B | An-L | scanner Prisma_fit | -0.09 [-0.09, -0.09] | -0.15 [-0.15, -0.15] |
| B | An-L | scanner Skyra | -0.04 [-0.07, -0.02] | -0.28 [-0.31, -0.26] |
| B | An-L | abs_angle 0-5 deg | -0.05 [-0.07, -0.02] | -0.27 [-0.31, -0.23] |
| B | An-L | abs_angle 5-10 deg | -0.05 [-0.07, -0.02] | -0.29 [-0.32, -0.25] |
| B | An-L | abs_angle 10-15 deg | -0.04 [-0.07, -0.01] | -0.29 [-0.32, -0.26] |
