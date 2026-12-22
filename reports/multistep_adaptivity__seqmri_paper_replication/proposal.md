# Does SeqMRI's sampler adapt to a ±15° tilt in the paper's own setting? (proposal, 2026-12-17)

| | |
|---|---|
| Status | **Frozen 2026-12-17** as the first commit on `exp/multistep_adaptivity__seqmri_paper_replication`. Plan approved by the owner on 2026-12-17 ("Emulate single coil"). The success criteria do not change after this commit; any change is stated in the report with its reason. |
| `main` | `c1ef273`, clean. 5 commits ahead of origin and not fetched: the SSH agent is gone, and the owner said to leave pushing for now. |

- **Topic / branch / report:** `multistep_adaptivity__seqmri_paper_replication` · `exp/multistep_adaptivity__seqmri_paper_replication`
  · `reports/multistep_adaptivity__seqmri_paper_replication/`.
- **Follows:** `reports/multistep_adaptivity__seqmri_rotation15/` (parked). On multicoil FLAIR, F's masks turned with the
  tilt only +0.13 more than its data-blind twin's (bar +0.3), and F tied LOUPE (+0.06 dB).

## Question

Does the SeqMRI paper's sampler adapt to a per-slice tilt (±15°) in the paper's own setting? And how much could turning
the mask with the tilt be worth at all, there and in our FLAIR setting?

If F follows the tilt there, a factor ladder (a later branch) changes one setting at a time toward ours to find what kills
it. If it does not, the paper's teaser was not evidence of adaptivity, and tilt is not where adaptivity pays.

## Why the paper's setting may differ from ours (each a testable factor)

| Factor | Paper (single-coil knee) | Ours (multicoil FLAIR) |
|---|---|---|
| Grid | 128 × 128 centre crop of the 640 × 368 k-space (low-res, full readout FOV incl. 2× oversampling) | 320 × 320 |
| Coils | 1 (fastMRI emulated single coil) | 15-20, E2E VarNet |
| Calibration | 16 × 16 = 12.5% of the R = 8 budget | 10 × 10 ≈ 1% |
| Anatomy | coronal knee, strong straight edges | axial brain, near-elliptical |
| Target / loss | magnitude of the single-coil image; SSIM loss | RSS; L1 |
| Recon | U-Net, 64 channels, 4 pools, residual over the zero-filled magnitude | 6 × 18 VarNet |
| Rotation | `scipy.ndimage.rotate` (cubic spline) on k-space before the crop | three-shear Fourier rotation of coil images |

The paper's released training commands train upright (`ROTATE=0`). The tilt appears only in the teaser, without a
data-blind twin, and how the teaser model was trained is not recorded.

## Data: emulated single-coil knee (owner's choice, 2026-12-17)

fastMRI single-coil knee is not on disk. It is emulated from the multicoil knee on CoreHPC (973 train volumes; the paper's
48-volume val and 49-volume test splits come from official val), following the fastMRI method (Tygert & Zbontar,
arXiv 1811.08026): per slice, complex coil weights fitted by least squares so that the weighted coil sum matches the RSS
image. Built by `scripts/seqmri_paper/build_esc_knee.py` on a CoreHPC CPU node, stored as a 192 × 192 centre crop of each
slice's k-space (enough for any ±15° turn of the 128 crop) on `~/data`. Checks before training: crop-then-rotate equals
rotate-then-crop inside the 128 crop; the normalisation constant against the paper's 7.07e-7; image realness (imaginary
energy share).

## Arms (all ported from root commit `cf503ae` into `activemri/seqmri_paper/`, paper hyperparameters)

R = 8, 2D point sampling, 16 × 16 centre preselected, SSIM loss, Adam, StepLR every 10 epochs ×0.5, 50 epochs, batch 16,
best-on-val checkpoint as in the paper (last also scored).

| Label | Model | lr | Tilt | Seeds |
|---|---|---|---|---|
| L | LOUPE (slope 5, straight-through sampling) + U-Net | 1e-3 | ±15° | 42, 43, 44 |
| F | SeqMRI, T = 4 steps, sampler reads the data | 5e-5 | ±15° | 42, 43, 44 |
| Fb | F's data-blind twin: sampler input replaced by a fixed random tensor (the code's `fixed_input`), T = 4 | 5e-5 | ±15° | 42, 43, 44 |
| L_up, F_up | upright anchors against the paper's numbers | as above | none | 42 |

Tilt: one fixed angle per slice, uniform in ±15°, `np.random.seed(42)` over the dataset order, train/val/test, as in
`cf503ae`.

## Readouts

- **SSIM ×100 and PSNR (dB)**, as in the paper: per slice on the 128 × 128 magnitude image, skimage, data range = the
  target's max, full image. This is not the apodized metric mask (that mask is defined for our 320 grid); the paper's
  metric is used so the anchor is comparable.
- **w (final step)**: the rotation probe of `seqmri_rotation15`. Each test slice is scored upright and turned by ±7.5° and
  ±15°. With p the step's density upright, q turned, R_θ p the upright density turned, z standardised over the grid outside
  the centre: d = z(R_θ p) − z(p), w = ⟨z(q) − z(p), d⟩ / ⟨d, d⟩. 0 means the density stays put; 1 means it turns fully.
- **Turning ceiling** (training-free): L_up scored on tilted test slices with its probability map turned by each slice's
  true angle, against the map left as is. Paired SSIM and PSNR difference. This is the most any tilt-following mask can
  gain for that reconstructor. The same ceiling is computed for our FLAIR LOUPE (L_fscr1, upright) on the tilted dev half
  with the `seqmri_rotation15` rotation.
- CIs: 95% volume-cluster bootstrap, 10,000 draws, on the 49-volume test split. Strata: field strength and PD/PDFS.

## Success criteria (frozen)

1. **The mask follows the tilt:** final-step w gap F − Fb ≥ 0.3 averaged over 3 seeds, and ≥ 0.2 in every seed.
2. **It pays:** F − Fb SSIM > 0 with CI above 0 in all 3 seeds, and F − L (pooled over seeds, slices paired by seed)
   SSIM > 0 with CI above 0.

Both met: the paper's adaptivity replicates; next is the factor ladder. Criterion 1 met and 2 not: the mask turns but it
does not pay. Criterion 1 not met: the teaser does not replicate here; park.

**Validity checks (not success criteria):** L_up within 2 SSIM points of the paper's 8× LOUPE (90.60), and F_up − L_up
the same sign as the paper's (+0.47). If the anchor fails, the port or the emulated data is suspect: compare against the
original code in an old-torch environment before reading the tilt arms.

## Expected outcomes

- Prior: in the original paper F beat LOUPE by +0.47 SSIM at 8× upright; our multicoil results put most of any F gain
  on twin weakness and data-set structure, so a w gap below 0.3 is the more likely result.
- If the ceiling is large (≳ 0.5 SSIM) in the paper setting but ~0 for FLAIR, the setting explains the teaser, and
  tilt adaptivity is not worth pursuing on multicoil brain.

## Compute

- ESC build: one CoreHPC CPU job over 1,070 multicoil knee volumes (~1.1 TB read), output ~12 GB.
- Training: 11 runs at 128², local GPU 1 (the peer uses GPU 0), several runs at once on one A6000. The CoreHPC `gpu`
  partition is full; `large_gpu` (1-day limit) is the fallback. Crashed runs are rerun in full.
- Ceiling and probe: local GPU 1, under an hour each.
- Logged to wandb (project `seqmri_paper_replication`).
