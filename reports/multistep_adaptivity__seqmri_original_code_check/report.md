# Does the authors' SeqMRI code score the same as our port on our data? (2026-12-28)

| | |
|---|---|
| Code | results produced at `be4e5db` (run state 5: rescoring, curves, summary and figures (analysis only)); branch `exp/multistep_adaptivity__seqmri_original_code_check` |
| Metric mask | **full_image**: no mask: the whole image, as the SeqMRI paper scores single-coil knee (skimage SSIM / PSNR, data range = target max); not comparable to apodized- or legacy-mask numbers |
| Runs | 2 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 9 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |
| Training commit | not recorded for these runs (they predate `run_info.json`) |

Training commits, by hand: the authors' code is `cf503ae`, launched by run state 4 `da6a682`; the port trained at `5245ab3`.

- **Status:** merged on 2026-12-28 (user verdict: merge).
- **Branch:** `exp/multistep_adaptivity__seqmri_original_code_check`. Proposal `a0433c3` (frozen). Run states: 1 `d483339`,
  2 `adf5aee`, 3 `06f45a8` (converter, environment and scorer for CoreHPC; the training jobs never started there),
  4 `da6a682` (the training), 5 `be4e5db` (analysis only).
- **Proposal vs outcome:**

  | Frozen criterion | Authors' code | Our port | Difference | Verdict |
  |---|---|---|---|---|
  | Authors' code, scored by their tester, within 0.3 SSIM ×100 of our port | 94.55 | 94.53 | +0.02 | **met** |

- **Recommendation:** merge. Our LOUPE port is validated in this setting.

## Question

Our port of the original SeqMRI code scores an upright LOUPE at 94.53 SSIM ×100, where the paper reports 90.60 (2D sampling,
8×). Does that 3.9-point gap come from our port? This is the check that
`reports/multistep_adaptivity__seqmri_paper_replication/report.md` planned and did not run.

Conventions: SSIM ×100 and PSNR (dB) are per slice on the whole 128 × 128 magnitude image, averaged over slices. Differences
are authors' minus ours. Masks are shown with DC in the middle.

## Runs compared

Both: LOUPE (one learned sampling map) with a U-Net, emulated single-coil knee, 8×, 16 × 16 centre always sampled, upright
slices, SSIM loss, lr 1e-3 halved every 10 epochs, 50 epochs, batch 16, seed 42, best-on-validation checkpoint.

| Run | Code | Environment | Best epoch | Val SSIM ×100 at epoch 50 | Test SSIM ×100 | Test PSNR (dB) |
|---|---|---|---|---|---|---|
| orig_L_s42_up | the authors' repository at its root commit `cf503ae`, source files unmodified | torch 1.7.1 + CUDA 11.0, RTX A6000 | 48 | 94.68 | 94.55 | 36.81 |
| L_s42_up | our port (parked branch, `32523e2`); existing run, not retrained | current torch | 48 | 94.63 | 94.53 | 36.80 |

Test split: 49 volumes, 1,851 slices, all 3T; PD 24 volumes, PDFS 25; Skyra 39, Biograph mMR 9, Prisma 1.
Checkpoints: `/export/scratch/bkadota/seqmri_original_code_check/runs/orig_L_s42_up` and
`~/data/seqmri_checkpoints/seqmri_paper_replication/L_s42_up`. Both curves are in wandb project `seqmri_paper_replication`.

## Methods

1. **Same data** (`scripts/seqmri_original/write_h5.py`): our emulated slices, written in the file layout the authors' loader
   reads. Their loader divides by a fixed constant and ours by another, so the files are scaled by the ratio and both networks
   see the same values.
2. **Environment** (`scripts/seqmri_original/env_freeze.txt`, `scripts/seqmri_original/check_gpu.py`): the torch version their
   install guide names, run directly with no replacement FFT. Before training, FFT, inverse FFT and convolution gradients on
   the GPU matched the CPU to a relative error of 3e-7, 3e-7 and 7e-6.
3. **Training** (`scripts/launch/local/multistep_adaptivity__seqmri_original_code_check/train.sh`): their LOUPE command with
   their released 2D 8× settings. A one-epoch trial passed first.
4. **Their scores** (`scripts/seqmri_original/score.py`): their tester and metric functions, with each slice's values recorded.
5. **Our scorer on both networks** (`scripts/seqmri_original/rescore.py`): the authors' weights load into our model class with
   no missing or unexpected keys. Each network is scored with three mask-draw seeds, because LOUPE draws a new mask per slice.
6. **Comparison** (`scripts/seqmri_original/curves.py`, `scripts/seqmri_original/summarize.py`): paired per-slice differences;
   95% interval from resampling the 49 volumes 10,000 times.

## Results

**Scores agree whichever scorer is used.** Our scorer reproduces the port's stored score on every slice exactly.

| Weights | Scorer | SSIM ×100 | PSNR (dB) |
|---|---|---|---|
| Authors' | their tester | 94.548 | 36.812 |
| Authors' | ours, three draw seeds | 94.544, 94.542, 94.544 | 36.806, 36.806, 36.804 |
| Port | ours, three draw seeds | 94.527, 94.530, 94.524 | 36.796, 36.793, 36.794 |

**The differences are the size of the seed spread.** Three tilted LOUPE seeds of the port span 0.02 SSIM points, and the
criterion allowed 0.3.

| Comparison | Slices | SSIM ×100 | PSNR (dB) |
|---|---|---|---|
| Authors' − ours, each with its own scorer (frozen comparison) | all | +0.021 [+0.003, +0.039] | +0.016 [+0.003, +0.028] |
| Authors' − ours, our scorer on both | all | +0.016 [+0.000, +0.032] | +0.011 [−0.001, +0.022] |
| Their tester − our scorer, authors' weights (scoring alone) | all | +0.005 [−0.000, +0.009] | +0.007 [+0.002, +0.011] |

**The agreement holds in every acquisition group** (frozen comparison).

| Group | Volumes / slices | Authors' SSIM ×100 | Port SSIM ×100 | Difference | PSNR difference (dB) |
|---|---|---|---|---|---|
| PD | 24 / 929 | 96.33 | 96.30 | +0.030 [−0.001, +0.063] | +0.010 [−0.010, +0.030] |
| PDFS | 25 / 922 | 92.75 | 92.74 | +0.011 [−0.003, +0.026] | +0.021 [+0.006, +0.036] |
| Skyra | 39 / 1,464 | 94.76 | 94.74 | +0.025 [+0.007, +0.046] | +0.019 [+0.006, +0.032] |
| Biograph mMR | 9 / 349 | 94.10 | 94.09 | +0.002 [−0.047, +0.041] | −0.009 [−0.042, +0.020] |
| Prisma | 1 / 38 | 90.54 | 90.52 | +0.023 (one volume, no interval) | +0.105 (one volume, no interval) |

**Both learn the same sampling density.** Outside the always-sampled centre the two maps correlate at 0.86 pixel by pixel and
0.98 after a 2-pixel blur. Mean sampling probability in 8-pixel rings differs by at most 0.01. They disagree mainly at the edge
of the fully sampled core (`figures/sampling_maps.png`).

**Mean NMSE differs, but only through nearly empty slices.** With our scorer it is 0.031 for the authors' weights and 0.039 for
the port. Leaving out 14 slices where either network's NMSE exceeds 0.5, it is 0.0076 and 0.0077; the medians are 0.0061 and
0.0060. The slices driving the gap are the first one or two of their volumes, and both networks fail on them.

**Training follows the same path** (`figures/training_curves.png`): training SSIM ×100 ends at 94.04 for the authors' code and
94.00 for the port, and both pick epoch 48.

## Conclusions

- Our LOUPE port and scorer match the original code: 94.55 against 94.53 SSIM ×100 on the same data.
- The 3.9-point gap to the paper's 90.60 is therefore not caused by the port. The authors' own code scores 94.55 here.
- Hypothesis, untested: the gap comes from the data. Ours is single-coil k-space emulated from multicoil scans, not fastMRI's
  released single-coil files. This run cannot tell that apart from the paper having used settings other than the released ones.
- The parked tilt results can be cited without the "port not validated" caveat for their LOUPE arms. For the SeqMRI arms the
  caveat only shrinks, because this check did not train the authors' sequential sampler.

## Caveats

- **LOUPE only.** The port's SeqMRI sampler (runs F and Fb) shares the U-Net, mask draw, loss, loader and scorer tested here,
  but its own network and step loop were not compared with the original.
- **Upright slices only.** The port's ±15° slice rotation was not exercised.
- **Shared data.** Both codes read our emulated slices, so an error in the emulation would affect both and not show here.
- **One seed per code.** The intervals cover the choice of test volumes, not training randomness; the +0.02 difference should not
  be read as the authors' code being better. Seed 42 does not give the two codes the same starting weights or data order.
- **Compute moved** from CoreHPC to lab GPU 2 after two days in the queue; flags and data are unchanged.
- **Added after the freeze:** the three draw seeds, the comparison of sampling maps, and the NMSE breakdown (its 0.5 cut-off was
  chosen after looking).
- The authors' checkpoint is on scratch storage only.

## Figures

- `figures/training_curves.png`: validation and training SSIM per epoch, both codes.
- `figures/recons.png`: three test slices with both reconstructions, error maps (×5) and one mask draw each.
- `figures/sampling_maps.png`: both learned sampling maps and their blurred difference.

## Next steps

1. To settle the data question, score both checkpoints on fastMRI's released single-coil knee validation files, which contain
   the paper's test volumes. No training is needed.
2. If the SeqMRI arms are cited, train the authors' 4-step sampler once (seed 42, upright) and compare it with `F_s42_up`.

## Reproduce

`bash reports/multistep_adaptivity__seqmri_original_code_check/run.sh` from the repo root (one GPU, about 2 minutes). It needs both
checkpoints, the torch 1.7.1 environment and original checkout under `/export/scratch/bkadota/seqmri_original_code_check`, the
emulated set in `~/data/seqmri_paper_replication/esc`, and commit `32523e2`, from which it extracts the port's code. Retraining:
`GPU=2 bash scripts/launch/local/multistep_adaptivity__seqmri_original_code_check/train.sh`, about 3 hours on an RTX A6000.
`scripts/seqmri_original/log_wandb.py` copied the authors' curves to wandb.
Check: `python scripts/report_manifest.py check reports/multistep_adaptivity__seqmri_original_code_check`.
