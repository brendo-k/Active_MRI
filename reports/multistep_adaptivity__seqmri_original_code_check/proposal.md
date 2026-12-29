# Proposal: does the authors' SeqMRI code score the same as our port on our data?

Approved by the user 2026-12-26 ("Yes, run on corehpc"). This is the validity guard (V1) that the parked
`reports/multistep_adaptivity__seqmri_paper_replication/report.md` (branch tip 32523e2) did not run.
Branch `exp/multistep_adaptivity__seqmri_original_code_check`; report folder `reports/multistep_adaptivity__seqmri_original_code_check/`.

## Question

Our upright LOUPE anchor `L_s42_up` scores 94.53 SSIM x100 where the paper reports 90.60 (2D, 8x). Is that gap from our
port, or from our data (single-coil k-space emulated from multicoil, not fastMRI's released single-coil files)?

## Control and experiment

- **Control:** `L_s42_up`, our port, upright, seed 42: 94.53 SSIM x100, 36.80 dB (existing run, not retrained).
- **Experiment:** the authors' code at the repository's root commit cf503ae, source files unmodified: their LOUPE model,
  loader, trainer and tester, with their released 2D 8x LOUPE settings (16 x 16 centre, SSIM loss, lr 1e-3 halved every
  10 epochs, 50 epochs, batch 16, ROTATE 0, seed 42).
- **Same data:** our emulated set written as h5 files in the layout their loader reads. Their loader divides by a
  hard-coded constant (7.072e-7); ours by our own training mean (8.652e-6). The files are scaled by the ratio, so both
  models see identical values. Train 34,742 slices, val 48 volumes, test 49 volumes (1,851 slices).
- **Environment:** torch 1.7.1, as their install guide says. If its GPU FFT does not work on CoreHPC's GPUs, a small
  wrapper outside their source supplies `torch.fft` / `torch.ifft` with the old call signature on a newer torch, first
  checked against torch 1.7.1 on CPU (relative error below 1e-5). The report states which was used.

## Success criterion

The authors' code, scored by their tester on the test split, is within **0.3 SSIM x100 points** of 94.53.

- **Met:** the port is validated in this setting, and the 3.9-point gap to the paper comes from outside the port, most
  likely the data.
- **Not met:** the port differs from the original; find the difference before citing the parked results.
- **Expected:** met.

One seed. The three tilted L seeds of the port span 0.02 SSIM points, so 0.3 is well above seed spread.

Secondary: PSNR difference; per-slice paired differences with a 95% volume-cluster bootstrap, pooled and by acquisition;
training curves beside the port's; and our scorer run on the authors' trained weights, which separates a scoring
difference from a training difference.

## Compute

CoreHPC, one `cpu` job to write the h5 files and one GPU training. No timing is known for the original code.
Their trainer logs to tensorboardX; the curves are copied to wandb afterwards. A crashed run is rerun in full.
