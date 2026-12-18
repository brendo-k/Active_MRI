# Proposal: why are zeroed (pre_network) sensitivity maps still worse under the region loss? (2026-12-18)

Requested by the user on 2026-12-18 ("run some mechanistic reasons of why the zeroed maps are worse? Check how the maps
differ, how it effects the output"). Evaluation only: no training. Written before any of the readouts below were run;
the kept-region numbers of the merged report (`reports/sense_mask__loss_region_r8/report.md`) were already known.

## Question

Under the metric-region L1 (`loss.loss_region=metric`), joint LOUPE + VarNet with `pre_network` maps (zeroed outside
the support: RSS of the IFFT of the 10 x 10 k-space centre > 0.1 x its max) still trails `null` maps (over the whole
FOV): brain -0.30 dB, knee PD -1.26 dB, knee PDFS -1.32 dB (trainer-region PSNR, mean of seeds 42-44). The learned
masks of the two arms agree at the seed level (smooth-band correlation 0.997-0.998), so the gap is in the maps and the
network. Where does it come from, and through which mechanism?

## Inputs

The six region-loss runs of the merged experiment, `null_region_s42/43/44` and `pre_region_s42/43/44`
(`/export/scratch/bkadota/sense_mask__loss_region_r8/runs`), all local v1 val volumes (1,938 slices: brain FLAIR
605, knee PD and PDFS the rest), each run's own deterministic evaluation mask. Whole-loss runs only as a reference.

## Readouts (in order of cost)

1. **Where (no GPU):** split each slice's pre - null trainer-region PSNR exactly into a kept-region part (inside the
   support) and a cut-region part (tissue outside the support), averaging the two substitution orders (Shapley). Per
   protocol, seed and brain scanner. Cut floor: pre's cut-region error over the target energy there (1 = zero output).
2. **Maps, phase-invariant, no decoding:** per kept pixel, overlap of each arm's maps with the ideal maps for an RSS
   target, S_ideal = c / RSS(c) from the fully sampled coil images c; pre-vs-null map overlap |S_pre^H S_null|; the
   seed-to-seed overlap of null maps as the floor. Map ceiling per arm: x = S^H c through that arm's maps, output through
   the trainer's coil-RSS and acquired-extent path, scored like the trainer.
3. **Output:** pre - null error maps; error against distance from the support edge inside the kept region; error spectrum
   in radial k bins, sampled vs unsampled and inside vs outside the acquired extent; per-slice gain and offset
   (output = a target + b) in the kept region.
4. **Probes (out of distribution, labelled so):** pre_region decoded (a) without the final extent truncation,
   (b) with the null run's maps (rotated to pre's per-pixel common phase, then zeroed by the support), (c) with a looser
   support (threshold 0.05 and 0.02 instead of 0.1); null_region decoded with its own maps zeroed by the support.

## Predictions (before running)

- Cut tissue is most of the knee gap (>= 70% of the -1.26 / -1.32 dB) and about half of the brain gap.
- Pre and null maps overlap > 0.99 in the kept interior and both sit close to S_ideal; both map ceilings are > 10 dB
  above the achieved PSNR, so map quality is not the limit.
- The kept-region gap concentrates within ~5 px of the support edge (hard-edge ringing through the extent truncation),
  so (4a) recovers part of brain's kept gap and none of knee's (knee extent = full grid).
- A looser support (4c) recovers most of the knee cut part without costing the kept region.

## What would change the plan

- Maps differ in the interior (overlap < 0.98 with the seed floor > 0.99): the sensitivity network trains differently
  when zeroed; next = train pre with a frozen null-trained sensitivity network.
- Kept gap spread through the interior, not at the edge: the network, not ringing; next = the CG-DC branch (support in
  the Gram matrix).
- Cut part dominates everywhere: the support rule is the cost; next = a looser or dilated support in training.
