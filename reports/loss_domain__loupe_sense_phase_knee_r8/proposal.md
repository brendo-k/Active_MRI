# Proposal: loss_domain__loupe_sense_phase_knee_r8 (frozen 2026-12-04)

Branch `exp/loss_domain__loupe_sense_phase_knee_r8`, report folder `reports/loss_domain__loupe_sense_phase_knee_r8/`.
Approved by the owner on 2026-12-04 ("approved, go ahead and launch it. We can do it locally here"), then moved from
CoreHPC tier L to local tier S at the owner's choice, because tier L knee and T2 are not on the lab server (343 GB,
203 GB free).

## Question

When the sensitivity maps stop making the image real, does LOUPE stop learning partial Fourier on data whose k-space
energy is balanced?

Every learned multicoil mask so far is one-sided along phase-encode. On FLAIR that is partly earned: the k-space energy
itself is 57/43 left/right of DC, and plain CG-SENSE prefers the learned one-sided masks by 1.7-2.0 dB
(loss_domain__sense_phase_reference_r8, 12-03 checks). Knee energy is balanced (right share 0.497 over 1,333 val
slices), yet knee masks are one-sided too. Two candidate causes remain on knee: the maps (coil image / RSS) make the
image ~99% real, so its k-space mirrors itself and one half is redundant; or sampler and VarNet lock each other in.
LOUPE has a free logit per pixel and no sampler network. The result decides whether a phase convention or a mask
constraint belongs in future learned-mask runs (roadmap steps 1 and 3).

## Arms

LOUPE + E2E VarNet, the multistep_adaptivity fscr1 `L` recipe (as proposal B): one step, 6 cascades x 18 channels with
checkpointed cascades, 10 x 10 pre-selected centre, R = 8 over acquired k-space (`sampler.budget_over=acquired`),
100 epochs, lr 1e-3 with x0.1 at epoch 90, batch 16, Muon + LayerNorm (main's default), no anatomy conditioning, no
flat-mask batches. Loss: L1 on each uncombined coil image, S_c x against y_c (`loss.loss_type=coil_l1`), in every arm.

Primary, knee PD + PDFS (`fastmri_local_v1_knee`, tier S: 80 volumes, 1,447 slices), seeds 42 and 43 (8 runs):

| | old maps (`sens_phase_reference=none`) | virtual-coil maps (`virtual_coil`) |
|---|---|---|
| free LOUPE map | `Kc_free_s<s>` | `Kcvc_free_s<s>` |
| point-symmetric map (`loupe_point_symmetric=true`) | `Kc_sym_s<s>` | `Kcvc_sym_s<s>` |

Secondary, descriptive only: the same 2 x 2 on T2 (`fastmri_local_v1_t2`, tier S: 80 volumes, 1,266 slices), seed 42
(4 runs: `Tc_free_s42`, `Tcvc_free_s42`, `Tc_sym_s42`, `Tcvc_sym_s42`).

Each cell differs from its row and column neighbours in exactly one option; a launcher test checks this.

Virtual-coil maps: every map rotated by exp(-i psi), psi = angle(sum_c conj(w_c) S_c), w the top eigenvector of the coil
covariance (loss_domain__sense_phase_reference_r8). Point-symmetric map: logit(k) = (w(k) + w(-k)) / 2, partner index
(N - i) % N (proposal B).

## Scoring and readouts

Scorer `scripts/eval/eval_multistep_adaptivity.py score`, draw seeds 1234 and 4321, apodized metric mask, on the dev half
of each contrast's val volumes (`datasets.val_half=dev`; knee 20 volumes, T2 20 volumes), the same set the trainer
validates on.

- Layout (primary): right-of-DC share of each free arm's learned probability map, excluding the 10 x 10 centre
  (0.5 = symmetric).
- Value of the far half: free - sym PSNR within each map condition, paired over slices, 95% CI from resampling volumes
  (10k draws).
- Interaction: (free - sym | old maps) - (free - sym | virtual-coil maps), paired the same way.

## Validity (checked before anything else)

- Image realness: median imaginary share of sum_c conj(S_c) y_c with the run's own maps >= 10% in the virtual-coil arms
  and <= 5% in the old-map arms (32 val slices).
- SSIM >= 0.80 in every arm; realised sampling fraction 0.125 +- 0.002.
- An arm more than 1 dB below a neighbour is debugged before its layout is read.

## Success criteria (knee; both seeds must give the same verdict)

| Verdict | Condition |
|---|---|
| The maps cause partial Fourier on knee | `Kc_free` right share <= 0.20 and `Kcvc_free` >= 0.40, and interaction >= +0.10 dB with CI above 0 |
| Not the maps | `Kcvc_free` right share within 0.08 of `Kc_free`, and the interaction CI includes 0 |
| Partly | anything else |
| Inconclusive | validity fails, or the seeds disagree |

Noise floor: proposal B's seed 42 vs 43 moved the right share by 0.005-0.03 and paired PSNR by 0.02-0.07 dB.

## Expected outcomes

Most likely "maps cause it" or "partly": knee energy is balanced, so once the image keeps its phase the far half stops
being redundant and the free map should spread toward 0.5. If "not the maps", the knee partial Fourier comes from
training dynamics (sampler/VarNet lock-in) or from the VarNet, and the next step is a training experiment, not a phase
convention. T2 (energy share 0.48) should fall between FLAIR and knee. PSNR against the RSS target is compared only
within the coil loss; the RSS noise floor biases every arm about equally.

Tier S is 4x less data than proposal B's tier F; masks may be less settled. That is a caveat, not a criterion change.

## Compute

Lab server, GPUs 0-1 only, two runs per GPU when memory allows. 12 runs; tier S epochs are about a quarter of tier F,
so roughly 1.5-3 h per run on an A6000; about one day in total. Crashed runs are rerun in full. Each run is scored by
the same queue right after it trains.
