@RTK.md
# SeqMRI

## Goal

Acquire **patient-specific MRI sequences**: learn undersampling patterns (k-space masks) that are tailored to the
individual scan — anatomy, coil count, field strength, and what the ACS / calibration lines reveal — instead of one
fixed mask for everyone. Reconstruction quality (PSNR/NMSE/SSIM vs. the fully sampled reference) is the yardstick, and
every adaptive mask is compared against a non-adaptive twin.

Roadmap (user's order, 2026-10-19):
1. Anatomy / header routing (brain vs knee, coil count) — in progress.
2. ACS-based budget adaptation (choose acceleration R per volume).
3. Multi-step sequential sampling — order-free go/no-go done 2026-11-19 (`reports/multistep_adaptivity/`): no adaptive
   gain over a data-blind twin at R=8. A SPACE claim still waits on modelling echo-train evolution.

## Instructions
- Please ask clarifying questions if the experiment is not well defined.

Main operating point is R=8, E2E VarNet reconstructor (6 cascades x 18 channels; default since 2026-11-18, was 12), fastMRI brain + knee. See `docs/idea.md`,
`docs/ADAPTIVE_MASK_EXPERIMENT_PLAN.md`, `docs/ISMRM_2027_ABSTRACT.md` for current thinking.

SeqMRI-line baseline (since 2026-12-21): 4-step `seqmri_2d` at sampler lr 1e-5 and its LOUPE control, both with
blue-noise draws (`sampler.selection=blue_noise`). Build arms with `selection_arm_args {F,L}_blue_s<seed>` in
`scripts/launch/hpc/multistep_adaptivity__spaced_deterministic_draw/common.sh`. The config default stays `bernoulli`,
because blue noise works only with straight-through `loupe_2d` and `seqmri_2d`.

One-shot LOUPE baseline (since 2026-12-28): `loupe_2d` whose masks are drawn one sample at a time, each sample pushing later
ones away by a plain Gaussian of sigma 0.87 px (`sampler.selection=kernel_halftone`), in training and at inference: averaged over
brain and knee, finished blue-noise networks gained nothing from the draw alone (`reports/loupe_training__spacing_width_r8/`). Build arms with
`arm_args greedy_sharp_s<seed>` in `scripts/launch/local/sense_mask__sharp_greedy_draw_r8/common.sh`. Its kernel file lists only
the local v1 slices and a run stops at any other slice; make one for other data with
`scripts/data/build_blue_noise_kernel.py --sigma 0.87`. This does not touch the SeqMRI-line baseline or its LOUPE control:
`seqmri_2d` cannot use this draw yet.

## Layout

- `train.py` — single entry point: `python train.py --model {loupe,conv,reinforce,ppo,dqn,sequential} --recon {varnet,unet} --dataset ... --acceleration 8`. Trailing `key=value` are Hydra overrides; `--print-config` shows the resolved config.
- `activemri/` — `samplers/` (LOUPE, conv, REINFORCE, routers), `reconstructors/`, `models/`, `datasets/`, `envs/`, `training/` (builders + trainer), `utils/` (metrics, evaluate, BART ecalib, mask binarization).
- `configs/` — Hydra configs (`config.yaml`, `datasets/`, `recon/`).
- `scripts/` — `launch/`, `eval/`, `plots/`, `diagnostics/`, `oracle/`, `archive/`; each uses `scripts/_path.py` to find `activemri`.
- `reports/<name>/` — one folder per experiment write-up (use the `experiment-report` skill).
- `docs/` — design notes.

## Tools

- **Volume viewer** (`/home/bkadota/code/loupe/viewer/`, see its `README.md`): browser tool to scroll and compare volumes (mag/phase/real/imag/log k-space, per coil; scanner parameters from the ISMRMRD header) with synced zoom, windowing, and diff panels vs a reference (NRMSE/PSNR per slice). Run on Yippee with `/export/scratch/bkadota/envs/dl/bin/python /home/bkadota/code/loupe/viewer/serve.py` (defaults: FLAIR raw + ESPIRiT v1/v2), then on the laptop `ssh -N -L 8765:localhost:8765 yippee.radiology.ucsf.edu` → http://localhost:8765. Already running in tmux session `viewer` on Yippee. Add methods from the page (**+ source**: pick a folder, searched recursively, saved across restarts) or with `--source NAME[:flipv|fliph|rot90|rot180|rot270]=DIR`; files are matched by stem, saved as `<stem>.npy` of shape `(slices, H, W)` (complex or real, images not k-space). Use `--glob '*'` for non-FLAIR. For VarNet outputs set readout=decimate and use `RSS image` from raw as ground truth; ESPIRiT caches are a centered vertical flip of raw recon (`:flipv` is on by default).

## Conventions

- Python env: uv (`pyproject.toml`, Python 3.13); activate the env before running anything.
- Log experiments to **wandb**, not tensorboard.
- Prefer self-documenting code over comments.
- Search with `rg`, find files with `fd`.

## Experiment loop

Follow `.claude/skills/experiment-loop/SKILL.md`: clean, synced `main` -> proposal (control, experiment, expected outcomes,
success criteria) -> branch `exp/<topic>` in a git worktree -> run -> report -> wait for the human verdict. The branch holds the
frozen proposal, then one commit per run state (the code a set of runs launched from), then the results. Success squash-merges
the branch into one summarized commit on `main` and keeps the branch for its run commits; failure commits everything on the branch,
removes the worktree, and leaves the report on `main` with the branch commit hash. Either way `main` gains exactly one commit per
experiment and stays linear.

## Gotchas

- **Metrics:** trainer scores inside an apodized per-anatomy metric mask (changed 2026-10-20; `SSIM_Masked` fixed 2026-10-23). Don't compare numbers across those dates, and don't use eval scripts that score full images. Healthy SSIM ≈ 0.88–0.93; **< 0.80 means a bug** — debug before reporting.
- **Sampler input:** conj bug fixed 2026-10-27; older conv/adaptive checkpoints see a different input.
- **Brain flip:** fixed 2026-11-09. Brain k-space DC had been on row 159, not 160. Brain checkpoints trained before the fix see shifted inputs on the new loader (about −1 dB brain). Score them with their training code, and retrain both arms of any new comparison. The BART sense cache and the ESPIRiT complex cache moved to version 2, so v1 caches raise.
- **Effect sizes are tiny** (0.05–0.2 dB). Joint LOUPE+VarNet seed spread at R=8 (6 cascades, 3 seeds) is about 0.05 dB at full data and at 20% (`reports/loupe_training__seed_spread_r8/`), but a same-seed CAIPI repeat scored 0.26 dB higher — use seed-swap controls and multiple seeds. The main goal is to expand this separation.
- **Sense maps:** BART ecalib maps are gold standard, but for dl we use SensetivityModel_mc.py
- **PromptMR backbone:** diverges at lr 1e-3, use 2e-4. REINFORCE policy lr ≈ 0.01–0.05.
- **Brain val outlier:** AXT2_201_2010571 (~25 dB); pick figure slices by PSNR rank.
- **Checkpoints:** optimizer state stripped (no resume); they live in `~/data/seqmri_checkpoints`.
- **Data:** new fastMRI data goes to `/export/scratch/bkadota/fastmri_raw` via the manifest loader (default since 10-27). `~/data` is an NFS symlink, not `/home` (which is nearly full).
- **Compute:** no compute on the HPC login node (rsync/ls only); Yippee server has 4 a6000 and 1TB of vram; resume crashed runs.
