"""Selects and runs one of the sampling families.

`Sampler` owns the choice of family and the shared post-processing that turns a
raw score map into a binary acquisition mask.
"""
from functools import partial

import torch
from torch import nn

from activemri.samplers.autosamp import AutoSampCoordinates
from activemri.samplers.caipi import caipi_mask
from activemri.samplers.conv import KspaceLineConstrainedSampler, SampProb2D
from activemri.samplers.loupe import LineConstrainedProbMask, ProbMask
from activemri.samplers.oracle import plackett_luce_sample_and_logprob
from activemri.samplers.mask_bank import MaskBank
from activemri.samplers.seq_adapt import DATA_CHANNEL_NAMES, SequentialAdaptiveMask
from activemri.samplers.seqmri import SeqMRISampler2D
from activemri.samplers.cnn_router import CNNRoutedMaskBank
from activemri.samplers.smooth_adapt import SmoothAdaptiveMask
from activemri.utils.blue_noise import blue_noise_thresholds, shifted
from activemri.utils.image_processing import ifft_2d_img
from activemri.utils.mask_binarization import (
    RescaleProbMap, capped_probabilities, count_matching_scale, logit_scores, stratified_thresholds, threshold_random_mask, topk_per_slice,
    topk_straight_through)


SAMPLER_TYPES = ("conv_2d", "conv_1d", "loupe_2d", "loupe_1d", "caipi_2d", "poisson_2d", "autosamp_2d", "mnet_2d", "smooth_adapt_2d", "bank_adapt_2d", "cnn_router_2d", "seq_adapt_2d", "seqmri_2d")
CONTEXT_SAMPLERS = ("seq_adapt_2d", "seqmri_2d")  # samplers that read a StepContext
MASK_TRAIN_MODES = ("straight_through", "reinforce", "random")
FLAT_PROBABILITY = 0.5  # any constant below 1 rescales to the same uniform map; 1 makes RescaleProbMap divide by zero
SELECTIONS = ("bernoulli", "dcm", "blue_noise", "capped", "capped_pair", "kernel_halftone")
CAPPED_SELECTIONS = ("capped", "capped_pair")
SPACED_SELECTION_SAMPLERS = ("loupe_2d", "seqmri_2d")


def variable_density_prior(shape, power):
    """((D - r) / D)^power on the centred k-space grid, D the largest distance from the centre (Sun et al. eq. 13)."""
    ky = torch.arange(shape[0]) - shape[0] // 2
    kx = torch.arange(shape[1]) - shape[1] // 2
    radius = torch.hypot(ky[:, None].float(), kx[None, :].float())
    return ((radius.max() - radius) / radius.max()).pow(power).view(1, 1, *shape)
REINFORCE_EVAL_MODES = ("sample", "topk")


CONV_2D_TYPES = ("conv_2d", "mnet_2d")


def is_line_constrained(sampler_type):
    """Whether a sampler selects whole k-space columns rather than single locations."""
    return sampler_type.endswith("_1d")


def single_budget(budget, selection):
    """`budget` as one number, for a `selection` that draws the same count for every slice of a batch.

    A per-slice budget (a [B] tensor, from `SequentialSampling.mask_budget` with budget_over='acquired') must then
    be equal across the batch, which fails when slices acquire different amounts of k-space (e.g. FLAIR next to knee).
    """
    if not torch.is_tensor(budget):
        return budget
    if not torch.all(budget == budget.flatten()[0]):
        raise ValueError(f"{selection} takes one budget per batch, but these slices' acquired k-space differs "
                         "(budgets {}); use sampler.budget_over=grid".format(budget.tolist()))
    return float(budget.flatten()[0])


class Sampler(nn.Module):
    """Generates sampling masks for sequential k-space acquisition.

    Seven sampler families are available, selected by `sampler_type`:

        conv_2d      U-Net over k-space, one score per location   (input-adaptive)
        conv_1d      MLP over k-space, one score per column       (input-adaptive)
        loupe_2d     learned mask, one weight per location        (input-independent)
        loupe_1d     learned mask, one weight per column          (input-independent)
        caipi_2d     fixed 2x2 CAIPI lattice, no parameters       (input-independent)
        poisson_2d   fixed variable-density Poisson-disc mask, no parameters (input-independent)
        autosamp_2d  learned coordinates snapped to the grid      (input-independent)
        mnet_2d      the conv_2d U-Net with exact-budget top-k    (input-adaptive)
        smooth_adapt_2d  LOUPE mask + smooth offset from the calibration  (input-adaptive, smooth)
        bank_adapt_2d    bank of LOUPE masks blended by a gate on the calibration (input-adaptive)
        cnn_router_2d   ACS CNN selects one LOUPE mask by index (input-adaptive)
        seq_adapt_2d    LOUPE mask per condition + a residual on the k-space measured so far (input-adaptive per step;
                        `data_blind` is its twin, which sees the mask and header but no data)

    `mnet_2d` is the sampler network of Huang & Ravishankar (TCI 2022), trained by the
    alternating scheme in :mod:`activemri.training.mnet_trainer`. It is `conv_2d`
    in every respect but the binarization: the highest-scoring locations are taken
    exactly (deterministic, straight-through backward) instead of a Bernoulli draw.

    `autosamp_2d` (see :mod:`activemri.samplers.autosamp`) learns a fixed number of
    continuous k-space positions and snaps each to its nearest free grid cell. The
    count is fixed at construction (`autosamp_num_points`), so it is a single-step
    sampler and ignores the per-call `budget`.

    The LOUPE families ignore the observed k-space; their mask is a free
    parameter shared across the dataset. By default all four are put through
    the same rescale-to-sparsity and straight-through binarization steps
    (`mask_train_mode='straight_through'`); LOUPE families can instead be
    trained with `mask_train_mode='reinforce'`, which samples an exact-budget
    binary mask via Gumbel-top-k (Plackett-Luce) from the mask's raw logits
    and hands back its log-probability instead of a biased gradient estimator
    -- see :func:`activemri.samplers.oracle.plackett_luce_sample_and_logprob`
    and the oracle-only experiments this was validated against
    (`scripts/loupe_vs_greedy_oracle.py`, `scripts/reinforce2d_vs_greedy_loupe.py`).
    The conv families are input-adaptive and don't fit this framing (their
    score depends on a partial reconstruction that would itself need to be
    resampled per Monte-Carlo draw), so `reinforce` is LOUPE-only for now.

    With `num_conditioning_classes > 0` every family is additionally given the
    anatomy of each sample: the conv families take a learned embedding as extra
    network input, and the LOUPE families keep one free mask per anatomy. Without
    it a mixed-anatomy run collapses to a single dataset-average pattern.
    """

    def __init__(
        self,
        sampler_type="conv_2d",
        shape=(320, 320),
        slope=10,
        with_uncertainty=False,
        detach_kspace=False,
        fixed_input=False,
        with_recon=False,
        with_gfactor=False,
        uncertainty_mode='none',
        num_anatomy_classes=0,
        num_conditioning_classes=0,
        mask_train_mode='straight_through',
        sampler_chans=64,
        sampler_depth=4,
        sampler_head="none",
        image_domain_input=False,
        reinforce_vd_power=0.0,
        reinforce_eval='sample',
        caipi_keep_fraction=1.0,
        caipi_accel_y=2,
        caipi_accel_z=2,
        autosamp_num_points=0,
        poisson_acceleration=8.0,
        autosamp_init='uniform',
        mask_grad_floor=0.0,
        ste_grad_floor=0.0,
        mask_draws=1,
        logit_limit=6.0,
        logit_leak=0.01,
        adapt_grid=16,
        adapt_hidden=64,
        bank_size=8,
        gate_temperature=1.0,
        gate_logit_limit=0.0,
        calibration_size=10,
        selection="bernoulli",
        dcm_vd_power=4.0,
        dcm_tau=5.0,
        capped_tau=1.0,
        pair_kernel_size=9,
        pair_rounds=4,
        residual_chans=16,
        residual_depth=4,
        residual_limit=6.0,
        data_blind=False,
        residual_checkpoint=True,
        data_channels=None,
        reads_reconstruction=False,
        complex_coils=0,
        seqmri_input_scale='raw',
        seqmri_step_bias_steps=0,
        ):
        super().__init__()

        if sampler_type not in SAMPLER_TYPES:
            raise ValueError(f"Unknown sampler_type {sampler_type!r}; expected one of {SAMPLER_TYPES}")
        if mask_train_mode not in MASK_TRAIN_MODES:
            raise ValueError(f"Unknown mask_train_mode {mask_train_mode!r}; expected one of {MASK_TRAIN_MODES}")
        if selection not in SELECTIONS:
            raise ValueError(f"Unknown selection {selection!r}; expected one of {SELECTIONS}")
        if selection == "dcm" and (sampler_type != "loupe_2d" or mask_train_mode != "straight_through" or mask_draws > 1):
            raise ValueError("selection='dcm' replaces the Bernoulli draw of a straight-through loupe_2d mask, "
                             f"got {sampler_type!r}, {mask_train_mode!r}, mask_draws={mask_draws}")
        if selection in ("blue_noise",) + CAPPED_SELECTIONS and (
                sampler_type not in SPACED_SELECTION_SAMPLERS or mask_train_mode != "straight_through" or mask_draws > 1):
            raise ValueError(f"selection={selection!r} replaces the straight-through draw of {SPACED_SELECTION_SAMPLERS}, "
                             f"got {sampler_type!r}, {mask_train_mode!r}, mask_draws={mask_draws}")
        if selection == "kernel_halftone" and (
                sampler_type != "loupe_2d" or mask_train_mode != "straight_through" or mask_draws > 1):
            raise ValueError("selection='kernel_halftone' replaces the draw of a straight-through loupe_2d mask, "
                             f"got {sampler_type!r}, {mask_train_mode!r}, mask_draws={mask_draws}")
        if selection == "capped_pair" and (pair_kernel_size % 2 == 0 or pair_rounds < 1):
            raise ValueError(f"capped_pair needs an odd kernel and >= 1 round, got {pair_kernel_size}, {pair_rounds}")
        if reinforce_eval not in REINFORCE_EVAL_MODES:
            raise ValueError(f"Unknown reinforce_eval {reinforce_eval!r}; expected one of {REINFORCE_EVAL_MODES}")
        if data_blind and sampler_type not in CONTEXT_SAMPLERS:
            raise ValueError(f"data_blind is the twin of {CONTEXT_SAMPLERS}, got sampler_type={sampler_type!r}")
        if seqmri_input_scale != 'raw' and sampler_type != "seqmri_2d":
            raise ValueError(f"seqmri_input_scale scales seqmri_2d's input, got sampler_type={sampler_type!r}")
        if seqmri_step_bias_steps and sampler_type != "seqmri_2d":
            raise ValueError(f"seqmri_step_bias adds per-step maps to seqmri_2d, got sampler_type={sampler_type!r}")
        if data_channels is not None and set(data_channels) != set(DATA_CHANNEL_NAMES) and sampler_type != "seq_adapt_2d":
            raise ValueError(f"data_channels selects seq_adapt_2d's data inputs, got sampler_type={sampler_type!r}")
        if (reads_reconstruction or complex_coils) and sampler_type != "seq_adapt_2d":
            raise ValueError(f"a reconstruction input is seq_adapt_2d's, got sampler_type={sampler_type!r}")

        self.sampler_type = sampler_type
        self.line_constrained = is_line_constrained(sampler_type)
        self.is_loupe = sampler_type.startswith("loupe")
        if image_domain_input and sampler_type not in CONV_2D_TYPES:
            raise ValueError("image_domain_input is only implemented for conv_2d and mnet_2d")
        self.image_domain_input = image_domain_input
        if sampler_head != "none" and sampler_type not in CONV_2D_TYPES:
            raise ValueError("sampler_head is only implemented for conv_2d and mnet_2d")
        self.mask_train_mode = mask_train_mode
        if mask_train_mode in ('reinforce', 'random') and not self.is_loupe:
            raise ValueError(f"mask_train_mode={mask_train_mode!r} is only implemented for loupe_2d/loupe_1d")
        self.shape = shape
        self.detach_kspace = detach_kspace
        self.with_uncertainty = with_uncertainty
        self.with_recon = with_recon
        self.uncertainty_mode = uncertainty_mode
        self.with_gfactor = with_gfactor
        self.num_anatomy_classes = num_anatomy_classes
        self.num_conditioning_classes = num_conditioning_classes
        # How `reinforce` deploys the policy in eval: 'sample' draws a mask from it, as in
        # training; 'topk' takes the highest logits, which for a smooth policy is a
        # coherent low-pass disc the reconstructor never trained on.
        self.reinforce_eval = reinforce_eval
        # Set by the trainer and reseeded every val epoch, so eval draws repeat exactly.
        self.eval_generator: torch.Generator | None = None
        # Set by the trainer per training batch (flat_mask_fraction): draw from a flat probability map at the same
        # budget instead of the learned one, so the mask parameters stay out of the graph.
        self.flat_draw = False

        if sampler_type == "caipi_2d":
            self.register_buffer("caipi_pattern", caipi_mask(shape, accel_y=caipi_accel_y, accel_z=caipi_accel_z, keep_fraction=caipi_keep_fraction)[None, None])
        elif sampler_type == "poisson_2d":
            from activemri.samplers.poisson import poisson_mask

            self.register_buffer("poisson_pattern", poisson_mask(shape, poisson_acceleration, calibration_size)[None, None])
            self.poisson_acceleration = poisson_acceleration
            self.calibration_size = calibration_size
            self._poisson_by_extent = {}
        elif sampler_type == "autosamp_2d":
            self.mask_net = AutoSampCoordinates(shape, autosamp_num_points, init=autosamp_init)
        elif sampler_type in CONV_2D_TYPES:
            self.mask_net = SampProb2D(
                fixed_input=fixed_input,
                with_recon=with_recon,
                with_gfactor=with_gfactor,
                uncertainty_mode=uncertainty_mode,
                num_anatomy_classes=num_anatomy_classes,
                shape=shape,
                num_conditioning_classes=num_conditioning_classes,
                chans=sampler_chans,
                depth=sampler_depth,
                head=sampler_head,
                grad_floor=mask_grad_floor,
                logit_limit=logit_limit,
                logit_leak=logit_leak,
            )
        elif sampler_type == "conv_1d":
            if with_uncertainty:
                raise NotImplementedError("conv_1d does not support with_uncertainty")
            self.mask_net = KspaceLineConstrainedSampler(
                shape[0], fixed_input=fixed_input,
                num_anatomy_classes=num_anatomy_classes,
                num_conditioning_classes=num_conditioning_classes,
                grad_floor=mask_grad_floor,
            )
        elif sampler_type == "smooth_adapt_2d":
            self.mask_net = SmoothAdaptiveMask(shape, slope, calibration_size, grid=adapt_grid, hidden=adapt_hidden,
                                               num_conditioning_classes=num_conditioning_classes,
                                               grad_floor=mask_grad_floor, logit_limit=logit_limit)
        elif sampler_type == "bank_adapt_2d":
            self.mask_net = MaskBank(shape, slope, calibration_size, bank_size=bank_size, hidden=adapt_hidden,
                                     grad_floor=mask_grad_floor, gate_temperature=gate_temperature,
                                     gate_logit_limit=gate_logit_limit)
        elif sampler_type == "cnn_router_2d":
            self.mask_net = CNNRoutedMaskBank(shape, slope, calibration_size, bank_size=bank_size,
                                              hidden=adapt_hidden, grad_floor=mask_grad_floor)
        elif sampler_type == "seq_adapt_2d":
            self.mask_net = SequentialAdaptiveMask(shape, slope, num_conditioning_classes, chans=residual_chans,
                                                   depth=residual_depth, limit=residual_limit, data_blind=data_blind,
                                                   grad_floor=mask_grad_floor, checkpoint_residual=residual_checkpoint,
                                                   data_channels=data_channels, reads_reconstruction=reads_reconstruction,
                                                   complex_coils=complex_coils)
        elif sampler_type == "seqmri_2d":
            self.mask_net = SeqMRISampler2D(shape, chans=sampler_chans, num_pool_layers=sampler_depth,
                                            input_scale=seqmri_input_scale, data_blind=data_blind,
                                            step_bias_steps=seqmri_step_bias_steps)
        elif sampler_type == "loupe_2d":
            self.mask_net = ProbMask(shape, slope, num_conditioning_classes=num_conditioning_classes,
                                     grad_floor=mask_grad_floor)
        else:
            self.mask_net = LineConstrainedProbMask(shape, slope, num_conditioning_classes=num_conditioning_classes,
                                                    grad_floor=mask_grad_floor)

        if mask_train_mode == 'reinforce' and reinforce_vd_power > 0:
            self.mask_net.init_variable_density(reinforce_vd_power)

        self.rescale = RescaleProbMap
        self.binarize = partial(threshold_random_mask, grad_floor=ste_grad_floor)
        self.exact_budget = sampler_type == "mnet_2d"
        if mask_draws > 1 and (mask_train_mode != "straight_through" or self.exact_budget or sampler_type in ("caipi_2d", "poisson_2d")):
            raise ValueError("mask_draws > 1 averages straight-through Bernoulli draws, so it needs "
                             f"mask_train_mode='straight_through' and a thresholding sampler, got {sampler_type!r}, {mask_train_mode!r}")
        self.mask_draws = mask_draws
        self.selection = selection
        self.dcm_tau = dcm_tau
        if selection == "dcm":
            self.register_buffer("dcm_acceptance", variable_density_prior(shape, dcm_vd_power), persistent=False)
        if selection == "blue_noise":
            self.register_buffer("blue_noise", blue_noise_thresholds(shape), persistent=False)
        # kernel_halftone: the next draw's spacing kernels [B, side, side], set by the model's forward and used up by the
        # draw, so no batch can be drawn with another batch's kernels.
        self.next_spacing_kernels: torch.Tensor | None = None
        if selection == "kernel_halftone":
            from activemri.utils.kernel_halftone import evaluation_jitter  # needs numba, which other runs do not

            self.register_buffer("evaluation_jitter", evaluation_jitter(shape), persistent=False)
        # capped / capped_pair: the trainer anneals the temperature per epoch; a checkpoint keeps its last value. In
        # evaluation they take the top-k (the temperature -> 0 limit) unless `draw_at_eval` asks for coin flips from p.
        self.draw_at_eval = False
        if selection in CAPPED_SELECTIONS:
            self.register_buffer("selection_temperature", torch.tensor(float(capped_tau)))
        self.pair_rounds = pair_rounds if selection == "capped_pair" else 1
        if selection == "capped_pair":
            self.pair_kernel = nn.Parameter(torch.zeros(1, 1, pair_kernel_size, pair_kernel_size))
            support = torch.ones(1, 1, pair_kernel_size, pair_kernel_size)
            support[..., pair_kernel_size // 2, pair_kernel_size // 2] = 0
            self.register_buffer("pair_kernel_support", support, persistent=False)

    def blue_noise_maps(self, batch, device, generator=None):
        """[batch, 1, H, W] blue-noise thresholds: each slice's map at a random wrapped shift in training (from
        `generator` if given), every slice at zero shift in evaluation, so the evaluation mask is a fixed function of p."""
        if self.training or generator is not None:
            shifts = torch.stack([torch.randint(size, (batch,), generator=generator) for size in self.blue_noise.shape], 1)
        else:
            shifts = torch.zeros(batch, 2, dtype=torch.long)
        return shifted(self.blue_noise, shifts).to(device)

    def _kernel_halftone_thresholds(self, probabilities, budget, available):
        """[B, 1, H, W] thresholds whose comparison with `probabilities` gives the greedy halftone of round(budget) new
        locations, spaced by each slice's own kernel (activemri.utils.kernel_halftone)."""
        from activemri.utils.kernel_halftone import FIELD_JITTER, greedy_halftone, thresholds_given_draw

        kernels, self.next_spacing_kernels = self.next_spacing_kernels, None
        if kernels is None or len(kernels) != len(probabilities):
            raise ValueError(f"kernel_halftone needs one spacing kernel per slice for every draw: {len(probabilities)} slices, "
                             f"{0 if kernels is None else len(kernels)} kernels (pass spacing_kernels to the forward)")
        p = probabilities.detach()[:, 0]
        if self.training:
            jitter = FIELD_JITTER * torch.rand(p.shape)
            uniform = torch.rand_like(probabilities)
        else:
            jitter, uniform = self.evaluation_jitter, torch.full_like(probabilities, 0.5)
        counts = torch.as_tensor(budget, dtype=torch.float64).round().expand(len(p))
        taken = greedy_halftone(kernels, p, available.expand_as(probabilities)[:, 0], counts, jitter)
        threshold = thresholds_given_draw(probabilities, taken[:, None], uniform)
        if not torch.equal(probabilities.detach() > threshold, taken[:, None]):
            raise RuntimeError("kernel_halftone: the thresholds do not reproduce the drawn mask")
        return threshold

    def interaction(self, taken):
        """capped_pair: the learned kernel applied to the locations taken so far, subtracted from the scores (positive
        entries push samples apart, negative ones pull them together)."""
        kernel = self.pair_kernel * self.pair_kernel_support
        return nn.functional.conv2d(taken, kernel.to(taken.dtype), padding=kernel.shape[-1] // 2)

    def fixed_pattern(self, valid_mask=None):
        """The caipi_2d / poisson_2d pattern [B or 1, 1, H, W] confined to each slice's acquired k-space (`valid_mask`).

        The CAIPI lattice is uniform, so cutting it to the acquired region keeps its acceleration there. The Poisson-disc
        mask is variable-density, so it is drawn again over each acquired rectangle at the same acceleration, with its
        calibration block at the rectangle's centre; the draw is cached per rectangle.
        """
        if valid_mask is None:
            return self.caipi_pattern if self.sampler_type == "caipi_2d" else self.poisson_pattern
        if self.sampler_type == "caipi_2d":
            return self.caipi_pattern * valid_mask
        return torch.stack([self._poisson_over(valid[0]) for valid in valid_mask]) * valid_mask

    def _poisson_over(self, valid):
        from activemri.samplers.poisson import poisson_mask

        rows, cols = valid.any(dim=1).nonzero().flatten(), valid.any(dim=0).nonzero().flatten()
        box = (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1)
        if box not in self._poisson_by_extent:
            if box == (0, self.shape[0], 0, self.shape[1]):
                pattern = self.poisson_pattern[0, 0]
            else:
                pattern = torch.zeros(self.shape, device=valid.device)
                pattern[box[0]:box[1], box[2]:box[3]] = poisson_mask(
                    (box[1] - box[0], box[3] - box[2]), self.poisson_acceleration, self.calibration_size)
            self._poisson_by_extent[box] = pattern.to(valid.device)
        return self._poisson_by_extent[box].unsqueeze(0)

    def start_masks_from_first(self):
        """Start every anatomy's LOUPE mask from the first one's random draw: the shared mask's draw at the same seed."""
        if not self.is_loupe or self.mask_net.mask.shape[0] < 2:
            raise ValueError("a common start needs a LOUPE sampler with one mask per anatomy")
        with torch.no_grad():
            first = self.mask_net.mask[:1].clone()
            self.mask_net.mask.copy_(first.expand_as(self.mask_net.mask))

    def init_loupe_variable_density(self, power, available, budget, eps=1e-2):
        """Start a straight-through loupe_2d mask at the variable-density prior instead of uniform noise.

        The starting probability is clamp(c * ((D - r) / D)^power, eps, 1 - eps), the acceptance prior of
        Sun et al. (TCI 2024, eq. 13) with c bisected so the `available` locations ([H, W], 1 = may be
        sampled) hold `budget` expected samples. The budget rescale is then the identity at step 0, and the
        clamp keeps every sigmoid off saturation so all locations still get a gradient.

        Returns the starting [H, W] probability.
        """
        if not (self.sampler_type in ("loupe_2d", "seq_adapt_2d") and self.mask_train_mode == "straight_through"
                and self.selection == "bernoulli"):
            raise ValueError("the variable-density start is for a straight-through loupe_2d or seq_adapt_2d mask with "
                             f"Bernoulli selection, got {self.sampler_type!r}, {self.mask_train_mode!r}, {self.selection!r}")
        available = available.to(torch.float64)
        if not eps * available.sum() < budget < (1 - eps) * available.sum():
            raise ValueError(f"a budget of {budget} is outside what [{eps}, {1 - eps}] probabilities can hold")
        prior = variable_density_prior(tuple(available.shape), power)[0, 0].to(torch.float64)

        def expected_samples(scale):
            return float((torch.clamp(scale * prior, eps, 1 - eps) * available).sum())

        low, high = 0.0, 1.0
        while expected_samples(high) < budget:
            high *= 2
        for _ in range(60):
            middle = 0.5 * (low + high)
            low, high = (middle, high) if expected_samples(middle) < budget else (low, middle)
        density = torch.clamp(high * prior, eps, 1 - eps)
        logits = torch.log(density / (1 - density)) / self.mask_net.slope
        with torch.no_grad():
            self.mask_net.mask.copy_(logits.view(1, *density.shape, 1).expand_as(self.mask_net.mask))
        return density.float()

    @staticmethod
    def _to_image_domain(kspace_channels):
        """IFFT each (real, imag) pair of a NHWC k-space stack, keeping the layout."""
        pairs = kspace_channels.reshape(*kspace_channels.shape[:-1], -1, 2)
        images = ifft_2d_img(torch.view_as_complex(pairs.contiguous()), axes=[1, 2])
        return torch.view_as_real(images).reshape(kspace_channels.shape)

    def _predict_probabilities(self, input_kspace, old_mask, recon_complex, gfactor, anatomy_labels, context=None,
                               details=None):
        """Run the mask network, returning (scores NCHW, uncertainty or None, anatomy_logits or None)."""
        if self.reads_context:
            if context is None:
                raise ValueError(f"{self.sampler_type} reads a StepContext (measured k-space, step, header); got none")
            return self.mask_net(old_mask, context, anatomy_labels, details=details) * (1 - old_mask), None, None

        if self.is_loupe:
            prob = self.mask_net(input_kspace, anatomy_labels).permute(0, 3, 1, 2)
            prob = prob.expand(input_kspace.shape[0], -1, -1, -1)
            already = (old_mask.sum(dim=-2, keepdim=True) == self.shape[0]).to(prob.dtype) \
                if self.line_constrained else old_mask
            return prob * (1 - already), None, None

        if self.line_constrained:
            prob, anatomy_logits = self.mask_net(input_kspace, old_mask, anatomy_labels=anatomy_labels)
            return prob, None, anatomy_logits

        if self.sampler_type in ("smooth_adapt_2d", "bank_adapt_2d", "cnn_router_2d"):
            return self.mask_net(input_kspace, anatomy_labels) * (1 - old_mask), None, None

        prob, uncertainty, anatomy_logits = self.mask_net(
            input_kspace, old_mask, recon=recon_complex, gfactor=gfactor,
            anatomy_labels=anatomy_labels,
        )
        return prob, uncertainty, anatomy_logits

    def _reinforce_forward(self, old_mask, budget, valid_mask, anatomy_labels, uniform=False):
        """Exact-budget Plackett-Luce sampling from the LOUPE mask's raw logits.

        Args:
            old_mask: [B, 1, H, W] locations already sampled in earlier steps.
            budget: Target number of *new* locations/columns this step.
            valid_mask: Optional [B, 1, H, W] mask of in-bounds k-space.
            anatomy_labels: Optional [B] long tensor.
            uniform: If True, sample uniformly at random instead of from the
                mask's learned logits, and don't touch mask_net's parameters
                (used by `mask_train_mode='random'` to pretrain a reconstructor
                against an arbitrary mask distribution, not the policy's own).

        Returns:
            binary_mask: [B, 1, H, W], old_mask union this step's draw.
            data_to_vis_sampler: dict, for visualization only.
            logp: [B] log-probability of this step's draw, differentiable in
                the mask logits -- what the REINFORCE loss term needs. None
                when `uniform=True` (no policy to credit) and in eval mode,
                where the mask is the deterministic top-k of the logits.
        """
        B = old_mask.shape[0]
        if uniform:
            flat = self.shape[1] if self.line_constrained else self.shape[0] * self.shape[1]
            raw = torch.zeros(B, flat, device=old_mask.device)
        else:
            raw = self.mask_net.raw_logits(anatomy_labels)  # [1 or B, ...]
            if raw.shape[0] == 1:
                raw = raw.expand(B, *raw.shape[1:])

        if self.line_constrained:
            logits = raw.reshape(B, self.shape[1])
            taken = (old_mask.sum(dim=-2, keepdim=True) == self.shape[0]).view(B, -1)
            if valid_mask is not None:
                taken = taken | ((valid_mask.sum(dim=2, keepdim=True) <= 0).view(B, -1))
        else:
            logits = raw.reshape(B, -1)
            taken = old_mask.reshape(B, -1) > 0
            if valid_mask is not None:
                taken = taken | (valid_mask.reshape(B, -1) <= 0)

        logits = logits.masked_fill(taken, float('-inf'))

        # Entropy of the first-pick categorical over remaining positions --
        # an exploration signal for `mask_train_mode='reinforce'`: high when
        # the policy still spreads mass broadly, collapsing toward 0 as it
        # commits to one pattern. Differentiable in the logits, so an
        # `entropy_weight` term in the loss can discourage premature collapse.
        probs = torch.softmax(logits, dim=1)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1)

        # A single Plackett-Luce call needs one shared k across the batch; if
        # per-example valid regions differ (e.g. padded mixed-anatomy data),
        # cap k at the tightest example rather than crash or silently pick a
        # different budget per row.
        budget = single_budget(budget, f"mask_train_mode={self.mask_train_mode!r}")
        k = min(int(round(float(budget))), int((~taken).sum(dim=1).min().item()))
        # In eval there is nothing to credit, so no log-prob is returned -- which also
        # keeps the REINFORCE term out of the validation loss that picks the best
        # checkpoint. The mask is a draw from the policy (reinforce_eval='sample'),
        # from `eval_generator` so it repeats every epoch, or its top-k ('topk').
        evaluating = not self.training and not uniform
        if evaluating and self.reinforce_eval == 'topk':
            order, logp = torch.topk(logits, k, dim=1).indices, None
        else:
            order, logp = plackett_luce_sample_and_logprob(
                logits, k, generator=self.eval_generator if evaluating else None)

        delta = torch.zeros_like(logits)
        delta.scatter_(1, order, 1.0)  # delta has no grad history -- safe in-place

        if self.line_constrained:
            delta_mask = delta.view(B, 1, 1, self.shape[1]).expand(-1, -1, self.shape[0], -1)
        else:
            delta_mask = delta.view(B, 1, self.shape[0], self.shape[1])

        binary_mask = torch.clamp(old_mask + delta_mask.detach(), min=0, max=1)

        vis_logits = logits[0].detach().clone()
        vis_logits[torch.isinf(vis_logits)] = 0.0
        data_to_vis_sampler = {
            'prob_mask': vis_logits.view(1, -1) if self.line_constrained else vis_logits.view(*self.shape),
            'rescaled_mask': delta_mask[0, 0].detach(),
            'binarized_mask': binary_mask[0, 0].detach(),
        }
        draws_policy = not (uniform or evaluating)
        return binary_mask, data_to_vis_sampler, (logp if draws_policy else None), (entropy if draws_policy else None)

    @property
    def reads_input(self) -> bool:
        """Whether the k-space passed to `forward` matters; the input-independent samplers only take its shape from it,
        and seq_adapt_2d reads its `context` instead."""
        return not (self.is_loupe or self.reads_context or self.sampler_type in ("caipi_2d", "poisson_2d", "autosamp_2d"))

    @property
    def reads_context(self) -> bool:
        """Whether `forward` needs a StepContext: the coil k-space measured so far, the step and the header."""
        return self.sampler_type in CONTEXT_SAMPLERS

    @property
    def data_blind(self) -> bool:
        return self.reads_context and self.mask_net.data_blind

    @property
    def reads_reconstruction(self) -> bool:
        return self.reads_context and self.mask_net.reads_reconstruction

    @property
    def complex_coils(self) -> int:
        """Virtual coils of the kscr2 SeqMRI-style input, 0 for every other sampler."""
        return self.mask_net.complex_coils if self.reads_context else 0

    def unscaled_probabilities(self, observed_kspace, old_mask, recon_complex=None, gfactor=None, anatomy_labels=None,
                               context=None, details=None):
        """The network's per-location scores before budget control: (scores NCHW, uncertainty or None, anatomy_logits or None)."""
        if not self.reads_input:
            return self._predict_probabilities(observed_kspace, old_mask, recon_complex, gfactor, anatomy_labels, context,
                                               details)
        sampler_input = torch.cat([observed_kspace, observed_kspace * old_mask.permute(0, 2, 3, 1)], dim=-1)
        if self.image_domain_input:
            sampler_input = self._to_image_domain(sampler_input)
        return self._predict_probabilities(sampler_input, old_mask, recon_complex, gfactor, anatomy_labels)

    def _draw_thresholds(self, probabilities):
        """Stratified thresholds for the `mask_draws` copies of each slice in a training batch, else None (fresh noise).

        Only training batches are tiled draw-major by the trainer; evaluation draws once per slice.
        """
        if self.mask_draws > 1 and self.training:
            return stratified_thresholds(probabilities, self.mask_draws)
        return None

    def select_locations(self, samp_prob_unscaled, old_mask, budget, valid_mask=None, threshold=None):
        """Turn unscaled per-location probabilities into this step's binary mask.

        Rescales to the sparsity `budget` implies over the still-available locations, then
        binarizes: a Bernoulli draw, or the exact top-k for `mnet_2d`. `budget` is one count, or one per slice.
        `threshold` (U(0, 1), the probabilities' shape) replaces the Bernoulli draw's fresh noise.

        Returns:
            (rescaled probabilities, old_mask union the new locations), both NCHW.
        """
        if self.line_constrained:
            sparsity = budget / self.shape[0]
            available = (old_mask.sum(dim=2, keepdim=True) < self.shape[0]).to(old_mask.dtype)
            if valid_mask is not None:
                valid_mask = (valid_mask.sum(dim=2, keepdim=True) > 0).to(old_mask.dtype)
        else:
            sparsity = budget / (self.shape[0] * self.shape[1])
            available = 1 - old_mask
        if valid_mask is not None:
            available = available * valid_mask

        if threshold is not None and (self.selection in ("dcm", "kernel_halftone") or self.exact_budget):
            raise ValueError("a threshold replaces a Bernoulli draw's noise; this sampler selects deterministically")
        if self.selection == "dcm":
            return self._decoupled_comparison(samp_prob_unscaled, old_mask, single_budget(budget, "selection='dcm'"),
                                              available)
        if self.selection in CAPPED_SELECTIONS:
            return self._capped_selection(samp_prob_unscaled, old_mask, budget, available, valid_mask, threshold)
        if self.selection == "blue_noise" and threshold is None:
            threshold = self.blue_noise_maps(len(samp_prob_unscaled), samp_prob_unscaled.device).to(samp_prob_unscaled.dtype)

        samp_prob = self.rescale(samp_prob_unscaled, sparsity, available)
        if self.selection == "blue_noise":
            scale = count_matching_scale(samp_prob, threshold, budget, available)
            samp_prob = (samp_prob * scale.view(-1, *[1] * (samp_prob.dim() - 1))).clamp(max=1)
        if self.selection == "kernel_halftone":
            threshold = self._kernel_halftone_thresholds(samp_prob, budget, available)
        if self.exact_budget:
            binary_mask = topk_straight_through(samp_prob, int(round(single_budget(budget, self.sampler_type))), available)
        else:
            binary_mask = self.binarize(samp_prob, threshold=self._draw_thresholds(samp_prob) if threshold is None else threshold)

        if valid_mask is not None:
            binary_mask = binary_mask * valid_mask

        return samp_prob, torch.clamp(old_mask + binary_mask, min=0, max=1)

    def _capped_selection(self, unscaled, old_mask, budget, available, valid_mask, threshold):
        """capped / capped_pair: `capped_probabilities` of the logits of the unscaled map, no multiply-down rescale. Coin
        flips from p in training (straight-through), the top-k in evaluation. capped_pair selects in `pair_rounds` rounds
        of budget / rounds, each after subtracting `interaction` of the mask so far (the old mask and earlier rounds).

        Returns (the summed per-round probabilities, old_mask union the chosen locations), as `select_locations` does.
        """
        scores = logit_scores(unscaled)
        available = available.expand_as(scores).to(scores.dtype)
        temperature = float(self.selection_temperature)
        share = budget / self.pair_rounds
        if threshold is not None and threshold.shape[1] != self.pair_rounds:
            raise ValueError(f"{self.selection} draws each of its {self.pair_rounds} rounds from its own U(0, 1) map "
                             f"(channel), got a threshold of shape {tuple(threshold.shape)}")
        new = torch.zeros_like(scores)
        expected = torch.zeros_like(scores)
        for round_index in range(self.pair_rounds):
            round_scores = scores
            if self.selection == "capped_pair":
                round_scores = scores - self.interaction(old_mask.detach() + new.detach())
            round_available = available * (1 - new.detach())
            probabilities = capped_probabilities(round_scores, share, round_available, temperature)
            if self.training or self.draw_at_eval:
                chosen = self.binarize(probabilities, threshold=None if threshold is None else threshold[:, round_index:round_index + 1])
            else:
                chosen = topk_per_slice(round_scores, share, round_available)
            new = new + chosen * round_available
            expected = expected + probabilities
        if valid_mask is not None:
            new = new * valid_mask
        return expected, torch.clamp(old_mask + new, min=0, max=1)

    def _decoupled_comparison(self, rejection_preference, old_mask, budget, available):
        """Deterministic mask of Sun et al. (IEEE TCI 2024): the `budget` available locations with the highest
        acceptance - rejection, where acceptance is the fixed variable-density prior and rejection is the learned
        map rescaled to the prior's mean over the available locations (their eq. 18), so neither map dominates.
        Backward: straight-through through budget * softmax(score / tau) over the available locations.

        Returns (that soft allocation, old_mask union the chosen locations), as `select_locations` does.
        """
        available = available.expand_as(rejection_preference).to(rejection_preference.dtype)
        acceptance = self.dcm_acceptance.to(rejection_preference.dtype).expand_as(rejection_preference)
        numel = rejection_preference[0].numel()
        rejection = torch.cat([
            self.rescale(rejection_preference[i:i + 1],
                         float((acceptance[i] * available[i]).sum() / numel), available[i:i + 1])
            for i in range(len(rejection_preference))])
        score = (acceptance - rejection).masked_fill(available <= 0, float('-inf'))
        allocation = budget * torch.softmax(score.flatten(1) / self.dcm_tau, dim=1).view_as(score)
        chosen = topk_straight_through(allocation, int(round(float(budget))), available)
        return allocation, torch.clamp(old_mask + chosen, min=0, max=1)

    def forward(self, observed_kspace, old_mask, budget, uncertainty_mask=None, valid_mask=None, recon_complex=None, gfactor=None, anatomy_labels=None, context=None,  # noqa: ARG002
                threshold=None, details=None):
        """`context` is the StepContext a `reads_context` sampler (seq_adapt_2d) needs. `threshold` replaces the
        Bernoulli draw's noise (`select_locations`). A `details` dict receives the step's unscaled and rescaled
        probabilities, and seq_adapt_2d's residual.

        Returns:
            binary_mask: Updated sampling mask (includes previous locations), shape NCHW
            data_to_vis_sampler: Dict of intermediate results for visualization
            anatomy_logits: [N, num_classes] or None
            logp: [B] Plackett-Luce log-probability of this step's draw, or
                None outside `mask_train_mode='reinforce'`.
            entropy: [B] entropy of this step's draw distribution, or None
                outside `mask_train_mode='reinforce'`.
        """
        if self.detach_kspace:
            observed_kspace = observed_kspace.detach()
        if threshold is not None and (self.sampler_type in ("caipi_2d", "poisson_2d", "autosamp_2d")
                                      or self.mask_train_mode != 'straight_through'):
            raise ValueError(f"a threshold replaces a Bernoulli draw's noise; {self.sampler_type} with "
                             f"mask_train_mode={self.mask_train_mode!r} draws none")

        if self.sampler_type in ("caipi_2d", "poisson_2d"):
            pattern = self.fixed_pattern(valid_mask).to(old_mask.dtype)
            binary_mask = torch.clamp(old_mask + pattern, max=1)
            data_to_vis_sampler = {
                'prob_mask': pattern[0, 0],
                'rescaled_mask': pattern[0, 0],
                'binarized_mask': binary_mask[0, 0].detach(),
            }
            return binary_mask, data_to_vis_sampler, None, None, None

        if self.sampler_type == "autosamp_2d":
            single_budget(budget, "autosamp_2d's fixed point count")
            new_mask, soft_mask = self.mask_net(old_mask, valid_mask)
            binary_mask = torch.clamp(old_mask + new_mask, min=0, max=1)
            data_to_vis_sampler = {
                'prob_mask': soft_mask,
                'rescaled_mask': new_mask[0, 0].detach(),
                'binarized_mask': binary_mask[0, 0].detach(),
            }
            return binary_mask, data_to_vis_sampler, None, None, None

        if self.mask_train_mode == 'reinforce':
            binary_mask, data_to_vis_sampler, logp, entropy = self._reinforce_forward(
                old_mask, budget, valid_mask, anatomy_labels)
            return binary_mask, data_to_vis_sampler, None, logp, entropy

        if self.mask_train_mode == 'random':
            binary_mask, data_to_vis_sampler, _, _ = self._reinforce_forward(
                old_mask, budget, valid_mask, anatomy_labels, uniform=True)
            return binary_mask, data_to_vis_sampler, None, None, None

        if self.flat_draw and self.training:
            samp_prob_unscaled, sampler_uncertainty, anatomy_logits = torch.full_like(old_mask, FLAT_PROBABILITY), None, None
        else:
            samp_prob_unscaled, sampler_uncertainty, anatomy_logits = self.unscaled_probabilities(
                observed_kspace, old_mask, recon_complex, gfactor, anatomy_labels, context, details)

        samp_prob, binary_mask = self.select_locations(samp_prob_unscaled, old_mask, budget, valid_mask, threshold=threshold)
        if details is not None:
            details.update(unscaled=samp_prob_unscaled, rescaled=samp_prob, threshold=threshold)

        data_to_vis_sampler = {
            'prob_mask': samp_prob_unscaled[0, 0, :, :].detach(),
            'rescaled_mask': samp_prob[0, 0, :, :].detach(),
            'binarized_mask': binary_mask[0, 0, :, :].detach(),
        }

        if sampler_uncertainty is not None:
            data_to_vis_sampler['sampler_uncertainty'] = sampler_uncertainty[0, 0].detach()

        return binary_mask, data_to_vis_sampler, anatomy_logits, None, None
