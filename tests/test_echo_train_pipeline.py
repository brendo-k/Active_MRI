"""Echo-train weighting wired into SequentialSampling (activemri.physics.echo_train.EchoTrainSimulator).

Run with ``.venv/bin/python -m pytest tests/test_echo_train_pipeline.py`` from the repo root.

What the wiring must do, each pinned by a test here:
- off by default: no weights, and the forward is bitwise what it was;
- the calibration centre keeps weight 1, so the first step reads the unweighted centre;
- causal: every step reads the k-space weighted by the steps before it, and a location keeps the weight of the step
  that read it, so the final weights reproduce every step's input;
- the reconstructor gets mask * weights * k-space, and reconstruct_from_mask needs the forward's weights to match it;
- the mask gradient still reaches every step;
- `dc: divide` without noise is the unweighted acquisition (nothing is lost), and with noise every sample of the
  scan has the same thermal noise std, kept fixed per location across steps and repeated in validation.

The mechanics tests use `dc: blind`, where the weighted k-space reaches the sampler and reconstructor unchanged.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from activemri.models.sequential_sampling import SequentialSampling  # noqa: E402
from activemri.physics import brain_tissue_maps, echo_train, knee_tissue_maps  # noqa: E402
from activemri.physics.echo_train import EchoTrainSimulator, slice_contrast  # noqa: E402
from activemri.training.run_naming import run_name  # noqa: E402
from activemri.training.trainer import batch_echo_contrasts, batch_echo_inputs  # noqa: E402
from activemri.config import TrainConfig  # noqa: E402
from activemri.physics.tissue_segmentation import soft_tissue_maps  # noqa: E402
from activemri.utils.image_processing import fft_2d_img, ifft_2d_img  # noqa: E402
from activemri.utils.multistep import cross_decode, step_thresholds  # noqa: E402

SIZE = 64
COILS = 4
PRESELECT = 4
SPARSITY = 0.25
CONTRASTS = ['FLAIR', 'knee-PD']
ECHO_TRAIN = {
    'enabled': True, 'ordering': 'linear_ky', 'echo_spacing_ms': 5.0, 'max_flip_deg': 180.0,
    'reference_tissue_ms': [1000.0, 100.0],
    'contrasts': {'FLAIR': {'tissue_ms': [1084.0, 69.0], 'echo_train_length': 16},
                  'knee-PD': {'tissue_ms': [1240.0, 37.0], 'echo_train_length': 8}},
    'dc': 'blind', 'noise_scale': None,
}
ECHO_DIVIDE = {**ECHO_TRAIN, 'dc': 'divide'}
ECHO_NOISY = {**ECHO_DIVIDE, 'noise_scale': 1.5}
FLAIR_TISSUES = [['other', None, None], ['WM', 1084.0, 69.0], ['CSF', 4309.0, 1886.0]]
KNEE_TISSUES = [['muscle', 1420.0, 32.0], ['cartilage', 1240.0, 37.0], ['fluid', 3620.0, 767.0]]
SEGMENTED = {'tissue_model': 'segmented', 'contrasts': {
    'FLAIR': {**ECHO_TRAIN['contrasts']['FLAIR'], 'tissues': FLAIR_TISSUES},
    'knee-PD': {**ECHO_TRAIN['contrasts']['knee-PD'], 'tissues': KNEE_TISSUES}}}


@pytest.fixture(autouse=True)
def design_cache_in_tmp(tmp_path_factory, monkeypatch):
    """Designed trains go to a test directory, not the user's cache."""
    monkeypatch.setattr(echo_train, 'DESIGN_CACHE_DIR', tmp_path_factory.getbasetemp() / 'echo_trains')


class RecordingReconstructor(nn.Module):
    """The zero-filled SENSE image times a learned scale, keeping the masked k-space it was given."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
        self.inputs = []

    def forward(self, masked_kspace, sense_maps, mask, **kwargs):  # noqa: ARG002
        self.inputs.append(masked_kspace.detach())
        return self.scale * (ifft_2d_img(masked_kspace) * sense_maps.conj()).sum(dim=1, keepdim=True)


def model(sampler_type='loupe_2d', num_step=4, echo_train=ECHO_TRAIN, seed=0, **kwargs):
    torch.manual_seed(seed)
    return SequentialSampling(RecordingReconstructor(), shape=(SIZE, SIZE), sparsity=SPARSITY,
                              sampler_type=sampler_type, num_step=num_step, preselect_num=PRESELECT,
                              recon_type='varnet', budget_over='acquired', num_conditioning_classes=3,
                              residual_chans=4, residual_depth=2, echo_train=echo_train, **kwargs)


def data(seed=0):
    generator = torch.Generator().manual_seed(seed)
    kspace = torch.randn(2, COILS, SIZE, SIZE, 2, generator=generator)
    maps = torch.randn(2, COILS, SIZE, SIZE, dtype=torch.complex64, generator=generator)
    maps = maps / maps.abs().pow(2).sum(dim=1, keepdim=True).sqrt()
    return kspace, maps, torch.rand(2, 1, SIZE, SIZE, generator=generator)


def run(sampling_model, kspace, maps, target, contrasts=CONTRASTS, seed=5):
    torch.manual_seed(seed)
    return sampling_model(target, kspace, anatomy_labels=torch.tensor([0, 2]), sense_maps=maps,
                          echo_contrasts=contrasts)


def record_sampler_inputs(sampling_model):
    """Each step's (k-space it read, mask before it), appended as the steps run."""
    steps = []
    sample = sampling_model._sample

    def recording(full_kspace, observed_kspace, old_mask, *args, **kwargs):
        steps.append(SimpleNamespace(observed=observed_kspace.detach(), old_mask=old_mask.detach()))
        return sample(full_kspace, observed_kspace, old_mask, *args, **kwargs)

    sampling_model._sample = recording
    return steps


def test_off_by_default_is_bitwise_unchanged():
    kspace, maps, target = data()
    plain = run(model(echo_train=None), kspace, maps, target, contrasts=None)
    disabled = run(model(echo_train={**ECHO_TRAIN, 'enabled': False}), kspace, maps, target, contrasts=None)
    assert plain['echo_weights'] is None and disabled['echo_weights'] is None
    assert torch.equal(plain['output'], disabled['output'])
    assert torch.equal(plain['mask'], disabled['mask'])


def test_calibration_keeps_weight_one_and_new_samples_are_weighted():
    sampling_model = model()
    steps = record_sampler_inputs(sampling_model)
    kspace, maps, target = data()
    with torch.no_grad():
        weights = run(sampling_model, kspace, maps, target)['echo_weights']
    calibration = steps[0].old_mask > 0
    assert torch.equal(weights[calibration], torch.ones_like(weights[calibration]))
    assert torch.equal(steps[0].observed, kspace * steps[0].old_mask.unsqueeze(-1))
    acquired = run(sampling_model, kspace, maps, target)['mask'] > 0
    assert (weights[acquired & ~calibration] - 1).abs().max() > 0.05, "new samples carry no echo weighting"


@pytest.mark.parametrize('sampler_type', ['loupe_2d', 'seq_adapt_2d'])
def test_every_step_reads_the_kspace_weighted_by_the_steps_before_it(sampler_type):
    sampling_model = model(sampler_type)
    steps = record_sampler_inputs(sampling_model)
    kspace, maps, target = data()
    with torch.no_grad():
        weights = run(sampling_model, kspace, maps, target)['echo_weights']
    assert len(steps) == 4
    for index, step in enumerate(steps):
        expected = kspace * (weights * step.old_mask).unsqueeze(-1)
        assert torch.allclose(step.observed, expected), f"step {index} reads k-space its earlier steps did not weight"


def test_reconstructor_gets_the_weighted_kspace_and_reconstruct_from_mask_needs_the_weights():
    sampling_model = model()
    sampling_model.eval()
    kspace, maps, target = data()
    with torch.no_grad():
        prediction = run(sampling_model, kspace, maps, target)
        weights, mask = prediction['echo_weights'], prediction['mask']
        given = sampling_model.reconstructor.inputs[-1]
        assert torch.allclose(given, torch.view_as_complex(kspace * (mask * weights).unsqueeze(-1)))
        with pytest.raises(ValueError, match='echo_acquisition'):
            sampling_model.reconstruct_from_mask(kspace, mask, maps, torch.tensor([0, 2]))
        rebuilt = sampling_model.reconstruct_from_mask(kspace, mask, maps, torch.tensor([0, 2]),
                                                       echo_acquisition=prediction['echo_acquisition'])
    assert torch.allclose(rebuilt, prediction['output'])


def test_one_step_weights_are_one_block_of_trains():
    sampling_model = model(num_step=1)
    steps = record_sampler_inputs(sampling_model)
    kspace, maps, target = data()
    with torch.no_grad():
        prediction = run(sampling_model, kspace, maps, target)
    calibration = steps[0].old_mask
    block = (prediction['mask'] > 0).float() - calibration
    expected = torch.where(calibration > 0, torch.ones_like(calibration),
                           sampling_model.echo_train.block_weights(block, CONTRASTS))
    assert torch.equal(prediction['echo_weights'], expected)


def test_mask_gradient_reaches_every_step():
    sampling_model = model('loupe_2d', num_step=4)
    sampling_model.train()
    unscaled = []
    select = sampling_model.sampler.select_locations

    def recording(probabilities, old_mask, budget, valid_mask=None, threshold=None):
        probabilities.retain_grad()
        unscaled.append(probabilities)
        return select(probabilities, old_mask, budget, valid_mask, threshold=threshold)

    sampling_model.sampler.select_locations = recording
    kspace, maps, target = data()
    (run(sampling_model, kspace, maps, target)['output'] - target).abs().mean().backward()
    for index, probabilities in enumerate(unscaled):
        assert probabilities.grad is not None and probabilities.grad.abs().sum() > 0, f"step {index} gets no gradient"


def test_each_contrast_uses_its_own_train():
    simulator = EchoTrainSimulator.from_config(ECHO_TRAIN)
    assert simulator.relative_signals['FLAIR'][0].numel() == 16
    assert simulator.relative_signals['knee-PD'][0].numel() == 8
    for relative, centre in simulator.relative_signals.values():
        assert relative[centre].item() == pytest.approx(1.0)
    with pytest.raises(KeyError, match='T2'):
        simulator.block_weights(torch.ones(1, 1, SIZE, SIZE), ['T2'])


def test_refuses_missing_contrasts_and_unsupported_inputs():
    kspace, maps, target = data()
    with pytest.raises(ValueError, match='echo_contrasts'):
        run(model(), kspace, maps, target, contrasts=None)
    with pytest.raises(ValueError, match='line masks'):
        model('loupe_1d')
    with pytest.raises(ValueError, match="'full'"):
        model('seq_adapt_2d', sampler_input='full')
    with pytest.raises(ValueError, match='centre_echo'):
        EchoTrainSimulator.from_config({**ECHO_TRAIN, 'ordering': 'centre_out'})


def test_slice_contrast_reads_the_condition_or_the_brain_acquisition():
    assert slice_contrast('knee-PDFS', 'file1000001.h5') == 'knee-PDFS'
    assert slice_contrast('brain', 'file_brain_AXFLAIR_200_6002425.h5') == 'FLAIR'
    assert slice_contrast('brain', 'file_brain_AXT2_209_6000992.h5') == 'T2'
    assert slice_contrast('brain', 'file_brain_AXT1POST_201_6002725.h5') == 'T1'
    assert slice_contrast('brain', 'file_brain_AXT1PRE_203_6000646.h5') == 'T1'
    batch = {'condition': ['brain', 'knee-PD'], 'fname': ['file_brain_AXFLAIR_200_6002425.h5', 'file1000001.h5'],
             'slice_id': torch.tensor([3, 12])}
    assert batch_echo_contrasts(model(), batch) == ['FLAIR', 'knee-PD']
    assert batch_echo_contrasts(model(echo_train=None), batch) is None
    assert batch_echo_inputs(model(), batch) == {
        'echo_contrasts': ['FLAIR', 'knee-PD'],
        'echo_slices': [('file_brain_AXFLAIR_200_6002425.h5', 3), ('file1000001.h5', 12)]}
    assert batch_echo_inputs(model(echo_train=None), batch) == {}


def test_designed_flips_are_kept_on_disk_and_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(echo_train, 'DESIGN_CACHE_DIR', tmp_path)
    echo_train.designed_flips_deg.cache_clear()
    reference = echo_train.Tissue(1.0, 0.1)
    designed = echo_train.designed_flips_deg(6, 5e-3, reference, 180.0)
    assert len(list(tmp_path.glob('*.json'))) == 1
    echo_train.designed_flips_deg.cache_clear()
    monkeypatch.setattr(echo_train, 'highest_feasible_plateau', None)  # a redesign would now fail
    assert echo_train.designed_flips_deg(6, 5e-3, reference, 180.0) == designed
    echo_train.designed_flips_deg.cache_clear()


def test_run_name_marks_echo_train_runs():
    assert 'echo-linear-ky-dcblind' in run_name(TrainConfig(echo_train=ECHO_TRAIN))
    divide = run_name(TrainConfig(echo_train=ECHO_DIVIDE))
    assert 'echo-linear-ky' in divide and 'dcblind' not in divide and 'noise' not in divide
    assert 'echo-linear-ky-noise1.5' in run_name(TrainConfig(echo_train=ECHO_NOISY))
    assert 'echo-linear-ky-segmented-noise1.5' in run_name(TrainConfig(echo_train={**ECHO_NOISY, **SEGMENTED}))
    assert 'echo-' not in run_name(TrainConfig(echo_train={**ECHO_TRAIN, 'enabled': False}))


def test_divide_without_noise_is_the_unweighted_acquisition():
    """One known W > 0 per contrast loses nothing: a reconstructor that knows W sees exactly the unweighted data."""
    kspace, maps, target = data()
    with torch.no_grad():
        plain = run(model(echo_train=None), kspace, maps, target, contrasts=None)
        divided = run(model(echo_train=ECHO_DIVIDE), kspace, maps, target)
    assert (divided['echo_weights'] - 1).abs().max() > 0.05, "the acquisition was weighted"
    assert torch.equal(plain['mask'], divided['mask'])
    assert torch.allclose(plain['output'], divided['output'], rtol=1e-5, atol=1e-6)


def test_divide_hands_the_reconstructor_the_noisy_kspace_over_the_weights():
    sampling_model = model(echo_train=ECHO_NOISY)
    sampling_model.eval()
    kspace, maps, target = data()
    with torch.no_grad():
        prediction = run(sampling_model, kspace, maps, target)
    weights, noise, mask = prediction['echo_weights'], prediction['echo_acquisition'].noise, prediction['mask']
    measured = kspace * weights.unsqueeze(-1) + noise.added(weights.unsqueeze(-1))
    expected = torch.view_as_complex((measured / weights.unsqueeze(-1) * mask.unsqueeze(-1)).contiguous())
    assert torch.allclose(sampling_model.reconstructor.inputs[-1], expected, rtol=1e-5, atol=1e-6)


def test_every_sample_is_lifted_to_the_target_noise_std_and_brighter_ones_keep_their_own():
    """y - W k has std noise_scale * sigma0 once the source's own W * sigma0 is counted; a sample weighted above
    noise_scale already carries more, and added noise cannot take it away."""
    sigma0, weights = 0.3, torch.tensor([0.5, 1.0, 4.0]).view(1, 1, 3, 1, 1)
    noise = echo_train.ScanNoise(torch.randn(1, 2, 3, 20000, 2), torch.full((1, 2, 1, 1, 1), sigma0),
                                 torch.full((1, 2, 1, 1, 1), 1.5 * sigma0))
    source_noise = sigma0 * torch.randn(1, 2, 3, 20000, 2)
    total = weights * source_noise + noise.added(weights)
    assert torch.allclose(total.std(dim=(0, 1, 3, 4)), torch.tensor([1.5, 1.5, 4.0]) * sigma0, rtol=0.03)
    assert torch.equal(noise.added(weights)[:, :, 2], torch.zeros_like(noise.added(weights)[:, :, 2]))


def test_noise_level_and_draw_follow_the_source_kspace():
    generator = torch.Generator().manual_seed(1)
    sigma0 = torch.tensor([0.1, 0.4]).view(1, 2, 1, 1, 1)
    radius = torch.linspace(-1, 1, SIZE).abs()
    signal = 50 * torch.exp(-((radius[:, None] ** 2 + radius[None, :] ** 2) / 0.01))  # energy only near the centre
    kspace = signal[None, None, :, :, None] + sigma0 * torch.randn(1, 2, SIZE, SIZE, 2, generator=generator)
    kspace[..., :SIZE // 4, :] = 0  # partial Fourier: the source acquired nothing there
    assert torch.allclose(echo_train.kspace_noise_std(kspace), sigma0, rtol=0.1)
    noise = EchoTrainSimulator.from_config(ECHO_NOISY).scan_noise(kspace)
    assert torch.equal(noise.standard_normal[..., :SIZE // 4, :], torch.zeros_like(noise.standard_normal[..., :SIZE // 4, :]))
    assert torch.allclose(noise.target_std, 1.5 * noise.source_std)


def test_validation_noise_follows_the_slice_not_its_batch_position():
    sampling_model = model(echo_train=ECHO_NOISY)
    sampling_model.eval()
    kspace, _, _ = data()
    slices = [('file1000001.h5', 7), ('file1000002.h5', 7)]
    assert echo_train.slice_noise_seed(*slices[0]) != echo_train.slice_noise_seed(*slices[1])
    assert echo_train.slice_noise_seed(*slices[0]) == echo_train.slice_noise_seed('file1000001.h5', torch.tensor(7))
    in_order = sampling_model.start_echo_acquisition(kspace, CONTRASTS, slices).noise.standard_normal
    swapped = sampling_model.start_echo_acquisition(kspace.flip(0), CONTRASTS[::-1], slices[::-1]).noise.standard_normal
    assert torch.equal(in_order, swapped.flip(0))
    assert not torch.equal(in_order[0], in_order[1])


def test_noisy_reconstruct_from_mask_needs_the_forward_noise_and_validation_repeats():
    sampling_model = model(echo_train=ECHO_NOISY)
    sampling_model.eval()
    kspace, maps, target = data()
    labels = torch.tensor([0, 2])
    with torch.no_grad():
        first, again = run(sampling_model, kspace, maps, target), run(sampling_model, kspace, maps, target)
        assert torch.equal(first['output'], again['output']), "validation noise changes between forwards"
        with pytest.raises(ValueError, match='echo_acquisition'):
            sampling_model.reconstruct_from_mask(kspace, first['mask'], maps, labels)
        rebuilt = sampling_model.reconstruct_from_mask(kspace, first['mask'], maps, labels,
                                                       echo_acquisition=first['echo_acquisition'])
    assert torch.allclose(rebuilt, first['output'])
    sampling_model.train()
    with torch.no_grad():
        trained = [run(sampling_model, kspace, maps, target, seed=seed)['echo_acquisition'].noise.standard_normal
                   for seed in (1, 2)]
    assert not torch.equal(*trained), "training must draw fresh noise"


@pytest.mark.parametrize('sampler_type', ['loupe_2d', 'seq_adapt_2d'])
def test_a_trajectory_rebuilds_the_forward_acquisition_as_the_eval_script_does(sampler_type):
    """eval_multistep_adaptivity scores sample_trajectory's masks with echo_weights_for and echo_noise_for."""
    sampling_model = model(sampler_type, echo_train=ECHO_NOISY)
    sampling_model.eval()
    kspace, maps, target = data()
    labels = torch.tensor([0, 2])
    thresholds = step_thresholds(3, [0, 1], sampling_model.num_step, (SIZE, SIZE), 'cpu')
    with torch.no_grad():
        prediction = sampling_model(target, kspace, anatomy_labels=labels, sense_maps=maps, thresholds=thresholds,
                                    echo_contrasts=CONTRASTS)
        masks, _ = sampling_model.sample_trajectory(kspace, labels, thresholds, sense_maps=maps, echo_contrasts=CONTRASTS)
        calibration = sampling_model._initial_masks(kspace)[0]
        acquisition = sampling_model.echo_acquisition_for(kspace, masks, calibration, CONTRASTS)
        assert torch.equal(masks[-1], prediction['mask'])
        assert torch.equal(acquisition.echoes, prediction['echo_acquisition'].echoes)
        rebuilt = sampling_model.reconstruct_from_mask(kspace, masks[-1], maps, labels, echo_acquisition=acquisition)
        decoded = cross_decode({'run': sampling_model}, kspace, {'run': masks[-1]}, labels, {'run': maps},
                               echo_acquisitions={'run': acquisition})
    assert torch.allclose(rebuilt, prediction['output'])
    assert torch.allclose(decoded['run', 'run'], prediction['output'])


def test_maps_from_the_noisy_calibration_rebuild_the_forward_without_given_maps():
    """With no maps given, forward, sense_maps_for(kspace, noise) and cross_decode all estimate from the same noisy
    calibration, as eval_multistep_adaptivity's noisy cross-decoding does."""
    sampling_model = model('seq_adapt_2d', echo_train=ECHO_NOISY)
    sampling_model.eval()
    kspace, _, target = data()
    labels = torch.tensor([0, 2])
    thresholds = step_thresholds(3, [0, 1], sampling_model.num_step, (SIZE, SIZE), 'cpu')
    with torch.no_grad():
        prediction = sampling_model(target, kspace, anatomy_labels=labels, thresholds=thresholds,
                                    echo_contrasts=CONTRASTS)
        masks, _ = sampling_model.sample_trajectory(kspace, labels, thresholds, echo_contrasts=CONTRASTS)
        acquisition = sampling_model.echo_acquisition_for(kspace, masks, sampling_model._initial_masks(kspace)[0],
                                                          CONTRASTS)
        clean_maps = sampling_model.sense_maps_for(kspace)[0]
        noisy_maps = sampling_model.sense_maps_for(kspace, acquisition)[0]
        decoded = cross_decode({'run': sampling_model}, kspace, {'run': masks[-1]}, labels,
                               echo_acquisitions={'run': acquisition})
    assert torch.equal(masks[-1], prediction['mask'])
    assert torch.allclose(prediction['sense_maps'], noisy_maps)
    assert not torch.allclose(noisy_maps, clean_maps), "the calibration noise never reached the maps"
    assert torch.allclose(decoded['run', 'run'], prediction['output'])


def test_a_decoder_without_echo_trains_refuses_an_echo_acquisition():
    kspace, maps, target = data()
    with torch.no_grad():
        prediction = run(model(), kspace, maps, target)
        with pytest.raises(ValueError, match='does not simulate echo trains'):
            model(echo_train=None).reconstruct_from_mask(kspace, prediction['mask'], maps, torch.tensor([0, 2]),
                                                         echo_acquisition=prediction['echo_acquisition'])


def test_refuses_bad_dc_and_noise_settings():
    with pytest.raises(ValueError, match='dc'):
        EchoTrainSimulator.from_config({**ECHO_TRAIN, 'dc': 'gradient'})
    with pytest.raises(ValueError, match='noise_scale'):
        EchoTrainSimulator.from_config({**ECHO_TRAIN, 'noise_scale': 0.5})


def phantom(seed=0):
    """K-space [2, C, H, W, 2] of a disk with three intensity rings in smooth coil sensitivities, plus faint noise."""
    generator = torch.Generator().manual_seed(seed)
    axis = torch.linspace(-1, 1, SIZE)
    radius = (axis[:, None] ** 2 + axis[None, :] ** 2).sqrt()
    image = torch.where(radius < 0.3, 1.0, torch.where(radius < 0.55, 0.5, torch.where(radius < 0.8, 0.2, 0.0)))
    angles = torch.arange(COILS) * 2 * torch.pi / COILS
    sensitivities = torch.exp(1j * (angles[:, None, None] + axis[None, :, None] + axis[None, None, :]))
    coil_images = (image * sensitivities).to(torch.complex64).expand(2, -1, -1, -1)
    kspace = torch.view_as_real(fft_2d_img(coil_images)).contiguous()
    return kspace + 1e-3 * torch.randn(kspace.shape, generator=generator)


def test_segmented_kspace_reduces_to_the_representative_one():
    """Zero tissue maps, or tissues that all equal the representative one, read exactly as option A; the calibration
    region (centre echo, every W_t = 1) is the source k-space."""
    kspace = phantom()
    representative = EchoTrainSimulator.from_config(ECHO_TRAIN)
    segmented = EchoTrainSimulator.from_config({**ECHO_TRAIN, **SEGMENTED})
    block = torch.rand(2, 1, SIZE, SIZE, generator=torch.Generator().manual_seed(4)) < 0.3
    started = segmented.start(kspace, CONTRASTS)
    assert started.tissue_kspace is not None and started.tissue_kspace.abs().sum() > 0
    assert torch.allclose(segmented.observe(kspace, started), kspace, atol=1e-6)
    acquired = segmented.after_step(started, torch.zeros_like(block, dtype=torch.float), block.float())
    plain = representative.observe(kspace, acquired.replace_echoes(acquired.echoes))
    without_tissues = echo_train.EchoAcquisition(acquired.echoes, acquired.contrasts, None,
                                                 torch.zeros_like(acquired.tissue_kspace))
    assert torch.equal(segmented.observe(kspace, without_tissues), representative.observe(kspace, without_tissues))
    same = {**ECHO_TRAIN, **SEGMENTED, 'contrasts': {
        name: {**protocol, 'tissues': [[t, *protocol['tissue_ms']] for t in ('a', 'b', 'c')]}
        for name, protocol in ECHO_TRAIN['contrasts'].items()}}
    as_representative = EchoTrainSimulator.from_config(same)
    assert torch.allclose(as_representative.observe(kspace, acquired), plain, atol=1e-5)


def test_segmented_divide_without_noise_loses_information():
    """The reconstructor knows the train, not the tissues: y / W_A is no longer the source k-space where tissues
    with other relaxation times were read away from the centre echo."""
    kspace = phantom()
    segmented = EchoTrainSimulator.from_config({**ECHO_DIVIDE, **SEGMENTED})
    block = torch.ones(2, 1, SIZE, SIZE)
    acquired = segmented.after_step(segmented.start(kspace, CONTRASTS), torch.zeros_like(block), block)
    error = (segmented.observe(kspace, acquired) - kspace).norm() / kspace.norm()
    assert error > 1e-3, "segmented tissues changed nothing"


def test_soft_tissue_maps_order_classes_by_intensity_inside_the_body():
    kspace = phantom()
    maps = soft_tissue_maps(kspace, ['brain', 'knee'], [3, 2])
    assert maps.shape == (2, 3, SIZE, SIZE)
    assert torch.equal(maps[1, 2], torch.zeros_like(maps[1, 2]))
    assert maps.sum(dim=1).max() <= 1 + 1e-5
    centre, rim = maps[0, :, SIZE // 2, SIZE // 2], maps[0, :, SIZE // 2, int(SIZE * 0.85)]
    assert centre.argmax() == 2 and rim.argmax() == 0, "classes are not ordered dark to bright"
    assert maps[0, :, 0, 0].sum() == 0, "the background is outside every tissue"


def test_segmented_forward_runs_and_keeps_the_acquisition_for_rescoring():
    sampling_model = model(echo_train={**ECHO_NOISY, **SEGMENTED})
    sampling_model.eval()
    kspace, maps, target = phantom(), data()[1], data()[2]
    labels = torch.tensor([0, 2])
    with torch.no_grad():
        prediction = sampling_model(target, kspace, anatomy_labels=labels, sense_maps=maps, echo_contrasts=CONTRASTS)
        acquisition = prediction['echo_acquisition']
        assert acquisition.tissue_kspace.shape[:3] == (2, 3, COILS)
        rebuilt = sampling_model.reconstruct_from_mask(kspace, prediction['mask'], maps, labels,
                                                       echo_acquisition=acquisition)
        one = sampling_model.reconstruct_from_mask(kspace[1:], prediction['mask'][1:], maps[1:], labels[1:],
                                                   echo_acquisition=acquisition[1:])
    assert torch.allclose(rebuilt, prediction['output'])
    assert torch.allclose(one, prediction['output'][1:], atol=1e-6)


def test_segmented_model_needs_tissues_for_every_contrast():
    with pytest.raises(ValueError, match='tissues'):
        EchoTrainSimulator.from_config({**ECHO_TRAIN, 'tissue_model': 'segmented'})
    with pytest.raises(ValueError, match='tissue_model'):
        EchoTrainSimulator.from_config({**ECHO_TRAIN, 'tissue_model': 'pixelwise'})


BRAIN_TISSUES = {'WM': [1084.0, 69.0], 'GM': [1820.0, 99.0], 'CSF': [4309.0, 1886.0], 'extracerebral': [None, None]}


def fsl_config(cache_dir):
    return {**ECHO_TRAIN, **SEGMENTED, 'brain_segmentation': 'fsl', 'brain_tissue_cache': str(cache_dir),
            'brain_tissues': BRAIN_TISSUES}


def cached_brain_volume(cache_dir, fname='file_brain_AXFLAIR_200_6002458.h5', slices=(4, 5), seed=0):
    """Write random tissue maps [S, 4, SIZE, SIZE] for `fname` into a test cache; returns them (as stored, /255)."""
    generator = torch.Generator().manual_seed(seed)
    maps = torch.rand(len(slices), 4, SIZE, SIZE, generator=generator)
    maps = (maps / maps.sum(dim=1, keepdim=True)).numpy()
    brain_tissue_maps.save_volume_maps(brain_tissue_maps.volume_cache_path(cache_dir, fname, (SIZE, SIZE)), list(slices), maps,
                                       {'test': True})
    return (maps * 255).round() / 255


def test_brain_tissue_cache_round_trips_and_names_what_is_missing(tmp_path):
    stored = cached_brain_volume(tmp_path)
    cache = brain_tissue_maps.TissueMapCache(tmp_path)
    assert torch.allclose(torch.from_numpy(cache.maps('file_brain_AXFLAIR_200_6002458.h5', 5, (SIZE, SIZE))),
                          torch.from_numpy(stored[1]).float(), atol=1e-6)
    with pytest.raises(KeyError, match='slice 9'):
        cache.maps('file_brain_AXFLAIR_200_6002458.h5', 9, (SIZE, SIZE))
    with pytest.raises(FileNotFoundError, match='build_brain_tissue_maps'):
        cache.maps('file_brain_AXFLAIR_999_0000000.h5', 0, (SIZE, SIZE))
    with pytest.raises(FileNotFoundError, match='build_brain_tissue_maps'):
        cache.maps('file_brain_AXFLAIR_200_6002458.h5', 5, (2 * SIZE, 2 * SIZE))


def test_fsl_brain_maps_feed_brain_slices_and_intensity_classes_the_rest(tmp_path):
    stored = cached_brain_volume(tmp_path)
    simulator = EchoTrainSimulator.from_config(fsl_config(tmp_path))
    assert simulator.mapped_contrasts == {'FLAIR'}
    assert simulator.tissue_signals['FLAIR'].shape[0] == 4 and simulator.tissue_signals['knee-PD'].shape[0] == 3
    assert torch.equal(simulator.tissue_signals['FLAIR'][3], simulator.relative_signals['FLAIR'][0]), \
        "extracerebral with null T1/T2 is read at the representative weights"
    kspace = phantom()
    slices = [('file_brain_AXFLAIR_200_6002458.h5', 4), ('file1000001.h5', 0)]
    maps = simulator.tissue_maps(kspace, CONTRASTS, slices)
    assert maps.shape == (2, 4, SIZE, SIZE)
    assert torch.allclose(maps[0], torch.from_numpy(stored[0]).float(), atol=1e-6)
    assert torch.allclose(maps[1, :3], soft_tissue_maps(kspace[1:], ['knee'], [3])[0])
    assert torch.equal(maps[1, 3], torch.zeros_like(maps[1, 3]))
    with pytest.raises(ValueError, match='slice'):
        simulator.tissue_maps(kspace, CONTRASTS)


def test_fsl_maps_run_through_the_forward_with_the_batch_slices(tmp_path):
    cached_brain_volume(tmp_path)
    sampling_model = model(echo_train={**fsl_config(tmp_path), 'noise_scale': 1.5, 'dc': 'divide'})
    sampling_model.eval()
    kspace, maps, target = phantom(), data()[1], data()[2]
    labels, slices = torch.tensor([0, 2]), [('file_brain_AXFLAIR_200_6002458.h5', 5), ('file1000001.h5', 0)]
    with torch.no_grad():
        prediction = sampling_model(target, kspace, anatomy_labels=labels, sense_maps=maps, echo_contrasts=CONTRASTS,
                                    echo_slices=slices)
        rebuilt = sampling_model.reconstruct_from_mask(kspace, prediction['mask'], maps, labels,
                                                       echo_acquisition=prediction['echo_acquisition'])
        with pytest.raises(ValueError, match='slice'):
            sampling_model(target, kspace, anatomy_labels=labels, sense_maps=maps, echo_contrasts=CONTRASTS)
    assert prediction['echo_acquisition'].tissue_kspace.shape[1] == 4
    assert torch.allclose(rebuilt, prediction['output'])


def test_fsl_segmentation_applies_only_to_the_segmented_model(tmp_path):
    representative = EchoTrainSimulator.from_config({**fsl_config(tmp_path), 'tissue_model': 'representative'})
    assert representative.map_caches == {} and representative.tissue_signals is None
    with pytest.raises(ValueError, match='brain_segmentation'):
        EchoTrainSimulator.from_config({**fsl_config(tmp_path), 'brain_segmentation': 'synthseg'})


def test_option_b_drops_qc_excluded_volumes_and_option_a_keeps_them(tmp_path):
    shape = (SIZE, SIZE)
    for stem, excluded in (('file_brain_AXFLAIR_201_6002867', True), ('file_brain_AXFLAIR_200_6002458', False)):
        brain_tissue_maps.save_volume_maps(brain_tissue_maps.volume_cache_path(tmp_path, f'{stem}.h5', shape), [0],
                                           np.zeros((1, 4, SIZE, SIZE)), {'qc': {'excluded': excluded}})
    assert brain_tissue_maps.excluded_volumes(tmp_path, shape) == {'file_brain_AXFLAIR_201_6002867.h5'}
    assert brain_tissue_maps.excluded_volumes(tmp_path, (2 * SIZE, 2 * SIZE)) == set()
    from omegaconf import OmegaConf
    from activemri.training.builders import echo_train_excluded_files
    segmented = OmegaConf.create({'echo_train': {**fsl_config(tmp_path), 'enabled': True}})
    assert echo_train_excluded_files(segmented, shape) == {'file_brain_AXFLAIR_201_6002867.h5'}
    for change in ({'tissue_model': 'representative'}, {'enabled': False}, {'brain_segmentation': 'intensity'}):
        assert echo_train_excluded_files(OmegaConf.merge(segmented, {'echo_train': change}), shape) == set()


KNEE_TISSUES = {'fluid': [3620.0, 767.0]}


def knee_fluid_config(cache_dir):
    return {**ECHO_TRAIN, **SEGMENTED, 'knee_segmentation': 'fluid', 'knee_tissue_cache': str(cache_dir),
            'knee_tissues': KNEE_TISSUES}


def cached_knee_volume(cache_dir, fname='file1000001.h5', slices=(0, 1), excluded=False, seed=0):
    """Write a random fluid share map [S, SIZE, SIZE] for `fname` into a test cache; returns it as stored (/255)."""
    share = torch.rand(len(slices), SIZE, SIZE, generator=torch.Generator().manual_seed(seed)).numpy()
    knee_tissue_maps.save_knee_maps(cache_dir, fname, list(slices), share, {'qc': {'excluded': excluded}})
    return (share * 255).round() / 255


def test_knee_fluid_maps_feed_knee_slices_with_fluid_echoes_and_intensity_classes_the_rest(tmp_path):
    stored = cached_knee_volume(tmp_path)
    simulator = EchoTrainSimulator.from_config(knee_fluid_config(tmp_path))
    assert simulator.mapped_contrasts == {'knee-PD'}
    fluid = simulator.tissue_signals['knee-PD']
    assert fluid.shape[0] == 1 and simulator.tissue_signals['FLAIR'].shape[0] == 3
    assert 1 < fluid[0, 0] < simulator.relative_signals['knee-PD'][0][0], \
        "over the centre echo, fluid (T2 767 ms) is flatter than cartilage (37 ms)"
    kspace = phantom()
    maps = simulator.tissue_maps(kspace, CONTRASTS, [('file_brain_AXFLAIR_200_6002458.h5', 4), ('file1000001.h5', 1)])
    assert torch.allclose(maps[1, 0], torch.from_numpy(stored[1]).float(), atol=1e-6)
    assert torch.equal(maps[1, 1:], torch.zeros_like(maps[1, 1:]))
    assert torch.allclose(maps[0], soft_tissue_maps(kspace[:1], ['brain'], [3])[0])
    with pytest.raises(FileNotFoundError, match='build_knee_tissue_maps'):
        simulator.tissue_maps(kspace, CONTRASTS, [('file_brain_AXFLAIR_200_6002458.h5', 4), ('file1009999.h5', 0)])
    with pytest.raises(ValueError, match='knee_segmentation'):
        EchoTrainSimulator.from_config({**knee_fluid_config(tmp_path), 'knee_segmentation': 'unet'})


def test_option_b_drops_qc_excluded_knee_volumes(tmp_path):
    cached_knee_volume(tmp_path, 'file1000001.h5', excluded=True)
    cached_knee_volume(tmp_path, 'file1000002.h5')
    from omegaconf import OmegaConf
    from activemri.training.builders import echo_train_excluded_files
    segmented = OmegaConf.create({'echo_train': {**knee_fluid_config(tmp_path), 'enabled': True}})
    assert echo_train_excluded_files(segmented, (SIZE, SIZE)) == {'file1000001.h5'}
    for change in ({'tissue_model': 'representative'}, {'knee_segmentation': 'intensity'}):
        assert echo_train_excluded_files(OmegaConf.merge(segmented, {'echo_train': change}), (SIZE, SIZE)) == set()


def knee_disk(size=48, radius=20):
    rows, cols = np.mgrid[:size, :size]
    return (rows - size / 2) ** 2 + (cols - size / 2) ** 2 <= radius ** 2


def test_skin_connected_fluid_is_removed_and_joint_fluid_kept():
    body = knee_disk()[None]
    fraction = np.zeros(body.shape, dtype=np.float32)
    fraction[0, 22:26, 22:26] = 0.9  # joint space, far from the skin
    fraction[0, 4:8, 20:28] = 0.9  # subcutaneous rim
    cleaned = knee_tissue_maps.without_skin_connected(fraction, body, (1.0, 1.0, 3.0))
    assert cleaned[0, 22:26, 22:26].min() == pytest.approx(0.9) and not cleaned[0, :10].any()


def test_fluid_signal_share_is_one_in_pure_fluid_and_split_by_brightness_in_mixed_pixels():
    body = knee_disk()[None]
    volume = np.where(body, 0.2, 0.0)
    fraction = np.zeros(body.shape)
    fraction[0, 18:30, 18:30] = 1.0
    volume[0, 18:30, 18:30] = 0.8
    fraction[0, 18, 30], volume[0, 18, 30] = 0.5, 0.5  # half fluid (0.4) + half other (0.1)
    share, bright = knee_tissue_maps.fluid_signal_share(fraction, volume, volume, body)
    assert bright == pytest.approx(0.8) and share[0, 20, 20] == pytest.approx(1.0)
    assert share[0, 18, 30] == pytest.approx(0.8) and share[0, 5, 24] == 0


def test_pair_alignment_moves_the_pdfs_label_onto_pd():
    rng = np.random.default_rng(0)
    pd = np.stack([np.where(knee_disk(64, 24), 1.0, 0.0) + 0.3 * (rng.random((64, 64)) > 0.97) for _ in range(3)])
    pdfs = np.roll(pd, (2, -1), axis=(1, 2))
    label = np.roll(np.zeros_like(pd) + knee_disk(64, 8), (2, -1), axis=(1, 2))
    moved, keep, summary = knee_tissue_maps.aligned_label(label, pd, pdfs)
    assert np.allclose(summary['median_shift_px'], [-2, 1], atol=0.3) and list(keep) == [0, 1, 2]
    assert np.abs(moved - knee_disk(64, 8)).mean() < 0.01


def test_shifted_copies_zero_fill_and_keep_the_original_in_the_middle():
    maps = torch.arange(16.0).reshape(1, 1, 4, 4)
    copies = knee_tissue_maps.shifted_copies(maps, 1)
    assert copies.shape == (9, 1, 1, 4, 4) and torch.equal(copies[4], maps)
    assert torch.equal(copies[0][0, 0, 1:, 1:], maps[0, 0, :3, :3]) and not copies[0][0, 0, 0].any()


def test_signal_shares_split_mixed_pixels_by_brightness():
    """A FLAIR sulcal pixel half CSF (nulled, dim) and half GM gives most of its signal to GM; pure pixels keep share 1;
    nothing outside the brain or without signal."""
    brain = np.array([[[True, True, True, False, True]]])
    fractions = {'WM': np.array([[[1.0, 0.0, 0.0, 1.0, 0.0]]]), 'GM': np.array([[[0.0, 0.5, 0.0, 0.0, 0.0]]]),
                 'CSF': np.array([[[0.0, 0.5, 1.0, 0.0, 0.0]]])}
    shares = brain_tissue_maps.signal_shares(fractions, {'WM': 0.2, 'GM': 0.3, 'CSF': 0.05}, brain)
    assert shares['WM'][0, 0, 0] == 1.0 and shares['CSF'][0, 0, 2] == 1.0
    assert shares['CSF'][0, 0, 1] == pytest.approx(0.05 / 0.35) and shares['GM'][0, 0, 1] == pytest.approx(0.3 / 0.35)
    total = sum(shares.values())
    assert np.all(total <= 1 + 1e-12) and total[0, 0, 3] == 0 and total[0, 0, 4] == 0
    dark = brain_tissue_maps.signal_shares(fractions, {'WM': 0.0, 'GM': 0.0, 'CSF': 0.0}, brain)
    assert all(np.isfinite(value).all() and not value.any() for value in dark.values())
