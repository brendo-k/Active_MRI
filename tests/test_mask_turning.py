import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndimage
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'seqmri_paper'))
from activemri.seqmri_paper.models import (LOUPE, SequentialUnet, TurnedLOUPE, corner_square,  # noqa: E402
                                           turn_centred_maps)
from evaluate import rollout, thresholds  # noqa: E402
from turning import turned_rollout  # noqa: E402


def test_turn_matches_the_scipy_turn_applied_to_the_data():
    maps = np.random.default_rng(0).random((3, 128, 128))
    angles = np.array([-15.0, 4.0, 12.5])
    turned = turn_centred_maps(torch.from_numpy(maps), torch.from_numpy(angles)).numpy()
    for m, a, t in zip(maps, angles, turned):
        reference = ndimage.rotate(np.fft.fftshift(m), a, reshape=False, order=1, mode='nearest')
        np.testing.assert_allclose(np.fft.fftshift(t), reference, atol=1e-9)


def test_turned_loupe_budget_centre_gradient_and_shared_draw():
    torch.manual_seed(0)
    model = TurnedLOUPE(1)
    kspace = torch.randn(4, 128, 128, 2)
    out = model(kspace, torch.tensor([0.0, 0.0, 10.0, -10.0]))
    mask = out['mask'][:, 0]
    assert mask[:, corner_square((128, 128), 16)].all()
    assert abs(mask.mean().item() - 1 / 8) < 1.1e-3
    assert torch.equal(mask[0], mask[1]) and not torch.equal(mask[0], mask[2])
    out['output'][0].mean().backward()
    assert model.gen_mask.mask.grad.abs().sum() > 0


def test_opposite_signs_mirror_each_other():
    torch.manual_seed(0)
    plus, minus = TurnedLOUPE(1), TurnedLOUPE(-1)
    minus.load_state_dict(plus.state_dict())
    a = torch.tensor([7.0, -3.0])
    assert torch.allclose(plus.turned_prob_map(a), minus.turned_prob_map(-a))


def test_unturned_rollout_equals_the_scoring_rollout():
    torch.manual_seed(0)
    kspace = torch.randn(1, 128, 128, 2)
    for model in (LOUPE(), SequentialUnet(), SequentialUnet(fixed_input=True)):
        model.eval()
        u = thresholds(0, 4)
        recon, masks, _ = rollout(model, kspace, u)
        recon_turn, mask_turn = turned_rollout(model, kspace, u, 0)
        assert torch.equal(masks[-1], mask_turn)
        assert torch.allclose(recon, recon_turn, atol=1e-5)
