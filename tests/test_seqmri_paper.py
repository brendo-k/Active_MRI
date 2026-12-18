import numpy as np
import torch

from activemri.seqmri_paper.data import centre_block, rotate_kspace
from activemri.seqmri_paper.models import (LOUPE, SequentialUnet, corner_square, real_image_kspace,
                                           zero_filled_image)


def test_zero_filled_of_full_kspace_is_the_image_for_every_batch_member():
    torch.manual_seed(0)
    images = torch.rand(3, 1, 128, 128)
    back = zero_filled_image(real_image_kspace(images))
    assert torch.allclose(back[:, :1], images, atol=1e-5)
    assert back[:, 1].abs().max() < 1e-5


def test_loupe_draws_budget_with_centre_and_one_mask_per_batch():
    torch.manual_seed(0)
    model = LOUPE()
    mask = model(torch.randn(4, 128, 128, 2))['mask'][:, 0]
    centre = corner_square((128, 128), 16)
    assert mask[:, centre].all()
    assert abs(mask.mean().item() - 1 / 8) < 2e-3
    assert torch.equal(mask[0], mask[3])


def test_sequential_unet_reaches_budget_and_twin_ignores_data():
    torch.manual_seed(0)
    for fixed in (False, True):
        out = SequentialUnet(fixed_input=fixed)(torch.randn(2, 128, 128, 2), return_scores=True)
        assert len(out['output']) == 4
        assert abs(out['mask'].mean().item() - 1 / 8) < 2e-3
    twin = SequentialUnet(fixed_input=True)
    k = torch.randn(1, 128, 128, 2)
    first = twin(k, return_scores=True)['step_scores'][0]
    second = twin(5 * torch.randn(1, 128, 128, 2), return_scores=True)['step_scores'][0]
    assert torch.allclose(first, second)


def test_rotating_the_stored_block_matches_rotating_the_full_kspace():
    rng = np.random.default_rng(0)
    full = (rng.standard_normal((640, 368)) + 1j * rng.standard_normal((640, 368))).astype(np.complex64)
    for angle in (-15.0, 9.0):
        a = centre_block(rotate_kspace(full, angle), 128)
        b = centre_block(rotate_kspace(centre_block(full, 192), angle), 128)
        assert np.linalg.norm(a - b) / np.linalg.norm(a) < 1e-6
