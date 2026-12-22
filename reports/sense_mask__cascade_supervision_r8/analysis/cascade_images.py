"""The decode of every cascade on three val slices, for the four arms at one seed (the images behind the probe).

Slices: per protocol, the slice of median null gain (null_cascade - null_region trainer PSNR, seed 42). Each arm's
network runs its own evaluation mask on the slice (batch of one, the val loader's dataset and collate function), and
the k-space state after cascade c (c = 0: zero-filled input) is decoded with cascade_probe.py's output step. Checks
against the scorer (batches of 16, fused cascades): the evaluation mask is identical, and the last decode's PSNR in the
metric mask is within 0.05 dB of the scorer's (pixel values differ by up to about 2% of the peak: batch size and the
fused path change float rounding). Writes EXP_DIR/scores/cascade_images.npz: decode
(arm, slice, cascade, H, W) float16, mask (arm, slice, H, W), keys, arms.

    python reports/sense_mask__cascade_supervision_r8/analysis/cascade_images.py --device cuda:0
"""
import argparse
import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cascade_probe import cascade_states, load_model, val_loader  # noqa: E402
from common import EXP_DIR, GROUPS, PROTOCOLS, arm, image_file, slices  # noqa: E402
from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402

SEED = 42
OUT = EXP_DIR / 'scores' / 'cascade_images.npz'


def chosen_keys():
    gain = slices(arm('null_cascade', SEED)).trainer_psnr - slices(arm('null_region', SEED)).trainer_psnr
    condition = slices(arm('null_region', SEED)).condition
    keys = []
    for protocol in PROTOCOLS:
        ordered = gain[condition == protocol].sort_values()
        keys.append(ordered.index[len(ordered) // 2])
    return keys


@torch.no_grad()
def decode(name, keys, device):
    model = load_model(name, device)
    loader = val_loader(name, 0)
    order = list(slices(name).index)
    saved = np.load(image_file(name))
    assert list(saved['keys']) == order, name
    decodes, masks = [], []
    for key in keys:
        item = loader.dataset[order.index(key)]
        batch = loader.collate_fn([item])
        assert f'{batch["fname"][0]}:{int(batch["slice_id"][0])}' == key, (key, batch['fname'][0], batch['slice_id'][0])
        full = batch['kspace'].to(device)
        target = batch['target'].to(device).unsqueeze(1)
        maps, _ = model.sense_maps_for(full)
        pred = model(target[:, 0], full, sense_maps=maps)
        support = torch.ones_like(target, dtype=torch.bool)
        states = [output[0, 0].float().cpu().numpy() for _, output, *_ in
                  cascade_states(model, full, torch.view_as_complex(full.contiguous()), pred['mask'].float(), maps,
                                 support, support)]
        mask = pred['mask'][0, 0].bool().cpu().numpy()
        assert np.array_equal(mask, saved['mask'][order.index(key)]), (name, key, 'evaluation mask differs')
        metric = metric_mask_from_real_kspace(full, list(batch['anatomy'])).bool()[0, 0].cpu().numpy()
        reference = batch['target'][0].numpy()
        psnr = 10 * np.log10(reference.max() ** 2 / np.mean((states[-1] - reference)[metric] ** 2))
        stored = float(slices(name).trainer_psnr[key])
        assert abs(psnr - stored) < 0.05, (name, key, psnr, stored)
        decodes.append(np.stack(states))
        masks.append(mask)
        print(name, key, f'last decode {psnr:.3f} dB, scorer {stored:.3f} dB; max |pixel diff| / peak '
              f'{np.abs(states[-1] - saved["output"][order.index(key)].astype(np.float32)).max() / reference.max():.2e}',
              flush=True)
    return np.stack(decodes), np.stack(masks)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    keys = chosen_keys()
    names = [arm(group, SEED) for group in GROUPS]
    results = [decode(name, keys, args.device) for name in names]
    np.savez_compressed(OUT, decode=np.stack([r[0] for r in results]).astype(np.float16),
                        mask=np.stack([r[1] for r in results]), keys=np.array(keys), arms=np.array(names))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
