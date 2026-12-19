"""What each support is worth to a plain CG-SENSE solve (no network): the conditioning a support buys, net of the tissue
it cuts. All val slices, seed 42 null_region sensitivity maps and evaluation mask, lambda 0, CG from zero, K = 3 and 5.
The output is the model's own coil-combined RSS of x S_c on the acquired extent; scored like the parked scorer (peak =
the slice's target max):
  trainer  PSNR in the metric mask
  core     PSNR in the metric mask inside the 0.1 support (contained in every support here but the metric mask itself)
gain = PSNR with the maps zeroed outside the support minus PSNR with the full maps (dB). Supports: the 0.1 threshold
(current), the outline (frozen rule), the tight outline (f0.1 close8 dil4) and the metric mask itself (an oracle: it
needs the fully sampled data).

    python reports/sense_mask__outline_support_r8/analysis/cg_screen.py --device cuda:0
"""
import argparse
import os
import sys

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import CONTROL_EXP_DIR, PARKED_ANALYSIS, RESULTS, arm, slices, val_loader  # noqa: E402
from rules import calibration_rss, outline, threshold, trainer_psnr  # noqa: E402

sys.path.insert(0, str(PARKED_ANALYSIS))
import score as parked_score  # noqa: E402

from activemri.reconstructors.VarNet import FFT_AXES, center, uncenter  # noqa: E402
from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402

ITERS = (3, 5)
SUPPORT_NAMES = ('full', 'current', 'outline', 'tight', 'metric mask (oracle)')


def solve(kspace_u, maps_u, mask_u):
    def expand(x):
        return torch.fft.fft2(x * maps_u, dim=FFT_AXES, norm='ortho')

    def reduce(k):
        return (torch.fft.ifft2(k, dim=FFT_AXES, norm='ortho') * maps_u.conj()).sum(dim=1, keepdim=True)

    def dot(a, b):
        return (a.conj() * b).real.sum(dim=(1, 2, 3), keepdim=True)

    b = reduce(mask_u * kspace_u)
    x, r = torch.zeros_like(b), b
    p, rr = r, dot(r, r)
    out = {}
    for step in range(1, max(ITERS) + 1):
        ap = reduce(mask_u * expand(p))
        alpha = rr / dot(p, ap).clamp(min=1e-30)
        x = x + alpha * p
        r = r - alpha * ap
        rr_next = dot(r, r)
        p = r + rr_next / rr.clamp(min=1e-30) * p
        rr = rr_next
        if step in ITERS:
            out[step] = center(x)
    return out


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    args = parser.parse_args()
    device = args.device
    torch.backends.cudnn.benchmark = False
    parked_score.EXP_DIR = CONTROL_EXP_DIR
    model = parked_score.load_model(arm('null', 42), device)[0]
    condition = slices(arm('null', 42)).condition
    rows = []
    for batch in val_loader(arm('null', 42), args.num_workers):
        full_kspace, target = batch['kspace'].to(device), batch['target'].to(device).unsqueeze(1).float()
        kspace = torch.view_as_complex(full_kspace.contiguous())
        trainer = metric_mask_from_real_kspace(full_kspace, list(batch['anatomy'])).bool()
        r = calibration_rss(kspace)
        core = trainer & threshold(r, 0.1)
        maps, _ = model.sense_maps_for(full_kspace)
        mask = model.propose_mask(full_kspace)['mask']
        extent = model._kspace_extent(full_kspace)
        supports = dict(zip(SUPPORT_NAMES, (torch.ones_like(trainer), threshold(r, 0.1), outline(r, 0.05, 8, 4),
                                            outline(r, 0.1, 8, 4), trainer)))
        stats = {}
        for name, support in supports.items():
            map_set = maps * support.float()
            for k, image in solve(uncenter(kspace), uncenter(map_set), uncenter(mask)).items():
                output = model._coil_rss(image, map_set, extent)
                stats[(name, k, 'trainer')] = trainer_psnr(output, target, trainer)
                stats[(name, k, 'core')] = trainer_psnr(output, target, core)
        for i in range(len(target)):
            key = f'{batch["fname"][i]}:{int(batch["slice_id"][i])}'
            for name in supports:
                for k in ITERS:
                    rows.append({'key': key, 'condition': condition[key], 'support': name, 'K': k,
                                 'trainer_psnr': float(stats[(name, k, 'trainer')][i]),
                                 'core_psnr': float(stats[(name, k, 'core')][i])})
    frame = pd.DataFrame(rows)
    full = frame[frame.support == 'full'].set_index(['key', 'K'])[['trainer_psnr', 'core_psnr']]
    frame = frame.join(full, on=['key', 'K'], rsuffix='_full')
    frame['trainer_gain'] = frame.trainer_psnr - frame.trainer_psnr_full
    frame['core_gain'] = frame.core_psnr - frame.core_psnr_full
    summary = frame.groupby(['condition', 'K', 'support'])[['trainer_psnr', 'trainer_gain', 'core_gain']].mean()
    summary.reset_index().to_csv(RESULTS / 'cg_screen.csv', index=False)
    print(summary.round(3).to_string())


if __name__ == '__main__':
    main()
