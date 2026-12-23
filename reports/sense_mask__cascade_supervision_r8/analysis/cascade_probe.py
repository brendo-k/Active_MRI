"""Image quality after every cascade: did the per-cascade loss take effect, and where does each network store content?

Per val slice (all local v1 val volumes, clean data, the evaluation mask of the run's own forward), plain cascade loop:
after cascade c (c = 0 is the zero-filled input), the coil k-space state is decoded with the network's own output step
(maps -> SENSE combine -> coil RSS on the acquired extent, as the output and the training loss decode it) and scored:
  T_psnr / K_psnr   PSNR (dB, peak = slice target max) inside the trainer metric mask / the kept region (metric mask
                    inside the outline support of reports/sense_mask__outline_support_r8, its scores/supports.npz)
  K_gain            mean decode / mean target inside the kept region (brightness; 1 = right)
  T_psnr_fit        T_psnr after a least-squares scalar gain fit inside the metric mask (structure only)
and the coil-image energy of the state in two regions no loss scores:
  out_share         energy outside the outline support / all coil-image energy
  out_vs_input      that energy / the zero-filled input's energy there
  rim_share         energy inside the outline support but outside the metric mask (the unscored rim a zeroed-maps network
                    can still write to) / all coil-image energy
  rim_vs_input      that energy / the zero-filled input's energy there
Gate: the decode of the last cascade equals the forward's output (max |PSNR difference| per slice, dB, in the json).

    python reports/sense_mask__cascade_supervision_r8/analysis/cascade_probe.py --device cuda:0 --arms null_cascade_s42
"""
import argparse
import json
import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import ARMS, REPO, REUSED, RESULTS, run_dir  # noqa: E402
from activemri.reconstructors.VarNet import FFT_AXES, VarNetBlock, uncenter  # noqa: E402
from activemri.training.builders import build_dataloaders  # noqa: E402
from activemri.training.trainer import build_model  # noqa: E402
from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402

SUPPORTS = REUSED['outline_region'][0] / 'scores' / 'supports.npz'
OUT = RESULTS / 'cascade_probe'


def load_model(name, device):
    checkpoint = torch.load(run_dir(name) / 'last_model.pt', map_location='cpu', weights_only=False)
    options = checkpoint['options']
    if checkpoint['epoch'] + 1 != options.num_epochs:
        raise SystemExit(f'{name} stopped at epoch {checkpoint["epoch"] + 1} of {options.num_epochs}')
    model = build_model(options).to(device)
    model.load_state_dict(checkpoint['model'])
    return model.eval()


def val_loader(name, num_workers):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(run_dir(name) / '.hydra' / 'config.yaml')
    cfg.datasets.val_limit_volumes = 1.0
    cfg.datasets.num_workers = num_workers
    return build_dataloaders(cfg)[1]


def scores(output, target, region, peak):
    weights = region.float()
    n = weights.sum(dim=(1, 2, 3)).clamp(min=1)
    mse = ((output - target).pow(2) * weights).sum(dim=(1, 2, 3)) / n
    gain = (output * weights).sum(dim=(1, 2, 3)) / (target * weights).sum(dim=(1, 2, 3))
    return 10 * torch.log10(peak ** 2 / mse.clamp(min=1e-20)), gain


def fitted_psnr(output, target, region, peak):
    weights = region.float()
    scale = (output * target * weights).sum(dim=(1, 2, 3)) / (output.pow(2) * weights).sum(dim=(1, 2, 3)).clamp(min=1e-20)
    return scores(scale.view(-1, 1, 1, 1) * output, target, region, peak)[0]


def cascade_states(model, full, kspace, mask, maps, support, rim):
    varnet = model.reconstructor
    ref, maps_u, mask_u, support_u = uncenter(mask * kspace), uncenter(maps), uncenter(mask), uncenter(support.float())
    rim_u = uncenter(rim.float())
    extent = model._kspace_extent(full)
    k = ref.clone()
    for index in range(len(varnet.cascades) + 1):
        if index > 0:
            k = varnet.cascades[index - 1](k, ref, mask_u, maps_u)
        energy = torch.fft.ifft2(k, dim=FFT_AXES, norm='ortho').abs().pow(2).sum(dim=1, keepdim=True)
        outside = (energy * (1 - support_u)).sum(dim=(1, 2, 3))
        in_rim = (energy * rim_u).sum(dim=(1, 2, 3))
        yield (index, model._coil_rss(VarNetBlock.sens_reduce(k, maps_u), maps, extent), outside, in_rim,
               energy.sum(dim=(1, 2, 3)))


@torch.no_grad()
def probe(name, device, num_workers, max_batches):
    model = load_model(name, device)
    data = np.load(SUPPORTS)
    index = dict(zip(data['keys'], range(len(data['keys']))))
    outlines = torch.from_numpy(data['outline']).to(device)
    rows, gate = [], {'arm': name, 'final_vs_forward_max_abs_db': 0.0}
    for batch_index, batch in enumerate(val_loader(name, num_workers)):
        if max_batches is not None and batch_index >= max_batches:
            break
        keys = [f'{f}:{int(s)}' for f, s in zip(batch['fname'], batch['slice_id'])]
        full = batch['kspace'].to(device)
        kspace = torch.view_as_complex(full.contiguous())
        target = batch['target'].to(device).unsqueeze(1)
        support = outlines[[index[key] for key in keys]].unsqueeze(1).bool()
        trainer = metric_mask_from_real_kspace(full, list(batch['anatomy'])).bool()
        regions = {'T': trainer, 'K': trainer & support}
        peak = target.amax(dim=(1, 2, 3))
        maps, _ = model.sense_maps_for(full)
        pred = model(target[:, 0], full, sense_maps=maps)
        forward_psnr, _ = scores(pred['output'], target, trainer, peak)
        input_outside = input_rim = None
        for cascade, output, outside, in_rim, total in cascade_states(model, full, kspace, pred['mask'].float(), maps,
                                                                      support, support & ~trainer):
            if input_outside is None:
                input_outside, input_rim = outside, in_rim
            stats = {region: scores(output, target, mask, peak) for region, mask in regions.items()}
            fitted = fitted_psnr(output, target, trainer, peak)
            if cascade == len(model.reconstructor.cascades):
                gate['final_vs_forward_max_abs_db'] = max(gate['final_vs_forward_max_abs_db'],
                                                          float((stats['T'][0] - forward_psnr).abs().max()))
            for i, key in enumerate(keys):
                rows.append({'key': key, 'protocol': batch['condition'][i], 'arm': name, 'cascade': cascade,
                             'T_psnr': float(stats['T'][0][i]), 'K_psnr': float(stats['K'][0][i]),
                             'K_gain': float(stats['K'][1][i]), 'T_psnr_fit': float(fitted[i]),
                             'out_share': float(outside[i] / total[i]),
                             'out_vs_input': float(outside[i] / input_outside[i].clamp(min=1e-20)),
                             'rim_share': float(in_rim[i] / total[i]),
                             'rim_vs_input': float(in_rim[i] / input_rim[i].clamp(min=1e-20))})
    suffix = '' if max_batches is None else '_smoke'
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{name}{suffix}.json').write_text(json.dumps(rows))
    (OUT / f'{name}_gate{suffix}.json').write_text(json.dumps(gate, indent=1) + '\n')
    print('done', name, len(rows), json.dumps(gate), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--arms', nargs='+', default=list(ARMS), choices=ARMS)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--max-batches', type=int)
    args = parser.parse_args()
    import activemri
    if not str(activemri.__file__).startswith(str(REPO)):
        raise SystemExit(f'activemri comes from {activemri.__file__}, not this checkout {REPO}')
    torch.backends.cudnn.benchmark = False
    for name in args.arms:
        probe(name, args.device, args.num_workers, args.max_batches)


if __name__ == '__main__':
    main()
