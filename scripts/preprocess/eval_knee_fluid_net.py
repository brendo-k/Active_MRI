"""Score the knee fluid network (FluidNet) on the val PD/PDFS pairs, spatially and by the simulation, against a
uniform-map control that is told each volume's true fluid fraction.

Per val pair (PDFS passing the quality checks; the slices `aligned_label` keeps):
  fraction       fluid fraction of the PD body: predicted, label (the PDFS FAST fraction moved onto PD), and the
                 uniform control (the label's volume mean everywhere in the body)
  dice           soft Dice, 2 sum(p q) / (sum p + sum q), of the predicted and the uniform map against the label
  psnr_vs_label  the PD slice simulated with option B (knee fluid map, full grid, no noise, the run's ordering and dc)
                 with the predicted (uniform) map vs with the label map, PSNR inside the metric mask, median over
                 slices: how far the map's error moves the simulated image. Per slice the label is first moved by
                 the integer shift within +-SHIFT_TOLERANCE_PX that best matches the map (least L1 in the body): the
                 residual PD/PDFS misregistration is 1-2 px, and the unshifted label rewards blur (design.md)
  gate           the simulated vs the unweighted image with each map (the option B cost the map implies; shift
                 invariant, so the primary test). The uniform map's gate is reported as a reference.
Each map becomes PD's fluid signal share (knee.fluid_signal_share) before simulating.

Pass criteria (design.md, knee section; criterion 3 made shift-tolerant after run c16_s0), medians over val volumes:
  |predicted - label| fraction <= FRACTION_TOLERANCE; predicted beats uniform on dice and on psnr_vs_label by
  >= PSNR_MARGIN_DB; |gate(predicted) - gate(label)| <= GATE_TOLERANCE_DB. Also reported per field strength.

.venv/bin/python scripts/preprocess/eval_knee_fluid_net.py --net <dir>/fluid_net.pt datasets=fastmri_local_v1_flair_knee \
    'misc.resolution=[320,320]' datasets.roots.local_batch2=/export/scratch/bkadota/fastmri_raw/knee
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import _path  # noqa: F401
from build_knee_tissue_maps import knee_datasets  # noqa: E402
from build_brain_tissue_maps import REPO  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from train_knee_fluid_net import MANIFEST, load_pair, manifest_pairs  # noqa: E402

from activemri.physics import knee_tissue_maps as knee  # noqa: E402
from activemri.physics.echo_train import EchoTrainSimulator  # noqa: E402
from activemri.training.builders import build_dataloaders  # noqa: E402
from activemri.utils.image_processing import ifft_2d_img  # noqa: E402
from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402
from activemri.utils.multistep import masked_slice_metrics  # noqa: E402

FRACTION_TOLERANCE = 0.015
PSNR_MARGIN_DB = 3.0
GATE_TOLERANCE_DB = 2.0
CALIBRATION_PX = 10
SHIFT_TOLERANCE_PX = 2
MAPS = ('predicted', 'label', 'uniform')


def rss(kspace):
    return ifft_2d_img(torch.view_as_complex(kspace.contiguous())).abs().pow(2).sum(1, keepdim=True).sqrt()


def simulated_images(simulator, kspace, contrast, shares):
    """{'unweighted' or map name: RSS image [S, 1, H, W]}: `kspace` [S, C, H, W, 2] read on its whole acquired grid
    after a centre calibration, with each share map [S, H, W] as the fluid map."""
    acquired = (kspace.abs().sum(dim=(1, 4)) > 0).float().unsqueeze(1)
    calibration = torch.zeros_like(acquired)
    row, col = acquired.shape[-2] // 2, acquired.shape[-1] // 2
    half = CALIBRATION_PX // 2
    calibration[..., row - half:row + half, col - half:col + half] = 1
    calibration *= acquired
    images = {'unweighted': rss(kspace)}
    for name, share in shares.items():
        start = simulator.start(kspace, [contrast] * len(kspace), maps=share[:, None].float())
        images[name] = rss(simulator.observe(kspace, simulator.after_step(start, calibration, acquired)))
    return images


def best_shifted_label(fraction, label, body):
    """The label [S, H, W] with each slice moved by the integer shift within SHIFT_TOLERANCE_PX that matches
    `fraction` best (least L1 inside the body)."""
    candidates = knee.shifted_copies(torch.from_numpy(label)[:, None], SHIFT_TOLERANCE_PX)[:, :, 0].numpy()
    errors = (np.abs(candidates - fraction[None]) * body[None]).sum(axis=(2, 3))
    best = errors.argmin(axis=0)
    return candidates[best, np.arange(len(label))] * body


def soft_dice(p, q, body):
    p, q = p * body, q * body
    return float(2 * (p * q).sum() / max(p.sum() + q.sum(), 1e-12))


def evaluate_pair(net, simulator, dataset, pd_path, prepared_dir, pd_file, pdfs_file, device, chunk=8):
    loaded = load_pair(prepared_dir, pd_file, pdfs_file)
    if loaded is None:
        return None
    _, label, body, keep, summary = loaded
    with np.load(Path(prepared_dir) / f'{Path(pd_file).stem}.npz') as stored:
        corrected, volume = stored['n4'].astype(np.float32), stored['volume'].astype(np.float32)
    predicted = net.fraction(corrected, body, device)
    uniform = np.full_like(label, label[keep][body[keep]].mean()) * body
    fractions = {'predicted': predicted, 'label': label, 'uniform': uniform,
                 'label_for_predicted': best_shifted_label(predicted, label, body),
                 'label_for_uniform': best_shifted_label(uniform, label, body)}
    shares = {name: knee.fluid_signal_share(fraction, volume, corrected, body)[0] for name, fraction in fractions.items()}
    psnr = {key: [] for key in ('predicted_vs_label', 'uniform_vs_label', *(f'gate_{name}' for name in MAPS))}
    for start in range(0, len(keep), chunk):
        slices = keep[start:start + chunk]
        kspace = torch.stack([torch.view_as_real(dataset.slice_kspace(pd_path, int(s))[0]) for s in slices])
        images = simulated_images(simulator, kspace, 'knee-PD',
                                  {name: torch.from_numpy(share[slices]) for name, share in shares.items()})
        mask = metric_mask_from_real_kspace(kspace, ['knee'] * len(kspace))
        for name in ('predicted', 'uniform'):
            psnr[f'{name}_vs_label'] += masked_slice_metrics(images[name], images[f'label_for_{name}'],
                                                             mask)['psnr'].tolist()
        for name in MAPS:
            psnr[f'gate_{name}'] += masked_slice_metrics(images[name], images['unweighted'], mask)['psnr'].tolist()
    kept_body = body[keep]
    row = {f'{name}_fraction': float(fractions[name][keep][kept_body].mean()) for name in MAPS}
    row.update({f'dice_{name}': soft_dice(fractions[name][keep], label[keep], kept_body) for name in ('predicted', 'uniform')})
    row.update({f'psnr_{key}': float(np.median(values)) for key, values in psnr.items()})
    row.update(pdfs=pdfs_file, slices=int(len(keep)), alignment=summary)
    return row, {name: fractions[name][keep[len(keep) // 2]] for name in MAPS}, corrected[keep[len(keep) // 2]]


def verdict(rows):
    """Medians over volumes and whether each pass criterion holds."""
    median = {key: float(np.median([row[key] for row in rows])) for key in rows[0] if isinstance(rows[0][key], float)}
    error = float(np.median([abs(row['predicted_fraction'] - row['label_fraction']) for row in rows]))
    checks = {
        f'fraction error {error:.1%} <= {FRACTION_TOLERANCE:.1%}': error <= FRACTION_TOLERANCE,
        f"dice predicted {median['dice_predicted']:.2f} > uniform {median['dice_uniform']:.2f}":
            median['dice_predicted'] > median['dice_uniform'],
        f"psnr vs label predicted {median['psnr_predicted_vs_label']:.1f} >= uniform "
        f"{median['psnr_uniform_vs_label']:.1f} + {PSNR_MARGIN_DB:.0f} dB":
            median['psnr_predicted_vs_label'] >= median['psnr_uniform_vs_label'] + PSNR_MARGIN_DB,
        f"gate predicted {median['psnr_gate_predicted']:.1f} vs label {median['psnr_gate_label']:.1f} dB within "
        f"{GATE_TOLERANCE_DB:.0f} dB": abs(median['psnr_gate_predicted'] - median['psnr_gate_label']) <= GATE_TOLERANCE_DB,
    }
    return {'volumes': len(rows), 'median': median, 'median_fraction_error': error, 'checks': checks,
            'passed': all(checks.values()), 'reference': f"gate uniform {median['psnr_gate_uniform']:.1f} dB"}


def save_figure(path, examples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(len(examples), 4, figsize=(13, 3.3 * len(examples)), squeeze=False)
    for row, (name, field, maps, image) in zip(axes, examples):
        panels = (('PD (N4)', image, 'gray', None), ('label (PDFS FAST)', maps['label'], 'magma', 1),
                  ('predicted', maps['predicted'], 'magma', 1), ('predicted - label', maps['predicted'] - maps['label'], 'coolwarm', 1))
        for axis, (title, panel, cmap, limit) in zip(row, panels):
            low = -limit if cmap == 'coolwarm' else 0
            axis.imshow(panel, cmap=cmap, vmin=low if limit else None, vmax=limit)
            axis.set_title(f'{name} {field}: {title}' if title.startswith('PD') else title, fontsize=9)
            axis.axis('off')
    figure.tight_layout()
    figure.savefig(path, dpi=110)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--net', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, default=Path('/export/scratch/bkadota/seqmri_cache/knee_fluid/prepared/320x320'))
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--no-wandb', action='store_true')
    args, overrides = parser.parse_known_args()
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(8)
    with initialize_config_dir(config_dir=str(REPO / 'configs'), version_base=None):
        cfg = compose(config_name='config', overrides=[*overrides, 'datasets.num_workers=0', 'echo_train.enabled=false'])
    echo = {**OmegaConf.to_container(cfg.echo_train), 'enabled': True, 'noise_scale': None, 'tissue_model': 'segmented',
            'brain_segmentation': 'intensity', 'knee_segmentation': 'fluid'}
    simulator = EchoTrainSimulator.from_config(echo)
    config = json.loads(args.net.with_suffix('.json').read_text())
    net = knee.FluidNet(**config['net'])
    net.load_state_dict(torch.load(args.net, map_location='cpu'))
    net.to(device)
    val = knee_datasets(build_dataloaders(cfg)[1].dataset)
    paths = {fname.name: (dataset, fname) for dataset in val for fname, _ in dataset.examples}
    field = {row['file']: row['field'] for row in csv.DictReader(open(MANIFEST))}
    rows, examples = {}, []
    for pd_file, pdfs_file in manifest_pairs().get('val', []):
        if pd_file not in paths:
            print(f'skip {pd_file}: not in the val loader')
            continue
        dataset, pd_path = paths[pd_file]
        result = evaluate_pair(net, simulator, dataset, pd_path, args.prepared, pd_file, pdfs_file, device)
        if result is None:
            print(f'skip {pd_file}: not prepared, slice counts differ, or its PDFS fails the quality checks')
            continue
        row, maps, image = result
        rows[pd_file] = {**row, 'field': field[pd_file]}
        examples.append((pd_file, field[pd_file], maps, image))
        print(f"{pd_file} {field[pd_file]}: fraction predicted {row['predicted_fraction']:.1%} label "
              f"{row['label_fraction']:.1%}; dice {row['dice_predicted']:.2f} (uniform {row['dice_uniform']:.2f}); "
              f"psnr vs label {row['psnr_predicted_vs_label']:.1f} (uniform {row['psnr_uniform_vs_label']:.1f}) dB; "
              f"gate predicted {row['psnr_gate_predicted']:.1f} label {row['psnr_gate_label']:.1f} dB", flush=True)
    result = {'net': str(args.net), 'volumes': rows, 'all': verdict(list(rows.values()))}
    for strength in sorted({row['field'] for row in rows.values()}):
        result[strength] = verdict([row for row in rows.values() if row['field'] == strength])
    for group in ['all', *sorted({row['field'] for row in rows.values()})]:
        print(f"{group} ({result[group]['volumes']} volumes): {'PASS' if result[group]['passed'] else 'FAIL'}")
        for check, ok in result[group]['checks'].items():
            print(f"  {'ok  ' if ok else 'FAIL'} {check}")
        print(f"  (reference: {result[group]['reference']})")
    out = args.net.with_suffix('.eval.json')
    out.write_text(json.dumps(result, indent=1))
    save_figure(args.net.with_suffix('.eval.png'), examples)
    print('wrote', out, 'and', args.net.with_suffix('.eval.png'))
    if not args.no_wandb:
        import wandb
        run = wandb.init(project='SeqMRI', name=f'knee_fluid_net_eval_{args.net.parent.name}', job_type='eval',
                         group='echo_train_sim', config={'net': str(args.net), **config})
        run.summary.update({f'{group}/{key}': value for group in result if group not in ('net', 'volumes')
                            for key, value in result[group]['median'].items()})
        run.summary.update({f'{group}/passed': result[group]['passed'] for group in result if group not in ('net', 'volumes')})
        columns = ['volume', *next(iter(rows.values())).keys()]
        run.log({'val_volumes': wandb.Table(columns=columns, data=[[name, *(json.dumps(v) if isinstance(v, dict) else v
                                                                            for v in row.values())]
                                                                    for name, row in rows.items()]),
                 'val_maps': wandb.Image(str(args.net.with_suffix('.eval.png')))})
        run.finish()


if __name__ == '__main__':
    main()
