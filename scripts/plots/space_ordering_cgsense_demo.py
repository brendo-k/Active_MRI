"""Echo ordering vs contrast and blur: a fastMRI brain slice re-acquired with a variable-flip-angle SPACE train, then
reconstructed with CG-SENSE from a fully sampled grid and from an R=4 variable-density Poisson-disc mask.

Tissue model (design option B, demo grade):
- FSL BET (-f 0.3) on the volume's RSS images gives the brain; FSL FAST (T2 mode, 3 classes) splits it into partial-volume maps,
  ranked by mean intensity on this T2-weighted volume as CSF > GM > WM. Head tissue outside the brain (scalp, muscle,
  fat) is one extra class with muscle relaxation times. Background outside the head is zeroed.
- Each class's coil images are divided by the weighting the fastMRI TSE gave it (exp(-TE/T2) (1 - exp(-TR/T1)), TE
  and TR from the header) to approximate proton density, then re-acquired with that class's own steady-state EPG echo
  amplitudes. No noise is added beyond what the source image holds.

Train: ETL 128, ESP 5 ms, prescribed-signal flips (reference T1/T2 1000/100 ms, flips <= 180 deg), TR from --tr.
Orderings: centre-out from echo 1, centre-out around echo 40 (TE 200 ms), linear in ky (centre near echo 64).
Each recon is scored against the ideal image at its own centre TE: every location read at that one echo, no blur.
CG-SENSE: ESPIRiT maps (BART, brain preset) from the ideal TE 200 ms k-space, Tikhonov lambda 0.01 on data scaled to
unit image maximum, 50 iterations (lambda 0.01-0.03 converged at ~33-34 dB on the unmodified slice at R=4; without it CG
semi-converges, 32 dB at 10 iterations down to 25 dB at 100).

    .venv/bin/python scripts/plots/space_ordering_cgsense_demo.py [--tr 1.0] [--out PATH] [--fsl-dir DIR]
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _path  # noqa: E402,F401
from activemri.physics.echo_train import (GREY_MATTER, MUSCLE, WHITE_MATTER, Tissue, echo_index,  # noqa: E402
                                          linear_echo_index, multi_tissue_kspace)
from activemri.physics.epg import fse_echoes  # noqa: E402
from activemri.physics.vfa_design import (highest_feasible_plateau, plateau_target, prescribe_flips,  # noqa: E402
                                          steady_state_initial_mz)
from activemri.reconstructors.CG_Sense import conjugate_gradient_sense  # noqa: E402
from activemri.samplers.poisson import poisson_mask  # noqa: E402
from activemri.utils.bart_ecalib import PRESETS, ecalib_sense_maps  # noqa: E402
from activemri.utils.image_processing import fft_2d_img, ifft_2d_img  # noqa: E402

SOURCE = Path('/export/scratch/bkadota/fastmri_raw/brain/multicoil_val/file_brain_AXT2_209_6000992.h5')
FSL_DIR = Path('/export/scratch/bkadota/envs/fsl')
SEGMENTATION_CACHE = Path('/export/scratch/bkadota/echo_train_sim/fsl')
# BET's default -f 0.5 clipped bright peripheral CSF on this slice, which then got muscle relaxation times (9-20x too
# bright after re-weighting); 0.3 keeps it in the brain.
BET_FRACTION = 0.3
SIZE = 320
ECHO_TRAIN_LENGTH, ECHO_SPACING_S = 128, 5e-3
REFERENCE_T1_S, REFERENCE_T2_S, MAX_FLIP_DEG = 1.0, 0.100, 180.0
ACCELERATION, CALIBRATION = 4, 24
CG_ITERATIONS, CG_LAMBDA = 50, 0.01
CSF = Tissue(t1_s=4.300, t2_s=2.000)
TISSUES = {'WM': WHITE_MATTER, 'GM': GREY_MATTER, 'CSF': CSF, 'Extra-cerebral': MUSCLE}
BRAIN_CLASSES = ('WM', 'GM', 'CSF')
TISSUE_COLOURS = {'WM': '#eb6834', 'GM': '#2a78d6', 'CSF': '#1baf7a', 'Extra-cerebral': '#52514e'}
ERROR_GAIN = 5


def header_value(header, path):
    """Text of the first element reached by the nested tags in `path` of an ISMRMRD header."""
    pattern = ''.join(f'<{tag}>.*?' for tag in path[:-1]) + f'<{path[-1]}>([^<]*)</{path[-1]}>'
    return float(re.search(pattern, header, re.S).group(1))


def crop(images):
    rows, columns = images.shape[-2:]
    return images[..., (rows - SIZE) // 2:(rows + SIZE) // 2, (columns - SIZE) // 2:(columns + SIZE) // 2]


def load_volume(path):
    """(middle-slice coil images [C, H, W] complex64, RSS volume [S, H, W], TE s, TR s, voxel size mm (row, col, slice))."""
    with h5py.File(path) as f:
        kspace = torch.from_numpy(f['kspace'][()])
        header = f['ismrmrd_header'][()].decode()
    images = crop(ifft_2d_img(kspace))
    rss = images.abs().pow(2).sum(1).sqrt().numpy()
    encoded_rows, encoded_columns = kspace.shape[-2:]
    voxel_mm = (header_value(header, ('encodedSpace', 'fieldOfView_mm', 'x')) / encoded_rows,
                header_value(header, ('encodedSpace', 'fieldOfView_mm', 'y')) / encoded_columns,
                header_value(header, ('encodedSpace', 'fieldOfView_mm', 'z')))
    te_s, tr_s = (header_value(header, (tag,)) / 1e3 for tag in ('TE', 'TR'))
    return images[images.shape[0] // 2].to(torch.complex64), rss, te_s, tr_s, voxel_mm


def run_fsl(command, fsl_dir):
    environment = dict(os.environ, FSLDIR=str(fsl_dir), FSLOUTPUTTYPE='NIFTI_GZ',
                       PATH=f'{fsl_dir / "bin"}:{os.environ["PATH"]}')
    subprocess.run(command, check=True, env=environment, capture_output=True)


def fsl_segment(rss, voxel_mm, workdir, fsl_dir):
    """(brain mask [S, H, W] bool, partial-volume maps {'WM','GM','CSF'}: [S, H, W]) from FSL BET + FAST, cached."""
    workdir.mkdir(parents=True, exist_ok=True)
    pve_paths = [workdir / f'seg_pve_{k}.nii.gz' for k in range(3)]
    if not all(p.exists() for p in pve_paths):
        volume = nib.Nifti1Image((rss / rss.max()).transpose(1, 2, 0).astype(np.float32), np.diag([*voxel_mm, 1.0]))
        nib.save(volume, workdir / 'rss.nii.gz')
        run_fsl(['bet', str(workdir / 'rss'), str(workdir / 'brain'), '-m', '-R', '-f', str(BET_FRACTION)], fsl_dir)
        run_fsl(['fast', '-t', '2', '-n', '3', '-o', str(workdir / 'seg'), str(workdir / 'brain')], fsl_dir)
    load = lambda p: nib.load(p).get_fdata().transpose(2, 0, 1)  # noqa: E731
    brain = load(workdir / 'brain_mask.nii.gz') > 0
    pves = [load(p) for p in pve_paths]
    brightness = [rss[(pve > 0.9) & brain].mean() for pve in pves]
    wm, gm, csf = (pves[k] for k in np.argsort(brightness))
    return brain, {'WM': wm, 'GM': gm, 'CSF': csf}


def head_mask(rss):
    smooth = ndimage.gaussian_filter(rss, 2)
    mask = ndimage.binary_fill_holes(smooth > 0.08 * smooth.max())
    return ndimage.binary_dilation(mask, iterations=2)


def design_train():
    plateau = highest_feasible_plateau(ECHO_TRAIN_LENGTH, ECHO_SPACING_S, REFERENCE_T1_S, REFERENCE_T2_S, MAX_FLIP_DEG)
    flips_deg, _ = prescribe_flips(plateau_target(ECHO_TRAIN_LENGTH, plateau), ECHO_SPACING_S, REFERENCE_T1_S,
                                   REFERENCE_T2_S, MAX_FLIP_DEG)
    return torch.deg2rad(flips_deg)


def steady_state_echoes(flips, tissue, repetition_time_s):
    start_mz = steady_state_initial_mz(flips, ECHO_SPACING_S, repetition_time_s, tissue.t1_s, tissue.t2_s)
    return fse_echoes(flips, ECHO_SPACING_S, tissue.t1_s, tissue.t2_s, initial_mz=start_mz).real


def cg_sense(kspace, maps, mask):
    """CG-SENSE image [H, W]: Tikhonov on data scaled to unit image maximum, so lambda means the same for every input."""
    scale = ifft_2d_img(kspace * mask).abs().pow(2).sum(0).sqrt().max() / mask.mean()
    image = conjugate_gradient_sense((kspace / scale)[None] * mask, maps[None], mask[None, None], num_iters=CG_ITERATIONS,
                                     lamda=CG_LAMBDA)[0]
    return image * scale


def masked_psnr(image, reference, mask):
    error = (image - reference)[mask]
    return 10 * np.log10(reference[mask].max() ** 2 / np.mean(error ** 2))


def tissue_ratios(image, memberships):
    """(CSF/WM, GM/WM) mean magnitude over confidently labelled (pve > 0.9), eroded tissue pixels."""
    means = {name: image[ndimage.binary_erosion(memberships[name] > 0.9, iterations=1)].mean() for name in BRAIN_CLASSES}
    return means['CSF'] / means['WM'], means['GM'] / means['WM']


def radiological(image):
    """`image` [H, W] flipped top to bottom, so the slice displays anterior up."""
    return np.flipud(image)


def show(axis, image, title, vmax=None, cmap='gray'):
    """An image-domain panel, displayed anterior up."""
    axis.imshow(radiological(image), cmap=cmap, vmin=0, vmax=vmax if vmax is not None else np.quantile(image, 0.995))
    axis.set_title(title, fontsize=9)
    axis.set_xticks([])
    axis.set_yticks([])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--tr', type=float, default=1.0, help='SPACE repetition time in seconds')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--fsl-dir', type=Path, default=FSL_DIR)
    args = parser.parse_args()
    out = args.out or Path(f'docs/experiments/echo_train_sim/space_ordering_cgsense_tr{args.tr:g}s.png')

    coil_images, rss_volume, source_te_s, source_tr_s, voxel_mm = load_volume(SOURCE)
    middle = rss_volume.shape[0] // 2
    brain_volume, pve_volume = fsl_segment(rss_volume, voxel_mm, SEGMENTATION_CACHE / f'{SOURCE.stem}_bet{BET_FRACTION:g}', args.fsl_dir)
    source_rss, brain = rss_volume[middle], brain_volume[middle]
    head = head_mask(source_rss) | brain
    memberships = {name: pve_volume[name][middle] * brain for name in BRAIN_CLASSES}
    memberships['Extra-cerebral'] = head & ~brain
    memberships['Extra-cerebral'] = memberships['Extra-cerebral'].astype(float)
    print(f'voxel {voxel_mm[0]:.2f} x {voxel_mm[1]:.2f} x {voxel_mm[2]:.1f} mm; brain {brain.mean():.1%} of the slice; '
          + ', '.join(f'{n} {memberships[n][brain].mean():.1%}' for n in BRAIN_CLASSES))

    source_weighting = {name: np.exp(-source_te_s / t.t2_s) * (1 - np.exp(-source_tr_s / t.t1_s)) for name, t in TISSUES.items()}
    tissue_coil_images = torch.stack([torch.from_numpy(memberships[name]).to(torch.complex64) * coil_images / source_weighting[name]
                                      for name in TISSUES])
    tissue_coil_images = tissue_coil_images / tissue_coil_images.sum(0).abs().max()

    flips = design_train()
    signals = torch.stack([steady_state_echoes(flips, t, args.tr) for t in TISSUES.values()])

    full = torch.ones(1, 1, SIZE, SIZE)
    undersampled = poisson_mask((SIZE, SIZE), ACCELERATION, CALIBRATION)[None, None]
    print(f'R={ACCELERATION} Poisson-disc mask keeps {int(undersampled.sum())} of {SIZE * SIZE} '
          f'({SIZE * SIZE / undersampled.sum():.2f}x): {int(undersampled.sum()) // ECHO_TRAIN_LENGTH} trains of {ECHO_TRAIN_LENGTH}')
    orderings = {
        'Centre-out from echo 1': lambda m: echo_index(m, ECHO_TRAIN_LENGTH, 0)[0, 0],
        'Centre-out around echo 40': lambda m: echo_index(m, ECHO_TRAIN_LENGTH, 39)[0, 0],
        'Linear in ky': lambda m: linear_echo_index(m, ECHO_TRAIN_LENGTH)[0, 0],
    }

    ideal_te200 = multi_tissue_kspace(tissue_coil_images, signals, torch.full((SIZE, SIZE), 39))
    maps, _ = ecalib_sense_maps(ideal_te200, **PRESETS['brain'])
    maps = maps.to(torch.complex64)

    figure, axes = plt.subplots(len(orderings) + 1, 5, figsize=(17, 3.6 * (len(orderings) + 1)))
    show(axes[0, 0], source_rss, f'fastMRI source (TSE TE {source_te_s * 1e3:.0f} ms, TR {source_tr_s:.2f} s)\nred: BET brain')
    axes[0, 0].contour(radiological(brain), levels=[0.5], colors='#e34948', linewidths=0.8)
    for axis, name in zip(axes[0, 1:4], BRAIN_CLASSES):
        show(axis, memberships[name], f'FAST {name} (T1/T2 {TISSUES[name].t1_s * 1e3:.0f}/{TISSUES[name].t2_s * 1e3:.0f} ms)', vmax=1)
    echo_numbers = np.arange(1, ECHO_TRAIN_LENGTH + 1)
    for name, signal in zip(TISSUES, signals):
        axes[0, 4].plot(echo_numbers, signal, color=TISSUE_COLOURS[name], linewidth=2 if name in BRAIN_CLASSES else 1.2, label=name)
    axes[0, 4].set_title(f'Steady-state echo amplitudes, TR {args.tr:g} s\ndotted: centre echo of each ordering', fontsize=9)
    axes[0, 4].set_xlabel('Position in echo train', fontsize=9)
    axes[0, 4].legend(frameon=False, fontsize=8)
    for side in ('top', 'right'):
        axes[0, 4].spines[side].set_visible(False)

    for row, (label, ordering) in enumerate(orderings.items(), start=1):
        centre_echo = int(ordering(full)[SIZE // 2, SIZE // 2])
        axes[0, 4].axvline(centre_echo + 1, color='#52514e', linewidth=1, linestyle=':')
        reference = cg_sense(multi_tissue_kspace(tissue_coil_images, signals, torch.full((SIZE, SIZE), centre_echo)),
                             maps, full[0, 0]).abs().numpy()
        full_grid = cg_sense(multi_tissue_kspace(tissue_coil_images, signals, ordering(full)), maps, full[0, 0]).abs().numpy()
        echoes = ordering(undersampled)
        recon = cg_sense(multi_tissue_kspace(tissue_coil_images, signals, echoes), maps, undersampled[0, 0]).abs().numpy()

        echo_map = np.where(undersampled[0, 0].numpy() > 0, echoes.numpy() + 1, np.nan)
        axes[row, 0].imshow(echo_map, cmap='viridis', vmin=1, vmax=ECHO_TRAIN_LENGTH, interpolation='nearest')
        axes[row, 0].set_title(f'{label}: echo per sample (R={ACCELERATION})', fontsize=9)
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])
        axes[row, 0].set_ylabel(f'centre echo {centre_echo + 1}, TE {(centre_echo + 1) * ECHO_SPACING_S * 1e3:.0f} ms')
        vmax = np.quantile(reference[head], 0.995)
        for axis, image, title in ((axes[row, 1], reference, 'Ideal at centre TE (no blur)'),
                                   (axes[row, 2], full_grid, 'Full grid, this ordering'),
                                   (axes[row, 3], recon, f'R={ACCELERATION} CG-SENSE, this ordering')):
            csf_wm, gm_wm = tissue_ratios(image, memberships)
            psnr = '' if image is reference else f', {masked_psnr(image, reference, head):.1f} dB'
            show(axis, image, f'{title}\nCSF/WM {csf_wm:.2f}, GM/WM {gm_wm:.2f}{psnr}', vmax=vmax)
            print(f'{label} | {title}: CSF/WM {csf_wm:.2f}, GM/WM {gm_wm:.2f}{psnr}')
        show(axes[row, 4], np.abs(recon - reference) * head, f'|R={ACCELERATION} - ideal| x{ERROR_GAIN}',
             vmax=vmax / ERROR_GAIN, cmap='magma')

    figure.suptitle(f'SPACE echo ordering: ETL {ECHO_TRAIN_LENGTH}, ESP {ECHO_SPACING_S * 1e3:.0f} ms, TR {args.tr:g} s, '
                    f'VFA flips {float(np.rad2deg(flips.min())):.0f}-{float(np.rad2deg(flips.max())):.0f} deg; '
                    f'{SOURCE.stem}, middle slice', fontsize=11, x=0.01, ha='left')
    figure.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=100)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
