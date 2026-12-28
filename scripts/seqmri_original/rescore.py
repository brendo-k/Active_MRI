"""Score the authors' trained weights and our port's with our scorer, on the same slices and the same mask-draw seeds.

    python scripts/seqmri_original/rescore.py --port <port checkout> --data-root <esc> --out <rescore.npz> \
        --authors <run>/best_model.pt --ours <run>/best_model.pt

--port is the port's code at 32523e2 (`git archive 32523e2 activemri scripts/seqmri_paper ... | tar -x -C <dir>`), used
unchanged: its model class holds both sets of weights, and its rollout and paper_metrics score them. The first draw seed
is the one behind the stored 94.53, so the port's first row must reproduce that file.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

DRAW_SEEDS = (1234, 1235, 1236)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=Path, required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--authors', type=Path, required=True)
    p.add_argument('--ours', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.port / 'scripts' / 'seqmri_paper'))
    import evaluate as ev

    states = {name: torch.load(path, map_location='cpu', weights_only=False)
              for name, path in (('authors', args.authors), ('ours', args.ours))}
    weights = {name: {k.replace('samplers.0.gen_mask', 'gen_mask'): v for k, v in s['model'].items()}
               for name, s in states.items()}
    ds = ev.dataset(argparse.Namespace(data_root=args.data_root, split='test'), 0.0)
    slices = [ds[i][:2] for i in range(len(ds))]
    stored = np.load(args.port / 'reports/multistep_adaptivity__seqmri_paper_replication/results/L_s42_up__test_upright.npz',
                     allow_pickle=True)
    picks = stored['example_index']
    out = {'files': np.array([ds.meta(i)[0] for i in range(len(ds))]),
           'slices': np.array([ds.meta(i)[1] for i in range(len(ds))]), 'draw_seeds': np.array(DRAW_SEEDS),
           'example_index': picks, 'example_target': np.stack([slices[i][1][0].numpy() for i in picks])}
    for name, state in weights.items():
        model = ev.LOUPE()
        model.load_state_dict(state)
        model = model.cuda().eval()
        prob = ev.rescale_prob_map(model.prob_map().detach(), model.sparsity)[0, :, :, 0].cpu().numpy()
        out[f'{name}_prob'], out[f'{name}_epoch'] = ev.centred(prob), states[name]['epoch'] + 1
        metrics = np.zeros((len(DRAW_SEEDS), len(ds), 4))
        examples = []
        for d, seed in enumerate(DRAW_SEEDS):
            torch.manual_seed(seed)
            for i, (kspace, target) in enumerate(slices):
                recon, masks, _ = ev.rollout(model, kspace[None].cuda())
                r = recon.cpu().numpy()
                metrics[d, i] = (*ev.paper_metrics(target[0].numpy(), r), float(masks[-1].mean()))
                if d == 0 and i in picks:
                    examples.append((i, r, ev.centred(masks[-1].cpu().numpy())))
            print(name, 'draw seed', seed, 'SSIM x100', 100 * metrics[d, :, 0].mean(), 'PSNR dB', metrics[d, :, 1].mean(),
                  'NMSE', metrics[d, :, 2].mean(), 'sampled fraction', metrics[d, :, 3].mean(), flush=True)
        examples = {i: (r, m) for i, r, m in examples}
        out[f'{name}_example_recon'] = np.stack([examples[i][0] for i in picks])
        out[f'{name}_example_mask'] = np.stack([examples[i][1] for i in picks])
        for m, metric in enumerate(('ssim', 'psnr', 'nmse', 'fraction')):
            out[f'{name}_{metric}'] = metrics[:, :, m]
    print('largest per-slice SSIM difference from the stored port scores',
          np.abs(out['ours_ssim'][0] - stored['ssim']).max())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)


if __name__ == '__main__':
    main()
