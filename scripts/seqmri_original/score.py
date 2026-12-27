"""Run the original SeqMRI tester (cf503ae NonRLTester) and keep its per-slice metrics.

    cd <original checkout> && PYTHONPATH=. python <this file> --run <exp dir> --data <datasets/knee> --out <file.npz>

Uses their model, loader and metric functions unchanged; it only records each value their Metrics object receives.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np

import activemri.baselines.non_rl as non_rl
import activemri.envs.loupe_envs as loupe_envs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    options = argparse.Namespace(data_path=args.data, resolution=[128, 128], noise_type='gaussian', noise_level=0,
                                 random_rotate=False, batch_size=1, test_visual_frequency=10 ** 9,
                                 visualization_dir=args.run / 'visualizations_test')
    rows = []
    push = non_rl.Metrics.push

    def recording_push(self, target, recons):
        rows.append([float(f(target, recons)) for f in (non_rl.METRIC_FUNCS['SSIM'], non_rl.METRIC_FUNCS['PSNR'])])
        push(self, target, recons)

    non_rl.Metrics.push = recording_push
    env = loupe_envs.LOUPERealKspaceEnv(options)
    tester = non_rl.NonRLTester(env, args.run, options, None)
    examples = tester.dev_loader.dataset.examples
    _, sparsity, metrics = tester.evaluate()
    rows = np.array(rows)
    assert len(rows) == len(examples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, files=np.array([f.stem for f, _ in examples]),
                        slices=np.array([s for _, s in examples]), ssim=rows[:, 0], psnr=rows[:, 1])
    print('slices', len(rows), 'sampled fraction', sparsity, 'SSIM x100', 100 * rows[:, 0].mean(), 'PSNR dB', rows[:, 1].mean())
    print(metrics)


if __name__ == '__main__':
    main()
