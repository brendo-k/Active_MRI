"""Where a SeqMRI (seqmri_2d) training step spends its time: the fscr1 F_4 recipe (FLAIR, R=8, 6 x 18 VarNet with
checkpointed cascades, 64-channel sampler U-Net, 4 steps, bs 16, 320 x 320) and variants of it.

Wall-clock per phase (host copy, forward, backward, optimizer) comes from unprofiled synchronised steps. Forward time per
component (sensitivity net, each in-loop reconstruction, each sampler U-Net call, final reconstruction) comes from a
separate pass with synchronised wrappers; backward cost per component comes from comparing variants, since checkpoint
recomputation lands inside the backward pass. Kernels of the forward and backward are profiled one phase at a time.

    CUDA_VISIBLE_DEVICES=N python scripts/diagnostics/seqmri_speed_profile.py <out.json> [hydra overrides...]

Environment switches (variants that no config key reaches):
    SPP_INLOOP_NOGRAD=1     in-loop reconstructions run under no_grad (a cost bound: it removes SeqMRI's gradient route)
    SPP_SAMPLER_NO_CKPT=1   the sampler U-Net keeps its activations instead of recomputing them in backward
"""
import json
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault('WANDB_MODE', 'disabled')
REPO = Path(__file__).resolve().parents[2]
out, extra = sys.argv[1], sys.argv[2:]
sys.path.insert(0, str(REPO))
os.chdir(REPO)

import torch
from hydra import compose, initialize_config_dir
from torch.profiler import ProfilerActivity, profile

from activemri.training.builders import build_dataloaders, build_train_config
from activemri.training.trainer import Sequential_Trainer, clip_gradients_per_group
import train as train_module

F_4_RECIPE = ['recon=varnet', 'datasets=fastmri_local_v1_flair', 'datasets.train_tier=S', 'datasets.limit_volumes=0.2',
              'misc.resolution=[320,320]', 'sampler.accelerations=[8.0]', 'sampler.budget_over=acquired',
              'training.batch_size=16', 'training.num_epochs=100', 'training.lr_step_size=90', 'training.seed=42',
              'training.num_step=4', 'recon.num_cascades=6', 'recon.chans=18', 'recon.checkpoint_cascades=true',
              'sampler.preselect_num=10', 'sampler.anatomy_conditioning=false', 'sampler.sampler_type=seqmri_2d',
              'sampler.seqmri_input_scale=signed_log']
WARMUP_BATCHES, TIMED_BATCHES, PROFILED_BATCHES = 10, 8, 2
KERNEL_KINDS = [
    ('fft', re.compile(r'fft|FFT|cufft', re.I)),
    ('nchw<->nhwc transpose', re.compile(r'nchwToNhwc|nhwcToNchw', re.I)),
    ('conv/gemm', re.compile(r'conv|cudnn|implicit|wgrad|dgrad|xmma|cutlass|gemm|ampere|sm80|sm86', re.I)),
    ('triton (compiled)', re.compile(r'^triton_')),
    ('instance norm', re.compile(r'instance|batch_norm|welford', re.I)),
    ('reduce', re.compile(r'reduc|sum|mean|norm', re.I)),
    ('copy/cat/index', re.compile(r'copy|cat|index|gather|scatter|roll|fill|mem', re.I)),
    ('elementwise', re.compile(r'elementwise|unrolled|vectorized|functor', re.I)),
]

work_dir = Path(os.environ.get('SPP_WORK_DIR', '/tmp/claude-2081/seqmri_speed_profile'))
with initialize_config_dir(config_dir=str(REPO / 'configs'), version_base=None):
    cfg = compose(config_name='config', overrides=F_4_RECIPE + extra + [f'output.out_dir={work_dir}'])
config = build_train_config(cfg)
train_module.seed_everything(cfg.training.seed)
torch.backends.cudnn.benchmark = config.cudnn_benchmark
train_loader, val_loader = build_dataloaders(cfg)
trainer = Sequential_Trainer(config, train_loader, torch.device('cuda'), val_loader=val_loader)
model = trainer.model
model.train()
model.store_visuals = False
mask_net = model.sampler.mask_net
META = {'recon_weight': 1.0, 'kspace_weight': 0.0, 'uncertainty_weight': 0.0, 'anatomy_weight': 0.0}

if os.environ.get('SPP_INLOOP_NOGRAD'):
    in_loop_prediction = model._in_loop_prediction

    def in_loop_prediction_without_grad(*args, **kwargs):
        with torch.no_grad():
            return in_loop_prediction(*args, **kwargs)

    model._in_loop_prediction = in_loop_prediction_without_grad
if os.environ.get('SPP_SAMPLER_NO_CKPT') and hasattr(mask_net, 'checkpoint_network'):
    mask_net.checkpoint_network = False

component_seconds = defaultdict(list)
timing_components = False


def synchronised(name, fn):
    def wrapped(*args, **kwargs):
        if not timing_components:
            return fn(*args, **kwargs)
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        torch.cuda.synchronize()
        component_seconds[name].append(time.perf_counter() - start)
        return result
    return wrapped


model._in_loop_prediction = synchronised('in_loop_recon', model._in_loop_prediction)
model._reconstruct = synchronised('final_recon', model._reconstruct)
model.sensetivity_net.forward = synchronised('sens_net', model.sensetivity_net.forward)
if hasattr(mask_net, 'network'):
    mask_net.network = synchronised('sampler_unet', mask_net.network)
model._sample = synchronised('sampler_step_total', model._sample)
model._sample_steps = synchronised('all_steps', model._sample_steps)

loader = iter(train_loader)
batches = [next(loader) for _ in range(WARMUP_BATCHES)]


def timed(phase, seconds, fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    seconds[phase] = time.perf_counter() - start
    return result


def step(batch, seconds=None, profiled=None):
    seconds = {} if seconds is None else seconds

    def run(phase, fn):
        if phase != profiled:
            return timed(phase, seconds, fn)
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            result = fn()
            torch.cuda.synchronize()
        for event in prof.key_averages():
            if event.device_type == torch.autograd.DeviceType.CUDA:
                kernel_times[phase][event.key] += event.self_device_time_total / 1000
        return result

    kspace = run('to_device', lambda: trainer._load_kspace(batch))
    target = batch['target'].to(trainer.device)

    def forward():
        pred = trainer._train_forward(target, kspace, batch)
        return model.loss(pred, trainer._target_dict(batch, target, kspace), META, config.loss_type)[0]

    loss = run('forward', forward)
    trainer.optimizer.zero_grad()
    run('backward', loss.backward)
    run('clip', lambda: clip_gradients_per_group(model, config.grad_clip_norm))
    run('optimizer', trainer.optimizer.step)
    return seconds


kernel_times = defaultdict(lambda: defaultdict(float))
for batch in batches:
    step(batch)

torch.cuda.reset_peak_memory_stats()
per_step = defaultdict(list)
for index in range(TIMED_BATCHES):
    for phase, value in step(batches[index % WARMUP_BATCHES]).items():
        per_step[phase].append(value * 1000)
phases_ms = {phase: statistics.median(values) for phase, values in per_step.items()}
steady_peak_gib = torch.cuda.max_memory_allocated() / 2**30

timing_components = True
for batch in batches[:TIMED_BATCHES // 2]:
    step(batch)
timing_components = False
component_forward_ms = {name: {'calls_per_step': len(values) / (TIMED_BATCHES // 2),
                               'ms_per_call': statistics.median(values) * 1000,
                               'ms_per_step': sum(values) * 1000 / (TIMED_BATCHES // 2)}
                        for name, values in component_seconds.items()}

for phase in ('forward', 'backward'):
    for batch in batches[:PROFILED_BATCHES]:
        step(batch, profiled=phase)

parameters = {'sampler': sum(p.numel() for p in mask_net.parameters()),
              'reconstructor': sum(p.numel() for p in model.reconstructor.parameters()),
              'sens_net': sum(p.numel() for p in model.sensetivity_net.parameters())}
report = {'extra': extra, 'env': {k: v for k, v in os.environ.items() if k.startswith('SPP_')},
          'gpu': torch.cuda.get_device_name(0), 'phases_ms': phases_ms, 'step_ms': sum(phases_ms.values()),
          'phases_ms_every_step': dict(per_step),
          'steady_peak_GiB': steady_peak_gib, 'component_forward_ms': component_forward_ms, 'parameters': parameters,
          'kernels': {}}
for phase, kernels in kernel_times.items():
    kinds = defaultdict(float)
    for name, total in kernels.items():
        kinds[next((kind for kind, pattern in KERNEL_KINDS if pattern.search(name)), 'other')] += total / PROFILED_BATCHES
    top = sorted(((name[:140], total / PROFILED_BATCHES) for name, total in kernels.items()), key=lambda item: -item[1])[:30]
    report['kernels'][phase] = {'by_kind_ms': dict(sorted(kinds.items(), key=lambda item: -item[1])), 'top_ms': top}
Path(out).parent.mkdir(parents=True, exist_ok=True)
Path(out).write_text(json.dumps(report, indent=1))
print(json.dumps({key: value for key, value in report.items() if key != 'kernels'}, indent=1))
for phase, table in report['kernels'].items():
    print(phase, json.dumps(table['by_kind_ms']))
    for name, ms in table['top_ms'][:12]:
        print(f'  {ms:8.1f} ms  {name[:110]}')
