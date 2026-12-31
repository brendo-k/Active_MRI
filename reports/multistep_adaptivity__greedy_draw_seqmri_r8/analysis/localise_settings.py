"""The starting networks were trained on CoreHPC and their saved settings point to its data folders. This makes a folder for each beside this
experiment's runs with the same checkpoint and training record (hard links, which outlive a cleanup) and this server's data folders; the
originals are not changed. The training tier in those settings only picks training scans, which scoring does not use.

    python reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/localise_settings.py
"""
from omegaconf import OmegaConf

from common import BASELINE_DIR, STARTS, run_dir

SHARED = ('last_model.pt', 'run_info.json', '.hydra/overrides.yaml')
ROOTS = {'local_batch2': '/export/scratch/bkadota/fastmri_raw/knee', 'hpc': '/export/scratch/bkadota/fastmri_raw/{anatomy}'}

settings = {name: OmegaConf.load(BASELINE_DIR / 'runs' / name / '.hydra' / 'config.yaml') for name in STARTS}
for cfg in settings.values():
    cfg.datasets.roots, cfg.datasets.train_tier = ROOTS, 'S'
if any(cfg.datasets != settings[STARTS[0]].datasets for cfg in settings.values()):
    raise SystemExit('the starting networks differ in more than their data folders and training tier')
for name, cfg in settings.items():
    (run_dir(name) / '.hydra').mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir(name) / '.hydra' / 'config.yaml')
    for file in SHARED:
        if not (run_dir(name) / file).exists():
            (run_dir(name) / file).hardlink_to(BASELINE_DIR / 'runs' / name / file)
