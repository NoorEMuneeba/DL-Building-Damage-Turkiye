"""Run definitions."""
import glob
import json
import os

import yaml

from .config import PROJECT_DIR


def load_base(path=None):
    path = path or f'{PROJECT_DIR}/code/configs/base.yaml'
    return yaml.safe_load(open(path))


def chosen_lr(base):
    """LR from the sweep if available, else the base value."""
    p = f'{PROJECT_DIR}/results/chosen_lr.json'
    return json.load(open(p))['lr'] if os.path.exists(p) else base['lr']


def cfg(base, run_id, kind, budget, seed, lr, init_from=None, **override):
    c = dict(run_id=run_id, kind=kind, budget=budget, seed=seed, lr=lr, init_from=init_from,
             weight_decay=base['weight_decay'], batch_size=base['batch_size'], epoch_size=base['epoch_size'],
             max_epochs=base['max_epochs'], patience=base['patience'], dropout=base['dropout'],
             modality=base['modality'], amp=base['amp'], num_workers=base['num_workers'])
    c.update(override)
    return c


def lr_sweep_runs(base):
    """Short B0 runs, one per candidate LR."""
    return [cfg(base, f'LR_{lr:g}_s42', 'target', 'full', 42, lr, max_epochs=base['lr_sweep_epochs'],
                patience=base['lr_sweep_epochs']) for lr in base['lr_sweep']]


def select_lr(base):
    """Best sweep LR by validation macro-F1."""
    scores = {}
    for lr in base['lr_sweep']:
        p = f'{PROJECT_DIR}/runs/LR_{lr:g}_s42/results.json'
        if os.path.exists(p):
            scores[lr] = json.load(open(p))['val']['macro_f1']
    assert len(scores) == len(base['lr_sweep']), 'Finish all LR sweep runs first'
    best = max(scores, key=scores.get)
    os.makedirs(f'{PROJECT_DIR}/results', exist_ok=True)
    json.dump({'lr': best, 'val_macro_f1': scores}, open(f'{PROJECT_DIR}/results/chosen_lr.json', 'w'), indent=2)
    return best, scores


def seed_runs(base, lr, seed):
    """B0/E1 at both budgets plus source pre-training, one seed."""
    pre = f'PRE_s{seed}'
    return [cfg(base, f'B0_full_s{seed}', 'target', 'full', seed, lr),
            cfg(base, f'B0_10pct_s{seed}', 'target', '10pct', seed, lr),
            cfg(base, pre, 'source', 'full', seed, lr, max_epochs=base['pretrain_epochs'], patience=base['pretrain_epochs']),
            cfg(base, f'E1_full_s{seed}', 'target', 'full', seed, lr, init_from=pre),
            cfg(base, f'E1_10pct_s{seed}', 'target', '10pct', seed, lr, init_from=pre)]


def plan(stage, base=None):
    """Runs of one stage: lr_sweep, cp1, cp2, cp3 or optional."""
    base = base or load_base()
    lr = chosen_lr(base)
    if stage == 'lr_sweep':
        return lr_sweep_runs(base)
    if stage == 'cp1':
        return seed_runs(base, lr, 42)[:1]
    if stage == 'cp2':
        return seed_runs(base, lr, 42)[1:]
    if stage == 'cp3':
        return [c for s in base['seeds'] if s != 42 for c in seed_runs(base, lr, s)]
    if stage == 'optional':
        return [cfg(base, 'OPT_full_s42', 'target', 'full', 42, lr, modality='optical'),
                cfg(base, 'SAR_full_s42', 'target', 'full', 42, lr, modality='sar')]
    raise ValueError(stage)


def finished_runs():
    return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f'{PROJECT_DIR}/runs/*/results.json'))
