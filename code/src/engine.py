"""Training, prediction and checkpoint loading."""
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import PROJECT_DIR, CLASS_NAMES
from .dataset import BuildingDataset, EpochSampler, class_weights, load_sar_stats
from .metrics import compute_metrics
from .model import TwoBranchNet, count_params

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def events_by_role():
    t = pd.read_csv(f'{PROJECT_DIR}/manifests/tiles_manifest.csv')
    return (sorted(t.loc[t.role == 'target', 'event'].unique()),
            sorted(t.loc[t.role == 'source', 'event'].unique()))


def excluded_bids():
    """Building ids excluded by the data audit."""
    out = set()
    for f in ['auto_exclusions.csv', 'manual_exclusions.csv', 'auto_exclusions_aux.csv']:
        p = f'{PROJECT_DIR}/audit/{f}'
        if os.path.exists(p):
            d = pd.read_csv(p)
            if len(d):
                out |= set(d.bid.astype(str))
    return out


def select(store, kind, split, budget='full', seed=None):
    """Building indices for a run and split."""
    tgt, src = events_by_role()
    if kind == 'all_sources':                         # every event in the store except the target
        events = sorted(set(store.meta.event) - set(tgt))
    else:
        events = tgt if kind == 'target' else src
    m = store.meta
    keep = m.event.isin(events) & (m.split == split) & ~m.bid.isin(excluded_bids())
    if budget == '10pct' and split == 'train':
        tiles = set()
        for e in events:
            tiles |= set(open(f'{PROJECT_DIR}/manifests/subsets/{e}_train_10pct_s{seed}.txt').read().split())
        keep &= m.tile.isin(tiles)
    return np.flatnonzero(keep.values)


def emd2_loss(logits, y, w):
    """Class-weighted squared EMD between predicted and true class CDFs (ordinal classes)."""
    p = torch.softmax(logits.float(), 1)
    cdf_p = torch.cumsum(p, 1)[:, :-1]
    cdf_y = (torch.arange(p.shape[1] - 1, device=y.device)[None] >= y[:, None]).float()
    wy = w[y]
    return (wy * ((cdf_p - cdf_y) ** 2).sum(1)).sum() / wy.sum()


def build_model(cfg):
    return TwoBranchNet(modality=cfg.get('modality', 'both'), pretrained=True, dropout=cfg['dropout'])


@torch.no_grad()
def predict(model, store, indices, sar_stats, batch_size=512, num_workers=2):
    """Class probabilities (N, 3)."""
    model.eval()
    ds = BuildingDataset(store, indices, *sar_stats, augment=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    out = []
    for xo, xs, _, _ in dl:
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=DEVICE == 'cuda'):
            logits = model(xo.to(DEVICE, non_blocking=True), xs.to(DEVICE, non_blocking=True))
        out.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 3), np.float32)


def train_run(cfg, store, log=print):
    """Train one run (skips finished runs, resumes from last.pt)."""
    from torch.utils.tensorboard import SummaryWriter
    run_dir = f"{PROJECT_DIR}/runs/{cfg['run_id']}"
    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(f'{run_dir}/results.json'):
        log(f"[skip] {cfg['run_id']} already finished")
        return json.load(open(f'{run_dir}/results.json'))
    json.dump(cfg, open(f'{run_dir}/config.json', 'w'), indent=2)
    set_seed(cfg['seed'])
    sar_stats = load_sar_stats(f'{PROJECT_DIR}/manifests/sar_stats.json')

    tr = select(store, cfg['kind'], 'train', cfg['budget'], cfg['seed'])
    va = select(store, cfg['kind'], 'val')
    w = class_weights(store.labels[tr])
    log(f"{cfg['run_id']}: {len(tr)} train / {len(va)} val buildings, class weights {np.round(w, 3)}")

    model = build_model(cfg).to(DEVICE)
    if cfg.get('init_from'):
        init = torch.load(f"{PROJECT_DIR}/runs/{cfg['init_from']}/best.pt", map_location=DEVICE)
        model.load_state_dict(init['model'])
        log(f"  initialised from {cfg['init_from']} (epoch {init['epoch']})")
    if cfg.get('init_sar_from'):                      # self-supervised SAR branch (Part 5)
        model.sar_branch.load_state_dict(torch.load(f"{PROJECT_DIR}/runs/{cfg['init_sar_from']}/sar_branch.pt",
                                                    map_location=DEVICE))
        log(f"  SAR branch initialised from {cfg['init_sar_from']}")

    sampler = EpochSampler(len(tr), cfg['epoch_size'], cfg['seed'])
    train_dl = DataLoader(BuildingDataset(store, tr, *sar_stats, augment=True), batch_size=cfg['batch_size'],
                          sampler=sampler, num_workers=cfg['num_workers'], pin_memory=True, drop_last=True)
    steps = len(train_dl)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['max_epochs'] * steps)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg['amp'] and DEVICE == 'cuda')
    wt = torch.tensor(w, device=DEVICE)
    ce = nn.CrossEntropyLoss(weight=wt)
    if cfg.get('loss', 'ce') == 'ce_emd':             # cross-entropy + ordinal EMD term
        lam = cfg.get('emd_weight', 1.0)
        loss_fn = lambda out, y: ce(out, y) + lam * emd2_loss(out, y, wt)
    else:
        loss_fn = ce

    start, best, bad, elapsed, history = 0, -1.0, 0, 0.0, []
    if os.path.exists(f'{run_dir}/last.pt'):            # resume
        ck = torch.load(f'{run_dir}/last.pt', map_location=DEVICE)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched']); scaler.load_state_dict(ck['scaler'])
        start, best, bad, elapsed, history = ck['epoch'] + 1, ck['best'], ck['bad'], ck['elapsed'], ck['history']
        log(f'  resumed at epoch {start}')
    writer = SummaryWriter(f'{run_dir}/tb')
    if DEVICE == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(start, cfg['max_epochs']):
        t0 = time.time()
        model.train(); sampler.set_epoch(epoch)
        tot, n_seen = 0.0, 0
        for xo, xs, y, _ in train_dl:
            xo, xs, y = xo.to(DEVICE, non_blocking=True), xs.to(DEVICE, non_blocking=True), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=scaler.is_enabled()):
                loss = loss_fn(model(xo, xs), y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); n_seen += len(y)
        train_loss = tot / max(n_seen, 1)

        prob = predict(model, store, va, sar_stats, num_workers=cfg['num_workers'])
        yv = store.labels[va]
        val_loss = float(nn.functional.nll_loss(torch.log(torch.tensor(prob) + 1e-8), torch.tensor(yv),
                                                weight=torch.tensor(w)).item())
        mv = compute_metrics(yv, prob.argmax(1))
        elapsed += time.time() - t0
        row = dict(epoch=epoch + 1, train_loss=train_loss, val_loss=val_loss, val_macro_f1=mv['macro_f1'],
                   **{f'val_f1_{c}': mv[f'f1_{c}'] for c in CLASS_NAMES},
                   lr=sched.get_last_lr()[0], epoch_time_s=time.time() - t0)
        history.append(row)
        for k, v in row.items():
            if k != 'epoch':
                writer.add_scalar(k, v, epoch + 1)
        improved = mv['macro_f1'] > best
        if improved:
            best, bad = mv['macro_f1'], 0
            torch.save({'model': model.state_dict(), 'epoch': epoch + 1, 'cfg': cfg, 'val': mv}, f'{run_dir}/best.pt')
        else:
            bad += 1
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                    'scaler': scaler.state_dict(), 'epoch': epoch, 'best': best, 'bad': bad,
                    'elapsed': elapsed, 'history': history}, f'{run_dir}/last.pt')
        pd.DataFrame(history).to_csv(f'{run_dir}/history.csv', index=False)
        log(f"  ep {epoch + 1:2d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
            f"val macro-F1 {mv['macro_f1']:.4f} {'*' if improved else ''} | {row['epoch_time_s']:.0f}s")
        if bad >= cfg['patience']:
            log(f'  early stop: no improvement for {bad} epochs')
            break
    writer.close()

    best_ck = torch.load(f'{run_dir}/best.pt', map_location='cpu')
    res = dict(run_id=cfg['run_id'], best_epoch=best_ck['epoch'], epochs_run=len(history),
               val=best_ck['val'], train_time_min=round(elapsed / 60, 2),
               peak_gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if DEVICE == 'cuda' else None,
               params=count_params(model), n_train=int(len(tr)), n_val=int(len(va)),
               class_weights=[float(x) for x in w], gpu=torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu')
    json.dump(res, open(f'{run_dir}/results.json', 'w'), indent=2)
    os.remove(f'{run_dir}/last.pt')
    log(f"  done: best val macro-F1 {best:.4f} at epoch {res['best_epoch']}, {res['train_time_min']} min")
    return res


def load_model(run_id):
    """Load runs/<run_id>/best.pt."""
    ck = torch.load(f'{PROJECT_DIR}/runs/{run_id}/best.pt', map_location=DEVICE)
    model = build_model(ck['cfg']).to(DEVICE)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, ck
