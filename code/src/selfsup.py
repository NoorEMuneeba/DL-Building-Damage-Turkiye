"""Self-supervised (SimCLR) pre-training of the SAR branch on unlabelled patches."""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import PROJECT_DIR
from .dataset import BuildingDataset, EpochSampler, load_sar_stats
from .engine import set_seed, DEVICE
from .model import resnet18_branch


def random_views(x):
    """Random crop (scale 0.6-1), flips, 90-degree rotations, intensity jitter and noise, on the GPU."""
    B, dev = x.shape[0], x.device
    s = torch.empty(B, device=dev).uniform_(0.6, 1.0)
    ang = torch.randint(0, 4, (B,), device=dev).float() * (np.pi / 2)
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    tx = (1 - s) * (torch.rand(B, device=dev) * 2 - 1)
    ty = (1 - s) * (torch.rand(B, device=dev) * 2 - 1)
    cos, sin = torch.cos(ang) * s, torch.sin(ang) * s
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    v = F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=False)
    sar, m = v[:, :1], (v[:, 1:] > 0.5).float()
    a = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.7, 1.3)
    b = torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.2, 0.2)
    sar = (sar * a + b + 0.05 * torch.randn_like(sar)).clamp(-1.5, 1.5)
    return torch.cat([sar, m], 1)


def nt_xent(z1, z2, t):
    """SimCLR loss and contrastive top-1 accuracy."""
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    n = z1.shape[0]
    sim = z @ z.t() / t
    sim.fill_diagonal_(-1e4)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target), (sim.argmax(1) == target).float().mean().item()


def ssl_pretrain(store, indices, run_id, seed, epochs=15, epoch_size=30000, batch_size=256, lr=5e-4,
                 weight_decay=1e-4, temperature=0.2, num_workers=2, log=print):
    """Train the SAR branch with SimCLR; saves runs/<run_id>/sar_branch.pt (skips finished runs, resumes)."""
    run_dir = f'{PROJECT_DIR}/runs/{run_id}'
    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(f'{run_dir}/results.json'):
        log(f'[skip] {run_id} already finished')
        return json.load(open(f'{run_dir}/results.json'))
    cfg = dict(run_id=run_id, method='SimCLR', seed=seed, epochs=epochs, epoch_size=epoch_size,
               batch_size=batch_size, lr=lr, weight_decay=weight_decay, temperature=temperature,
               n_images=int(len(indices)), init='ImageNet ResNet-18, 2-channel conv1')
    json.dump(cfg, open(f'{run_dir}/config.json', 'w'), indent=2)
    set_seed(seed)
    sar_stats = load_sar_stats(f'{PROJECT_DIR}/manifests/sar_stats.json')
    enc = resnet18_branch(2, pretrained=True).to(DEVICE)
    head = nn.Sequential(nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Linear(512, 128)).to(DEVICE)
    params = list(enc.parameters()) + list(head.parameters())
    sampler = EpochSampler(len(indices), epoch_size, seed)
    dl = DataLoader(BuildingDataset(store, indices, *sar_stats, augment=False), batch_size=batch_size,
                    sampler=sampler, num_workers=num_workers, pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(dl))
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE == 'cuda')
    start, elapsed, history = 0, 0.0, []
    if os.path.exists(f'{run_dir}/last.pt'):
        ck = torch.load(f'{run_dir}/last.pt', map_location=DEVICE)
        enc.load_state_dict(ck['enc']); head.load_state_dict(ck['head']); opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched']); scaler.load_state_dict(ck['scaler'])
        start, elapsed, history = ck['epoch'] + 1, ck['elapsed'], ck['history']
        log(f'  resumed at epoch {start}')
    for epoch in range(start, epochs):
        t0 = time.time()
        enc.train(); head.train(); sampler.set_epoch(epoch)
        tot, acc, n = 0.0, 0.0, 0
        for _, xs, _, _ in dl:
            xs = xs.to(DEVICE, non_blocking=True)
            with torch.no_grad():
                v1, v2 = random_views(xs), random_views(xs)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=scaler.is_enabled()):
                z1, z2 = head(enc(v1)), head(enc(v2))
            loss, a = nt_xent(z1, z2, temperature)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); acc += a; n += 1
        elapsed += time.time() - t0
        history.append(dict(epoch=epoch + 1, ssl_loss=tot / n, contrastive_acc=acc / n, epoch_time_s=time.time() - t0))
        torch.save({'enc': enc.state_dict(), 'head': head.state_dict(), 'opt': opt.state_dict(),
                    'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'epoch': epoch,
                    'elapsed': elapsed, 'history': history}, f'{run_dir}/last.pt')
        pd.DataFrame(history).to_csv(f'{run_dir}/history.csv', index=False)
        log(f"  ep {epoch + 1:2d} | SimCLR loss {tot / n:.4f} | contrastive acc {acc / n:.3f} | {time.time() - t0:.0f}s")
    torch.save(enc.state_dict(), f'{run_dir}/sar_branch.pt')
    res = dict(run_id=run_id, final_loss=history[-1]['ssl_loss'], final_contrastive_acc=history[-1]['contrastive_acc'],
               train_time_min=round(elapsed / 60, 2), n_images=int(len(indices)), epochs=epochs)
    json.dump(res, open(f'{run_dir}/results.json', 'w'), indent=2)
    os.remove(f'{run_dir}/last.pt')
    log(f"  done: {run_id}, {res['train_time_min']} min")
    return res
