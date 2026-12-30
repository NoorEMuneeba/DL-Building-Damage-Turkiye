"""Test evaluation, result tables, figures, error analysis and tile inference."""
import json
import os
import re
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from .config import PROJECT_DIR, CLASS_NAMES, CLASS_COLORS, PATCH
from .dataset import preprocess, sar_to_db
from .engine import select, predict, load_model, DEVICE
from .metrics import compute_metrics
from .patches import tile_patches


def config_of(run_id):
    """'E1_10pct_s42' -> 'E1_10pct'; 'PRE_s13' -> 'PRE'."""
    return re.sub(r'_s\d+$', '', run_id)


def seed_of(run_id):
    return int(re.search(r'_s(\d+)$', run_id).group(1))


def evaluate_on_test(store, run_ids, sar_stats):
    """Evaluate each selected checkpoint once on the Türkiye test set."""
    te = select(store, 'target', 'test')
    y = store.labels[te]
    os.makedirs(f'{PROJECT_DIR}/results/test_predictions', exist_ok=True)
    rows = []
    for rid in run_ids:
        model, ck = load_model(rid)
        t0 = time.time()
        prob = predict(model, store, te, sar_stats)
        dt = time.time() - t0
        np.savez_compressed(f'{PROJECT_DIR}/results/test_predictions/{rid}.npz', idx=te, prob=prob)
        m = compute_metrics(y, prob.argmax(1))
        res = json.load(open(f'{PROJECT_DIR}/runs/{rid}/results.json'))
        rows.append(dict(run_id=rid, config=config_of(rid), seed=seed_of(rid), test_macro_f1=m['macro_f1'],
                         **{f'test_f1_{c}': m[f'f1_{c}'] for c in CLASS_NAMES},
                         test_destroyed_recall=m['destroyed_recall'], test_merged_damage_f1=m['merged_damage_f1'],
                         test_accuracy=m['accuracy'], val_macro_f1=res['val']['macro_f1'],
                         best_epoch=res['best_epoch'], train_time_min=res['train_time_min'],
                         peak_gpu_mem_gb=res['peak_gpu_mem_gb'], params=res['params'], n_train=res['n_train'],
                         test_ms_per_building=1000 * dt / len(te), confusion=json.dumps(m['confusion'])))
        print(f"{rid:16s} test macro-F1 {m['macro_f1']:.4f}")
        del model
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def summary_table(df, metrics=('test_macro_f1', 'test_f1_intact', 'test_f1_damaged', 'test_f1_destroyed',
                               'test_destroyed_recall', 'test_merged_damage_f1', 'val_macro_f1', 'train_time_min')):
    """Mean ± std over seeds per configuration."""
    g = df.groupby('config')[list(metrics)]
    mean, std, n = g.mean(), g.std(ddof=1).fillna(0), g.size()
    out = pd.DataFrame(index=mean.index)
    out['seeds'] = n
    for c in metrics:
        out[c] = [f'{a:.3f} ± {b:.3f}' for a, b in zip(mean[c], std[c])]
    return out, mean, std


def hypothesis_check(mean, std):
    """E1 - B0 gain per budget vs. the success thresholds (0.02 / 0.04)."""
    rows = []
    for budget, thr in [('full', 0.02), ('10pct', 0.04)]:
        b, e = f'B0_{budget}', f'E1_{budget}'
        if b in mean.index and e in mean.index:
            gain = mean.loc[e, 'test_macro_f1'] - mean.loc[b, 'test_macro_f1']
            spread = max(std.loc[e, 'test_macro_f1'], std.loc[b, 'test_macro_f1'])
            rows.append(dict(budget=budget, B0=mean.loc[b, 'test_macro_f1'], E1=mean.loc[e, 'test_macro_f1'],
                             gain=gain, threshold=thr, largest_seed_std=spread,
                             meaningful=bool(gain >= thr and gain > spread)))
    return pd.DataFrame(rows)


def plot_comparison(mean, std, path):
    order = [c for c in ['PRE', 'B0_10pct', 'E1_10pct', 'B0_full', 'E1_full'] if c in mean.index]
    labels = {'PRE': 'Zero-label\n(PRE only)', 'B0_10pct': 'B0\n10%', 'E1_10pct': 'E1\n10%',
              'B0_full': 'B0\n100%', 'E1_full': 'E1\n100%'}
    colors = {'PRE': '#999999', 'B0_10pct': '#7FA7D9', 'E1_10pct': '#E08E45', 'B0_full': '#2F6DB5', 'E1_full': '#C4621B'}
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(order))
    ax.bar(x, mean.loc[order, 'test_macro_f1'], yerr=std.loc[order, 'test_macro_f1'], capsize=5,
           color=[colors[o] for o in order])
    for i, o in enumerate(order):
        ax.text(i, mean.loc[o, 'test_macro_f1'] + std.loc[o, 'test_macro_f1'] + 0.01,
                f"{mean.loc[o, 'test_macro_f1']:.3f}", ha='center', fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([labels[o] for o in order])
    ax.set_ylabel('Test macro-F1 (mean ± std over seeds)')
    ax.set_title('Türkiye test set: B0 (ImageNet) vs E1 (cross-event pre-training)')
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.show()


def plot_curves(run_ids, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for rid in run_ids:
        h = pd.read_csv(f'{PROJECT_DIR}/runs/{rid}/history.csv')
        ls = '-' if rid.startswith('E1') else '--'
        ax[0].plot(h.epoch, h.train_loss, ls, label=f'{rid} train')
        ax[0].plot(h.epoch, h.val_loss, ls, alpha=0.6, label=f'{rid} val')
        ax[1].plot(h.epoch, h.val_macro_f1, ls, marker='o', ms=3, label=rid)
    ax[0].set_title('Loss (weighted cross-entropy)'); ax[0].set_xlabel('epoch (30,000 buildings)')
    ax[1].set_title('Validation macro-F1'); ax[1].set_xlabel('epoch (30,000 buildings)')
    for a in ax:
        a.legend(fontsize=7); a.spines[['top', 'right']].set_visible(False)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.show()


def plot_confusions(df, run_ids, path):
    fig, axs = plt.subplots(1, len(run_ids), figsize=(4.2 * len(run_ids), 3.8))
    axs = np.atleast_1d(axs)
    for a, rid in zip(axs, run_ids):
        cm = np.array(json.loads(df.set_index('run_id').loc[rid, 'confusion']))
        cmn = cm / cm.sum(1, keepdims=True)
        a.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                a.text(j, i, f'{cmn[i, j]:.2f}\n({cm[i, j]})', ha='center', va='center', fontsize=8,
                       color='white' if cmn[i, j] > 0.5 else 'black')
        a.set_xticks(range(3)); a.set_xticklabels(CLASS_NAMES); a.set_yticks(range(3)); a.set_yticklabels(CLASS_NAMES)
        a.set_xlabel('predicted'); a.set_ylabel('true'); a.set_title(rid)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.show()


def error_frame(store, run_id):
    """Per-building test predictions with attributes."""
    d = np.load(f'{PROJECT_DIR}/results/test_predictions/{run_id}.npz')
    m = store.meta.iloc[d['idx']][['bid', 'tile', 'area_px', 'purity', 'res_m', 'opt_zero_frac', 'sar_zero_frac']].copy()
    m['idx'] = d['idx']
    m['true'] = store.labels[d['idx']]
    m['pred'] = d['prob'].argmax(1)
    m['conf'] = d['prob'].max(1)
    m['area_m2'] = m.area_px * m.res_m ** 2
    m['correct'] = m.true == m.pred
    return m.reset_index(drop=True)


def error_breakdown(err):
    """Error rate by class, size, purity and confidence."""
    e = err.copy()
    e['size_bin'] = pd.qcut(e.area_m2, 4, labels=['smallest 25%', 'small', 'large', 'largest 25%'])
    e['purity_bin'] = pd.cut(e.purity, [0, 0.8, 0.99, 1.0], labels=['<0.8', '0.8–0.99', '1.0'], include_lowest=True)
    e['conf_bin'] = pd.cut(e.conf, [0, 0.5, 0.7, 0.9, 1.0], labels=['<0.5', '0.5–0.7', '0.7–0.9', '>0.9'], include_lowest=True)
    e['true_name'] = e.true.map(dict(enumerate(CLASS_NAMES)))
    out = {}
    for col in ['true_name', 'size_bin', 'purity_bin', 'conf_bin']:
        g = e.groupby(col, observed=True).correct
        out[col] = pd.DataFrame({'buildings': g.size(), 'error_rate_%': (100 * (1 - g.mean())).round(1)})
    return out


def compare_errors(err_b0, err_e1):
    """Agreement of B0 and E1 errors on the same test buildings."""
    j = err_b0[['bid', 'true', 'correct']].merge(err_e1[['bid', 'correct']], on='bid', suffixes=('_B0', '_E1'))
    j['case'] = np.select([j.correct_B0 & j.correct_E1, ~j.correct_B0 & j.correct_E1,
                           j.correct_B0 & ~j.correct_E1], ['both right', 'only E1 right', 'only B0 right'], 'both wrong')
    j['true_name'] = j.true.map(dict(enumerate(CLASS_NAMES)))
    return pd.crosstab(j.true_name, j.case, margins=True)


def show_gallery(store, err, rows, title, path, sar_stats):
    """Plot selected buildings with id, label and prediction."""
    n = len(rows)
    fig, axs = plt.subplots(3, n, figsize=(2.1 * n, 6.6))
    axs = axs.reshape(3, n)
    for c, (_, r) in enumerate(rows.iterrows()):
        o, s, m = store.raw(int(r.idx))
        sd = np.clip((sar_to_db(s) - sar_stats[0]) / (sar_stats[1] - sar_stats[0]), 0, 1)
        axs[0, c].imshow(o); axs[1, c].imshow(sd, cmap='gray'); axs[2, c].imshow(m, cmap='gray')
        axs[0, c].set_title(f"{r.bid[-14:]}\ntrue {CLASS_NAMES[r.true]}\npred {CLASS_NAMES[r.pred]} ({r.conf:.2f})", fontsize=7)
        for a in axs[:, c]:
            a.axis('off')
    axs[0, 0].text(-10, PATCH / 2, 'optical (pre)', rotation=90, va='center', ha='right', fontsize=8)
    axs[1, 0].text(-10, PATCH / 2, 'SAR (post)', rotation=90, va='center', ha='right', fontsize=8)
    axs[2, 0].text(-10, PATCH / 2, 'mask', rotation=90, va='center', ha='right', fontsize=8)
    fig.suptitle(title, fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.show()


@torch.no_grad()
def predict_tile(model, opt, sar, lab, res, sar_stats):
    """Tile inference: buildings -> patches -> preprocessing -> prediction."""
    t0 = time.time()
    blds, po, ps, pm = tile_patches(opt, sar, lab, res)
    xo, xs = zip(*[preprocess(po[i], ps[i], pm[i], *sar_stats) for i in range(len(blds))])
    xo, xs = torch.from_numpy(np.stack(xo)).to(DEVICE), torch.from_numpy(np.stack(xs)).to(DEVICE)
    model.eval()
    prob = torch.softmax(model(xo, xs).float(), 1).cpu().numpy()
    if DEVICE == 'cuda':
        torch.cuda.synchronize()
    dt = time.time() - t0
    out = pd.DataFrame(blds)
    out['true'] = out.cls - 1
    out['pred'] = prob.argmax(1)
    out['conf'] = prob.max(1)
    return out, dt


def damage_map(opt, lab, out, title, path):
    """Ground truth vs. prediction overlay on the optical tile."""
    from scipy import ndimage
    from .buildings import STRUCT
    comp, _ = ndimage.label(lab > 0, structure=STRUCT)
    cols = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in CLASS_COLORS], np.uint8)
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    for a, key, name in [(axs[0], 'true', 'Ground truth'), (axs[1], 'pred', 'Prediction')]:
        img = opt.copy()
        for _, r in out.iterrows():
            img[comp == r.k] = (0.35 * img[comp == r.k] + 0.65 * cols[int(r[key])]).astype(np.uint8)
        a.imshow(img); a.set_title(name); a.axis('off')
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CLASS_COLORS]
    fig.legend(handles, CLASS_NAMES, loc='lower center', ncol=3)
    fig.suptitle(title)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.show()
