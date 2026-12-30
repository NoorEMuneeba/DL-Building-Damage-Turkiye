"""Building-centred optical/SAR/mask patches at a common resolution."""
import os
import numpy as np
import cv2

from .config import PATCH, TARGET_RES
from .buildings import extract_buildings


def to_uint8(x):
    """Clip to uint8."""
    if x.dtype == np.uint8:
        return x
    return np.clip(x, 0, 255).astype(np.uint8)


def pixel_size_m(src):
    """Pixel size in metres (degrees converted for geographic CRS)."""
    a, e = abs(src.transform.a), abs(src.transform.e)
    if src.crs is not None and src.crs.is_geographic:
        lat = np.radians((src.bounds.top + src.bounds.bottom) / 2.0)
        return float((a * 111320.0 * np.cos(lat) + e * 110574.0) / 2.0)
    return float((a + e) / 2.0)


def read_tile(pre_path, post_path, label_path):
    """Read optical, SAR and label of one tile on a common grid."""
    import rasterio
    with rasterio.open(label_path) as src:
        lab = src.read(1)
        res = pixel_size_m(src)
    if not (0.05 < res < 5):
        res = TARGET_RES
    h, w = lab.shape
    with rasterio.open(pre_path) as src:
        opt = src.read([1, 2, 3]).transpose(1, 2, 0)
    with rasterio.open(post_path) as src:
        sar = src.read(1)
    opt, sar = to_uint8(opt), to_uint8(sar)
    if opt.shape[:2] != (h, w):
        opt = cv2.resize(opt, (w, h), interpolation=cv2.INTER_LINEAR)
    if sar.shape != (h, w):
        sar = cv2.resize(sar, (w, h), interpolation=cv2.INTER_LINEAR)
    return opt, sar, lab, res


def cut(img, rc, cc, win, size, nearest=False):
    """Zero-padded square window around (rc, cc), resized to size."""
    h, w = img.shape[:2]
    r0 = int(round(rc - win / 2)); c0 = int(round(cc - win / 2))
    r1, c1 = r0 + win, c0 + win
    shape = (win, win) + img.shape[2:]
    out = np.zeros(shape, dtype=img.dtype)
    rr0, cc0 = max(r0, 0), max(c0, 0)
    rr1, cc1 = min(r1, h), min(c1, w)
    if rr1 > rr0 and cc1 > cc0:
        out[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = img[rr0:rr1, cc0:cc1]
    if win == size:
        return out
    if nearest:
        interp = cv2.INTER_NEAREST
    else:
        interp = cv2.INTER_AREA if win > size else cv2.INTER_LINEAR
    return cv2.resize(out, (size, size), interpolation=interp)


def tile_patches(opt, sar, lab, res, patch=PATCH, target_res=TARGET_RES):
    """Patches of all buildings in a tile."""
    comp, blds = extract_buildings(lab)
    n = len(blds)
    P_opt = np.zeros((n, patch, patch, 3), np.uint8)
    P_sar = np.zeros((n, patch, patch), np.uint8)
    P_mask = np.zeros((n, patch, patch), np.uint8)
    win = max(8, int(round(patch * target_res / res)))
    for i, b in enumerate(blds):
        P_opt[i] = cut(opt, b['rc'], b['cc'], win, patch)
        P_sar[i] = cut(sar, b['rc'], b['cc'], win, patch)
        m = (comp == b['k']).astype(np.uint8)
        P_mask[i] = cut(m, b['rc'], b['cc'], win, patch, nearest=True)
    return blds, P_opt, P_sar, P_mask


def pack_mask(m):
    """Pack binary masks into bits."""
    return np.packbits(m.astype(bool), axis=-1)


def unpack_mask(mp, patch):
    return np.unpackbits(mp, axis=-1)[..., :patch]


def build_group(tiles_df, out_dir, group, path_cols=('pre_path', 'post_path', 'label_path'),
                patch=PATCH, log_every=50):
    """Write patch arrays and metadata for one event/split group."""
    import pandas as pd
    from numpy.lib.format import open_memmap
    os.makedirs(out_dir, exist_ok=True)
    n_total = int(tiles_df['n_buildings'].sum())
    A_opt = open_memmap(f'{out_dir}/{group}_opt.npy', 'w+', np.uint8, (n_total, patch, patch, 3))
    A_sar = open_memmap(f'{out_dir}/{group}_sar.npy', 'w+', np.uint8, (n_total, patch, patch))
    A_msk = open_memmap(f'{out_dir}/{group}_mask.npy', 'w+', np.uint8, (n_total, patch, patch // 8))
    meta, pos = [], 0
    for i, t in enumerate(tiles_df.itertuples(index=False)):
        opt, sar, lab, res = read_tile(*(getattr(t, c) for c in path_cols))
        blds, po, ps, pm = tile_patches(opt, sar, lab, res, patch)
        assert len(blds) == t.n_buildings, f'{t.tile}: {len(blds)} buildings vs manifest {t.n_buildings}'
        n = len(blds)
        A_opt[pos:pos + n], A_sar[pos:pos + n], A_msk[pos:pos + n] = po, ps, pack_mask(pm)
        for j, b in enumerate(blds):
            meta.append(dict(row=pos + j, bid=f'{t.tile}_{j:04d}', tile=t.tile, event=t.event,
                             split=t.split, label=b['cls'] - 1, area_px=b['area_px'],
                             purity=round(b['purity'], 4), res_m=res,
                             opt_zero_frac=round(float((po[j].max(axis=-1) == 0).mean()), 4),
                             sar_zero_frac=round(float((ps[j] == 0).mean()), 4)))
        pos += n
        if log_every and i % log_every == 0:
            print(f'  {group}: tile {i + 1}/{len(tiles_df)}, {pos}/{n_total} buildings')
    assert pos == n_total
    A_opt.flush(); A_sar.flush(); A_msk.flush()
    del A_opt, A_sar, A_msk
    meta = pd.DataFrame(meta)
    meta.to_csv(f'{out_dir}/{group}_meta.csv', index=False)
    return meta
