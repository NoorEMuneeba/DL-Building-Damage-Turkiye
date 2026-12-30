"""Tile ids, official splits and building extraction."""
import os
import re
import numpy as np
from scipy import ndimage

from .config import EVENT_KEYWORDS, MIN_PIXELS

STRUCT = np.ones((3, 3), dtype=int)


def tile_id(path):
    """File path -> tile id."""
    s = os.path.basename(path)
    s = re.sub(r'\.(tif|tiff|png)$', '', s)
    return re.sub(r'_(pre_disaster|post_disaster|building_damage)$', '', s)


def event_of(tid):
    """'<event>_<index>' -> '<event>'."""
    return tid.rsplit('_', 1)[0]


def role_of(event):
    """'target', 'source' or None for an event name."""
    e = event.lower()
    if 'earthquake' not in e:
        return None
    for key, role in EVENT_KEYWORDS.items():
        if key in e:
            return role
    return None


def read_split_file(path):
    """Tile ids in an official split file."""
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(tile_id(line.strip()))
    return out


def extract_buildings(lab, min_pixels=MIN_PIXELS):
    """Connected building components with majority class (components < MIN_PIXELS dropped)."""
    comp, n = ndimage.label(lab > 0, structure=STRUCT)
    out = []
    if n == 0:
        return comp, out
    for k, sl in enumerate(ndimage.find_objects(comp), start=1):
        if sl is None:
            continue
        m = comp[sl] == k
        area = int(m.sum())
        if area < min_pixels:
            continue
        counts = np.bincount(lab[sl][m].astype(np.int64), minlength=4)[1:4]
        cls = int(np.argmax(counts)) + 1
        r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        out.append(dict(k=k, cls=cls, purity=float(counts[cls - 1] / area), area_px=area,
                        r0=r0, r1=r1, c0=c0, c1=c1, rc=(r0 + r1) / 2.0, cc=(c0 + c1) / 2.0))
    return comp, out
