"""Project-wide paths and constants."""
import os

PROJECT_DIR = os.environ.get('BRIGHT_PROJECT_DIR', '/content/drive/MyDrive/DL_BRIGHT_Project')
LOCAL_RAW = '/content/bright_raw'
LOCAL_PATCHES = '/content/patches'
HF_REPO = 'Kullervo/BRIGHT'
GITHUB_REPO = 'https://github.com/ChenHongruixuan/BRIGHT'

# The model uses class index = label value - 1.
CLASS_NAMES = ['intact', 'damaged', 'destroyed']
CLASS_COLORS = ['#4C9A2A', '#F2A541', '#C0392B']

EVENT_KEYWORDS = {'turkey': 'target', 'haiti': 'source', 'morocco': 'source', 'noto': 'source'}

MIN_PIXELS = 20
TARGET_RES = 0.5       # metres per pixel after resampling
PATCH = 96
SEEDS = [13, 42, 2026]


def sub(*parts):
    """Path inside PROJECT_DIR (parent folder created)."""
    p = os.path.join(PROJECT_DIR, *parts)
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p


def dirs():
    """Create the standard project folders."""
    names = ['manifests', 'patches', 'audit', 'runs', 'results', 'figures', 'demo_tiles']
    return {n: sub(n) for n in names}
