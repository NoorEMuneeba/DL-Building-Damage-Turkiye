"""Evaluation metrics (primary: macro-F1)."""
import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix, accuracy_score

from .config import CLASS_NAMES


def compute_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    out = {'macro_f1': float(f1_score(y_true, y_pred, labels=[0, 1, 2], average='macro', zero_division=0)),
           'accuracy': float(accuracy_score(y_true, y_pred)),
           'destroyed_recall': float(r[2]),
           'merged_damage_f1': float(f1_score(y_true > 0, y_pred > 0, zero_division=0)),
           'n': int(len(y_true)),
           'confusion': confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()}
    for c, name in enumerate(CLASS_NAMES):
        out[f'precision_{name}'] = float(p[c])
        out[f'recall_{name}'] = float(r[c])
        out[f'f1_{name}'] = float(f[c])
        out[f'support_{name}'] = int(s[c])
    return out
