from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, log_loss,
                             matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score,
                             average_precision_score, confusion_matrix)


def expected_calibration_error(y, probability, bins=15):
    y = np.asarray(y, dtype=int)
    p = np.asarray(probability, dtype=float)
    confidence = np.maximum(p, 1 - p)
    prediction = (p >= .5).astype(int)
    edges = np.linspace(0., 1., bins + 1)
    ece = 0.
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = ((confidence >= lo) & (confidence < hi))
        if hi == 1.:
            mask |= confidence == 1.
        if mask.any():
            ece += mask.mean() * abs((prediction[mask] == y[mask]).mean() -
                                     confidence[mask].mean())
    return float(ece)


def relative_calibration_error(y, probability, bins=15):
    """Signed confidence minus accuracy over confidence bins."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(probability, dtype=float)
    confidence = np.maximum(p, 1 - p)
    prediction = (p >= .5).astype(int)
    edges = np.linspace(0., 1., bins + 1)
    rce = 0.
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = ((confidence >= lo) & (confidence < hi))
        if hi == 1.:
            mask |= confidence == 1.
        if mask.any():
            rce += mask.mean() * (confidence[mask].mean() -
                                  (prediction[mask] == y[mask]).mean())
    return float(rce)


def binary_metrics(y, probability, ece_bins=15):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(probability, dtype=float), 1e-7, 1 - 1e-7)
    pred = (p >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    confidence = np.maximum(p, 1 - p)
    incorrect = pred != y
    high = confidence >= .9
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")
    auprc = average_precision_score(y, p) if len(np.unique(y)) == 2 else float("nan")
    return {
        "acc": accuracy_score(y, pred),
        "bacc": balanced_accuracy_score(y, pred),
        "auc": auc, "auprc": auprc,
        "sen": tp / max(1, tp + fn), "spe": tn / max(1, tn + fp),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "ece": expected_calibration_error(y, p, ece_bins),
        "rce": relative_calibration_error(y, p, ece_bins),
        "nll": log_loss(y, np.column_stack((1 - p, p)), labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "high_conf_error": float(incorrect[high].mean()) if high.any() else 0.,
        "high_conf_coverage": float(high.mean()),
        "prob_std": float(p.std()),
        "positive_rate": float(pred.mean()),
        "single_class": int(pred.min() == pred.max()),
    }
