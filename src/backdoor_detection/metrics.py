from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import auc, confusion_matrix, roc_curve


def binary_metrics(y_true: List[int], y_pred: List[int], y_score: List[float]) -> Dict[str, Any]:
    labels = [0, 1]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tn, fp, fn, tp = cm.ravel()
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    fpr_value = fp / max(fp + tn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    roc_auc = None
    if len(set(y_true)) == 2:
        curve_fpr, curve_tpr, _ = roc_curve(y_true, y_score)
        roc_auc = float(auc(curve_fpr, curve_tpr))
    return {
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "accuracy": float(accuracy),
        "recall": float(recall),
        "precision": float(precision),
        "fpr": float(fpr_value),
        "f1": float(f1),
        "auc": roc_auc,
        "score_mean": float(np.mean(y_score)) if y_score else 0.0,
    }

