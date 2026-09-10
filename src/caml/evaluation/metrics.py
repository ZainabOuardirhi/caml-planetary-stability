import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def stable_probability(logits):
    return 1.0 / (1.0 + np.exp(-np.asarray(logits)))


def unstable_probability_from_stable(p_stable):
    return 1.0 - np.asarray(p_stable)


def find_best_stable_f1_threshold(targets, p_stable):
    precision, recall, thresholds = precision_recall_curve(targets, p_stable)
    f1 = 2.0 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-9
    )
    idx = int(np.argmax(f1))
    return float(thresholds[idx])


def classification_summary(targets, p_stable, threshold):
    targets = np.asarray(targets).astype(int)
    p_stable = np.asarray(p_stable, dtype=float)
    pred = (p_stable >= threshold).astype(int)

    return {
        "accuracy": float(accuracy_score(targets, pred)),
        "roc_auc_stable": float(roc_auc_score(targets, p_stable)),
        "ap_stable": float(average_precision_score(targets, p_stable)),
        "confusion_matrix": confusion_matrix(targets, pred, labels=[0, 1]),
    }


def instability_auc(labels, p_unstable):
    y = (np.asarray(labels).astype(int) == 0).astype(int)
    return float(roc_auc_score(y, np.asarray(p_unstable, dtype=float)))
