import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


def matched_horizon_metrics(
    labels,
    predictions,
    order=(0, 1),
):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=list(order),
        ),
    }


def cumulative_detection_curve(
    detection_times,
    time_grid,
    denominator=None,
):
    detection_times = pd.Series(detection_times)
    if denominator is None:
        denominator = len(detection_times)

    rows = []
    for tau in time_grid:
        count = int(
            (
                detection_times.notna()
                & (detection_times <= tau)
            ).sum()
        )
        rows.append(
            {
                "time_years": int(tau),
                "count": count,
                "fraction": count / denominator,
            }
        )
    return pd.DataFrame(rows)


def instability_auc(labels, scores):
    labels = np.asarray(labels)
    y = (labels == 0).astype(int)
    return float(roc_auc_score(y, np.asarray(scores)))
