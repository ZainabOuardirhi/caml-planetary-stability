import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score


def summarize_prefix_predictions(frame):
    rows = []
    for prefix, group in frame.groupby("prefix_len"):
        y = group["label"].astype(int).to_numpy()
        p_u = group["p_unstable"].to_numpy(dtype=float)
        p_s = 1.0 - p_u
        pred = (p_s >= 0.5).astype(int)

        stable = group[group["label"] == 1]["p_unstable"]
        unstable = group[group["label"] == 0]["p_unstable"]

        rows.append(
            {
                "prefix_len": int(prefix),
                "prefix_years": int(prefix) * 100,
                "n_systems": len(group),
                "roc_auc_stable": roc_auc_score(y, p_s),
                "accuracy_at_0_5": accuracy_score(y, pred),
                "stable_median_p_unstable": stable.median(),
                "stable_q25_p_unstable": stable.quantile(0.25),
                "stable_q75_p_unstable": stable.quantile(0.75),
                "unstable_median_p_unstable": unstable.median(),
                "unstable_q25_p_unstable": unstable.quantile(0.25),
                "unstable_q75_p_unstable": unstable.quantile(0.75),
            }
        )

    return pd.DataFrame(rows).sort_values("prefix_len").reset_index(drop=True)
