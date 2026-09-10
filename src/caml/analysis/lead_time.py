import numpy as np
import pandas as pd


def pairwise_unstable_population(
    frame,
    label_col="label",
    dl_prediction_col="dl_prediction",
    megno_time_col="t_megno_time",
    dl_time_col="t_dl_time",
):
    out = frame[
        (frame[label_col] == 0)
        & (frame[dl_prediction_col] == 0)
        & frame[megno_time_col].notna()
        & frame[dl_time_col].notna()
    ].copy()

    out["lead_time"] = (
        out[megno_time_col] - out[dl_time_col]
    )
    return out


def lead_time_summary(frame):
    lead = frame["lead_time"]
    return {
        "n": len(frame),
        "dl_earlier": int((lead > 0).sum()),
        "dl_earlier_pct": float(100 * (lead > 0).mean()),
        "megno_earlier": int((lead < 0).sum()),
        "megno_earlier_pct": float(100 * (lead < 0).mean()),
        "same_time": int(np.isclose(lead, 0).sum()),
        "median_lead": float(lead.median()),
        "mean_lead": float(lead.mean()),
    }


def add_early_late_groups(frame, time_col="t_megno_time"):
    out = frame.copy()
    q1 = out[time_col].quantile(1 / 3)
    q2 = out[time_col].quantile(2 / 3)

    out["instability_group"] = np.select(
        [out[time_col] <= q1, out[time_col] > q2],
        ["Early", "Late"],
        default="Mid",
    )
    return out, float(q1), float(q2)
