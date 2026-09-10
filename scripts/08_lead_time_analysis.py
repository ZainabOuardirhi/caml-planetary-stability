import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from caml.analysis.lead_time import add_early_late_groups, lead_time_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        default="results/generated/matched_horizon/matched_horizon_predictions.csv",
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.predictions)

    pairwise = frame[
        (frame["label"] == 0)
        & (frame["dl_prediction"] == 0)
        & frame["t_megno_time_full"].notna()
    ].copy()

    pairwise["lead_time"] = (
        pairwise["t_megno_time_full"] - pairwise["t_dl_time"]
    )

    grouped, q1, q2 = add_early_late_groups(
        pairwise, time_col="t_megno_time_full"
    )

    out = Path("results/generated/timing")
    out.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(out / "pairwise_timing.csv", index=False)

    summary = lead_time_summary(pairwise)
    pd.DataFrame([summary]).to_csv(out / "timing_summary.csv", index=False)

    extremes = grouped[grouped["instability_group"].isin(["Early", "Late"])]
    regime_summary = (
        extremes.groupby("instability_group")
        .agg(
            N=("lead_time", "size"),
            median_lead=("lead_time", "median"),
            mean_lead=("lead_time", "mean"),
            dl_earlier_pct=("lead_time", lambda x: 100 * (x > 0).mean()),
            megno_earlier_pct=("lead_time", lambda x: 100 * (x < 0).mean()),
        )
        .reset_index()
    )
    regime_summary.to_csv(out / "early_late_summary.csv", index=False)

    print(f"Early boundary: {q1:.2f} years")
    print(f"Late boundary: {q2:.2f} years")
    print(pd.DataFrame([summary]).to_string(index=False))
    print(regime_summary.to_string(index=False))


if __name__ == "__main__":
    main()
