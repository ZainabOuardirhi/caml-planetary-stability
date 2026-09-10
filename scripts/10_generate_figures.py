from pathlib import Path

import pandas as pd

from caml.plots.temporal import (
    plot_cumulative,
    plot_lead_histogram,
    plot_timing_hexbin,
)


def main():
    out = Path("results/generated/figures")
    out.mkdir(parents=True, exist_ok=True)

    cumulative = Path("results/generated/cumulative/cumulative_curve.csv")
    if cumulative.exists():
        curve = pd.read_csv(cumulative)
        plot_cumulative(curve, out / "cumulative_instability_detection.png")

    timing = Path("results/generated/timing/pairwise_timing.csv")
    if timing.exists():
        frame = pd.read_csv(timing)
        plot_lead_histogram(frame, out / "lead_time_histogram.png")
        plot_timing_hexbin(
            frame,
            dl_col="t_dl_time",
            megno_col="t_megno_time_full",
            output=out / "timing_hexbin.png",
        )


if __name__ == "__main__":
    main()
