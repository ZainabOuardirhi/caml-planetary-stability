import numpy as np
import pandas as pd


def make_time_grid(start=12_800, stop=100_000, step=1_000):
    grid = np.arange(start, stop, step, dtype=int)
    if len(grid) == 0 or grid[-1] != stop:
        grid = np.append(grid, stop)
    return grid


def cumulative_curve(dl_times, megno_times, time_grid, denominator=None):
    dl_times = pd.Series(dl_times)
    megno_times = pd.Series(megno_times)

    if denominator is None:
        denominator = len(dl_times)

    rows = []
    for tau in time_grid:
        dl_count = int((dl_times.notna() & (dl_times <= tau)).sum())
        megno_count = int((megno_times.notna() & (megno_times <= tau)).sum())
        rows.append(
            {
                "time_years": int(tau),
                "dl_count": dl_count,
                "megno_count": megno_count,
                "dl_fraction": dl_count / denominator,
                "megno_fraction": megno_count / denominator,
            }
        )
    return pd.DataFrame(rows)
