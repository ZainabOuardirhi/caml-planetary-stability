import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from tqdm.auto import tqdm

from _common import (
    LABEL_COL,
    MASS_COLS,
    RUNSTRING_COL,
    UNSTABLE,
    UNSTABILITY_THRESHOLD,
    WINDOW_SIZE,
    YEARS_PER_TIMESTEP,
    load_paths,
    prepare_metadata,
    load_selected_model,
    runstring_to_parquet_path,
    prepare_sequence,
)
from caml.analysis.cumulative import cumulative_curve, make_time_grid
from caml.evaluation.inference import (
    first_megno_crossing,
    predict_p_stable_padded,
    predict_p_unstable_latest_windows,
)
from caml.plots.temporal import plot_cumulative


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_paths(args.config)
    _, _, _, _, test, mass_mean, mass_std = prepare_metadata(cfg)
    test = test[test[LABEL_COL].astype(int) == UNSTABLE].copy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_selected_model(cfg, device)

    time_grid = make_time_grid(12_800, 100_000, 1_000)
    length_grid = (time_grid / YEARS_PER_TIMESTEP).astype(int)

    rows = []

    for _, row in tqdm(test.iterrows(), total=len(test), desc="Cumulative detection"):
        raw = pq.read_table(
            runstring_to_parquet_path(row[RUNSTRING_COL], cfg["parquet_dir"]),
            memory_map=True,
        ).to_pandas()

        if len(raw) == 0:
            continue

        x, times, megno = prepare_sequence(
            raw,
            row[MASS_COLS].to_numpy(np.float32),
            mass_mean,
            mass_std,
        )

        t_megno = first_megno_crossing(megno, times, threshold=3.0)
        t_dl = np.nan

        if len(x) < WINDOW_SIZE:
            p_stable = predict_p_stable_padded(model, x, device)
            if (1.0 - p_stable) > UNSTABILITY_THRESHOLD:
                t_dl = float(times[-1])
        else:
            valid = length_grid <= len(x)
            lengths = length_grid[valid]
            eval_times = time_grid[valid]

            scores = predict_p_unstable_latest_windows(
                model, x, lengths, device, window_size=WINDOW_SIZE
            )
            hits = np.where(scores > UNSTABILITY_THRESHOLD)[0]
            if len(hits):
                t_dl = float(eval_times[int(hits[0])])

        rows.append(
            {
                "runstring": row[RUNSTRING_COL],
                "T": len(x),
                "t_dl": t_dl,
                "t_megno": t_megno,
            }
        )

    detections = pd.DataFrame(rows)
    out = Path("results/generated/cumulative")
    out.mkdir(parents=True, exist_ok=True)
    detections.to_csv(out / "detection_times.csv", index=False)

    curve = cumulative_curve(
        detections["t_dl"],
        detections["t_megno"],
        time_grid,
        denominator=len(detections),
    )
    curve.to_csv(out / "cumulative_curve.csv", index=False)

    plot_cumulative(
        curve,
        output=out / "cumulative_instability_detection.png",
    )
    print(curve.head().to_string(index=False))
    print(curve.tail().to_string(index=False))


if __name__ == "__main__":
    main()
