import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from tqdm.auto import tqdm

from _common import (
    MASS_COLS,
    RUNSTRING_COL,
    load_paths,
    prepare_metadata,
    load_selected_model,
    runstring_to_parquet_path,
    prepare_sequence,
)
from caml.analysis.prefix import summarize_prefix_predictions
from caml.evaluation.inference import predict_p_stable_padded


PREFIX_LENGTHS = [1, 5, 10, 20, 30, 40, 50, 64, 80, 96, 112, 128]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_paths(args.config)
    _, _, _, val, _, mass_mean, mass_std = prepare_metadata(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_selected_model(cfg, device)

    rows = []
    for _, row in tqdm(val.iterrows(), total=len(val), desc="Prefix reliability"):
        raw = pq.read_table(
            runstring_to_parquet_path(row[RUNSTRING_COL], cfg["parquet_dir"]),
            memory_map=True,
        ).to_pandas()
        if len(raw) == 0:
            continue

        x, _, _ = prepare_sequence(
            raw,
            row[MASS_COLS].to_numpy(np.float32),
            mass_mean,
            mass_std,
        )

        for length in PREFIX_LENGTHS:
            if len(x) < length:
                continue
            p_stable = predict_p_stable_padded(
                model,
                x[:length],
                device,
                window_size=128,
            )
            rows.append(
                {
                    "runstring": row[RUNSTRING_COL],
                    "label": int(row["charline_stability"]),
                    "prefix_len": length,
                    "p_unstable": 1.0 - p_stable,
                }
            )

    out = Path("results/generated/prefix")
    out.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(out / "prefix_predictions.csv", index=False)
    summarize_prefix_predictions(frame).to_csv(
        out / "prefix_summary.csv", index=False
    )


if __name__ == "__main__":
    main()
