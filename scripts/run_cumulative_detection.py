import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from caml_stability.data import (
    MASS_COLS,
    extract_rid,
    parquet_path,
    prepare_sequence,
)
from caml_stability.evaluation import (
    first_megno_crossing_time,
    megno_prediction_within_horizon,
    predict_first_horizon,
    predict_p_unstable_at_lengths,
)
from caml_stability.model import StabilityTransformerWithAttn


UNSTABLE = 0
STABLE = 1
WINDOW_SIZE = 128
STABILITY_THRESHOLD = 0.897767
UNSTABILITY_BOUNDARY = 1.0 - STABILITY_THRESHOLD
MEGNO_THRESHOLD = 3.0


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_metadata(cfg):
    labels = pd.read_csv(cfg["labels_path"])[
        ["runstring", "charline_stability"]
    ].dropna()

    labels["rid"] = labels["runstring"].apply(extract_rid).astype(int)

    masses = pd.read_csv(cfg["masses_csv_path"])
    masses = masses[
        masses["runstring"].astype(str).str.match(r"^\d+\.bin$")
    ].copy()
    masses["rid"] = masses["runstring"].apply(extract_rid).astype(int)

    metadata = labels.merge(
        masses[["rid"] + MASS_COLS],
        on="rid",
        how="left",
    )
    metadata = metadata.dropna(subset=MASS_COLS).reset_index(drop=True)

    metadata["parquet_exists"] = metadata["runstring"].apply(
        lambda value: parquet_path(value, cfg["parquet_dir"]).exists()
    )
    metadata = metadata[metadata["parquet_exists"]].copy()

    train = metadata.sample(frac=0.8, random_state=123)
    rest = metadata.drop(train.index).reset_index(drop=True)
    val = rest.sample(frac=0.5, random_state=456)
    test = rest.drop(val.index).reset_index(drop=True)

    train = train.reset_index(drop=True)
    val = val.reset_index(drop=True)
    test = test.reset_index(drop=True)

    mass_mean = metadata[MASS_COLS].mean().to_numpy(np.float32)
    mass_std = metadata[MASS_COLS].std().to_numpy(np.float32)

    return metadata, train, val, test, mass_mean, mass_std


def load_model(cfg, device):
    model = StabilityTransformerWithAttn(
        input_dim=23,
        model_dim=128,
        n_heads=4,
        n_layers=4,
        ff_dim=256,
        p_drop=0.1,
    ).to(device)

    checkpoint = torch.load(
        cfg["checkpoint_path"],
        map_location=device,
    )
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        checkpoint = checkpoint["model_state"]
    model.load_state_dict(checkpoint)
    model.eval()
    return model

import matplotlib.pyplot as plt


YEARS_PER_TIMESTEP = 100
TIME_GRID = np.arange(12_800, 100_000, 1_000)
TIME_GRID = np.append(TIME_GRID, 100_000)
LENGTH_GRID = (TIME_GRID / YEARS_PER_TIMESTEP).astype(int)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg.get("results_dir", "./results/generated"))
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, _, test_df, mass_mean, mass_std = build_metadata(cfg)
    model = load_model(cfg, device)

    unstable_test = test_df[
        test_df["charline_stability"].astype(int) == UNSTABLE
    ].copy()

    rows = []

    for _, row in tqdm(
        unstable_test.iterrows(),
        total=len(unstable_test),
        desc="Cumulative detection",
    ):
        raw = pq.read_table(
            parquet_path(row["runstring"], cfg["parquet_dir"]),
            memory_map=True,
        ).to_pandas()

        if len(raw) == 0:
            rows.append(
                {
                    "runstring": row["runstring"],
                    "T": 0,
                    "t_dl": np.nan,
                    "t_megno": np.nan,
                }
            )
            continue

        x_np, times, megno = prepare_sequence(
            raw,
            row[MASS_COLS].to_numpy(np.float32),
            mass_mean,
            mass_std,
        )

        t_megno = first_megno_crossing_time(
            megno,
            times,
            threshold=MEGNO_THRESHOLD,
        )

        t_dl = np.nan

        if len(x_np) < WINDOW_SIZE:
            p_unstable = predict_first_horizon(
                model,
                x_np,
                device,
                window_size=WINDOW_SIZE,
            )
            if p_unstable > UNSTABILITY_BOUNDARY:
                t_dl = float(times[-1])
        else:
            valid = LENGTH_GRID <= len(x_np)
            lengths = LENGTH_GRID[valid]
            eval_times = TIME_GRID[valid]

            scores = predict_p_unstable_at_lengths(
                model,
                x_np,
                lengths,
                device,
                window_size=WINDOW_SIZE,
            )
            hits = np.where(scores > UNSTABILITY_BOUNDARY)[0]
            if len(hits):
                t_dl = float(eval_times[int(hits[0])])

        rows.append(
            {
                "runstring": row["runstring"],
                "T": len(x_np),
                "t_dl": t_dl,
                "t_megno": t_megno,
            }
        )

    detections = pd.DataFrame(rows)
    detections.to_csv(out_dir / "cumulative_detection_times.csv", index=False)

    population = detections[detections["T"] > 0].copy()
    denominator = len(population)

    curve_rows = []
    for tau in TIME_GRID:
        dl_count = int(
            (
                population["t_dl"].notna()
                & (population["t_dl"] <= tau)
            ).sum()
        )
        megno_count = int(
            (
                population["t_megno"].notna()
                & (population["t_megno"] <= tau)
            ).sum()
        )
        curve_rows.append(
            {
                "time_years": int(tau),
                "dl_count": dl_count,
                "megno_count": megno_count,
                "dl_fraction": dl_count / denominator,
                "megno_fraction": megno_count / denominator,
            }
        )

    curve = pd.DataFrame(curve_rows)
    curve.to_csv(out_dir / "cumulative_detection_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(
        curve["time_years"],
        curve["dl_fraction"],
        linewidth=2.2,
        drawstyle="steps-post",
        label="Transformer",
    )
    ax.plot(
        curve["time_years"],
        curve["megno_fraction"],
        linewidth=2.2,
        drawstyle="steps-post",
        label="MEGNO",
    )
    ax.set_xlim(12_800, 100_000)
    ax.set_ylim(0, 1)

    ticks = np.unique(
        np.concatenate(
            [
                np.array([12_800]),
                np.arange(20_000, 100_001, 10_000),
            ]
        )
    )
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(x):,}" for x in ticks])

    ax.set_xlabel("Time [years]")
    ax.set_ylabel("Fraction of true unstable systems detected")
    ax.set_title("Cumulative instability detection")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        out_dir / "cumulative_instability_detection.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(curve.head())
    print(curve.tail())


if __name__ == "__main__":
    main()
