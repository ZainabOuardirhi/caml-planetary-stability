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

from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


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

    rows = []

    for _, row in tqdm(
        test_df.iterrows(),
        total=len(test_df),
        desc="Matched-horizon evaluation",
    ):
        raw = pq.read_table(
            parquet_path(row["runstring"], cfg["parquet_dir"]),
            memory_map=True,
        ).to_pandas()

        if len(raw) == 0:
            continue

        x_np, times, megno = prepare_sequence(
            raw,
            row[MASS_COLS].to_numpy(np.float32),
            mass_mean,
            mass_std,
        )

        p_unstable = predict_first_horizon(
            model,
            x_np,
            device,
            window_size=WINDOW_SIZE,
        )
        p_stable = 1.0 - p_unstable

        dl_prediction = (
            STABLE
            if p_stable >= STABILITY_THRESHOLD
            else UNSTABLE
        )

        length = min(len(x_np), WINDOW_SIZE)
        megno_prediction = megno_prediction_within_horizon(
            megno,
            length,
            threshold=MEGNO_THRESHOLD,
        )
        observed_megno = np.asarray(megno)[:length]
        max_megno = (
            float(np.nanmax(observed_megno))
            if len(observed_megno) and not np.all(np.isnan(observed_megno))
            else np.nan
        )

        rows.append(
            {
                "runstring": row["runstring"],
                "label": int(row["charline_stability"]),
                "T": len(x_np),
                "p_stable": p_stable,
                "p_unstable": p_unstable,
                "dl_prediction": dl_prediction,
                "megno_prediction": megno_prediction,
                "max_megno_observed": max_megno,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "matched_horizon_predictions.csv", index=False)

    for name, col in [
        ("Transformer", "dl_prediction"),
        ("MEGNO", "megno_prediction"),
    ]:
        cm = confusion_matrix(
            df["label"],
            df[col],
            labels=[UNSTABLE, STABLE],
        )
        acc = accuracy_score(df["label"], df[col])
        print(f"\n{name}")
        print(cm)
        print(f"Accuracy: {acc:.4f}")

    y_unstable = (df["label"].astype(int) == UNSTABLE).astype(int)
    auc_dl = roc_auc_score(y_unstable, df["p_unstable"])
    valid_megno = df["max_megno_observed"].notna()
    auc_megno = roc_auc_score(
        y_unstable[valid_megno],
        df.loc[valid_megno, "max_megno_observed"],
    )
    print(f"\nTransformer ROC-AUC (unstable positive): {auc_dl:.4f}")
    print(f"MEGNO ROC-AUC (max observed MEGNO): {auc_megno:.4f}")


if __name__ == "__main__":
    main()
