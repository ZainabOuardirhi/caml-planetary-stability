import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.metrics import accuracy_score, confusion_matrix
from tqdm.auto import tqdm

from _common import (
    LABEL_COL,
    MASS_COLS,
    RUNSTRING_COL,
    STABILITY_THRESHOLD,
    UNSTABLE,
    STABLE,
    WINDOW_SIZE,
    load_paths,
    prepare_metadata,
    load_selected_model,
    runstring_to_parquet_path,
    prepare_sequence,
)
from caml.evaluation.inference import predict_p_stable_padded, megno_prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_paths(args.config)
    _, _, _, _, test, mass_mean, mass_std = prepare_metadata(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_selected_model(cfg, device)

    rows = []

    for _, row in tqdm(test.iterrows(), total=len(test), desc="Matched horizon"):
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

        length = min(len(x), WINDOW_SIZE)
        p_stable = predict_p_stable_padded(model, x[:length], device)
        p_unstable = 1.0 - p_stable

        dl_pred = STABLE if p_stable >= STABILITY_THRESHOLD else UNSTABLE
        megno_pred = megno_prediction(megno, length, threshold=3.0)

        hits = np.where(np.asarray(megno) > 3.0)[0]
        t_megno_full = float(times[int(hits[0])]) if len(hits) else np.nan
        t_dl = float(times[length - 1])

        rows.append(
            {
                "runstring": row[RUNSTRING_COL],
                "label": int(row[LABEL_COL]),
                "T": len(x),
                "n_used": length,
                "p_stable": p_stable,
                "p_unstable": p_unstable,
                "dl_prediction": dl_pred,
                "megno_prediction": megno_pred,
                "t_dl_time": t_dl,
                "t_megno_time_full": t_megno_full,
                "max_megno_observed": float(np.nanmax(np.asarray(megno)[:length])),
            }
        )

    frame = pd.DataFrame(rows)
    out = Path("results/generated/matched_horizon")
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "matched_horizon_predictions.csv", index=False)

    for method, col in [
        ("Transformer", "dl_prediction"),
        ("MEGNO", "megno_prediction"),
    ]:
        cm = confusion_matrix(frame["label"], frame[col], labels=[0, 1])
        acc = accuracy_score(frame["label"], frame[col])
        print(f"\n{method}")
        print(cm)
        print(f"Accuracy: {acc:.6f}")


if __name__ == "__main__":
    main()
