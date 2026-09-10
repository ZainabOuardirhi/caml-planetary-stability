from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from tqdm.auto import tqdm

from caml.constants import (
    BASE_FEATURES,
    LABEL_COL,
    MASS_COLS,
    MEGNO_THRESHOLD,
    REPORT_TEMPORAL_FEATURES,
    RUNSTRING_COL,
    STABILITY_THRESHOLD,
    STABLE,
    UNSTABILITY_THRESHOLD,
    UNSTABLE,
    WINDOW_SIZE,
    YEARS_PER_TIMESTEP,
)
from caml.analysis.cumulative import cumulative_curve, make_time_grid
from caml.analysis.lead_time import add_early_late_groups, lead_time_summary
from caml.analysis.prefix import summarize_prefix_predictions
from caml.data.dataset import ParquetWindowDataset, make_loader
from caml.data.io import (
    filter_existing_parquets,
    load_labels,
    load_masses,
    merge_metadata,
    runstring_to_parquet_path,
)
from caml.data.preprocessing import fit_mass_scaler, prepare_sequence
from caml.data.splits import deterministic_split
from caml.evaluation.inference import (
    first_megno_crossing,
    load_checkpoint,
    megno_prediction,
    predict_p_stable_padded,
    predict_p_unstable_latest_windows,
)
from caml.models.baselines import GRUClassifier, InceptionTimeClassifier, TCNClassifier
from caml.models.transformer import StabilityTransformer, StabilityTransformerWithAttention
from caml.training.engine import seed_everything, train_model
from caml.training.losses import weighted_bce


def load_paths(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def prepare_metadata(config_path):
    cfg = load_paths(config_path)
    labels = load_labels(cfg["labels_path"])
    masses = load_masses(cfg["masses_path"])
    metadata = merge_metadata(labels, masses)
    metadata, missing = filter_existing_parquets(metadata, cfg["parquet_dir"])
    mass_mean, mass_std = fit_mass_scaler(metadata)
    train, val, test = deterministic_split(metadata)
    return cfg, metadata, missing, train, val, test, mass_mean, mass_std


def dataset_overview(config_path):
    cfg, metadata, missing, train, val, test, mass_mean, mass_std = prepare_metadata(config_path)
    rows = []
    for name, frame in [("train", train), ("validation", val), ("test", test)]:
        rows.append(
            {
                "split": name,
                "systems": len(frame),
                "unstable": int((frame[LABEL_COL] == UNSTABLE).sum()),
                "stable": int((frame[LABEL_COL] == STABLE).sum()),
            }
        )
    return pd.DataFrame(rows), metadata, missing


def build_selected_model(device):
    return StabilityTransformerWithAttention(
        input_dim=23,
        model_dim=128,
        n_heads=4,
        n_layers=4,
        ff_dim=256,
        p_drop=0.1,
    ).to(device)


def load_selected_model(config_path, device=None):
    cfg = load_paths(config_path)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_selected_model(device)
    load_checkpoint(model, cfg["checkpoint_path"], device)
    model.eval()
    return model, device


def train_selected_transformer(config_path, epochs=150, output_dir="results/generated/training"):
    cfg, _, _, train, val, _, mass_mean, mass_std = prepare_metadata(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(42)

    train_ds = ParquetWindowDataset(
        train,
        cfg["parquet_dir"],
        mass_mean,
        mass_std,
        REPORT_TEMPORAL_FEATURES,
        random_window=True,
    )
    val_ds = ParquetWindowDataset(
        val,
        cfg["parquet_dir"],
        mass_mean,
        mass_std,
        REPORT_TEMPORAL_FEATURES,
        random_window=False,
    )

    train_loader = make_loader(train_ds, batch_size=16, shuffle=True)
    val_loader = make_loader(val_ds, batch_size=16, shuffle=False)

    n_stable = int((train[LABEL_COL] == STABLE).sum())
    n_unstable = int((train[LABEL_COL] == UNSTABLE).sum())
    criterion = weighted_bce(
        pos_weight=n_unstable / max(n_stable, 1),
        device=device,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "transformer_attn_best.pt"

    model = build_selected_model(device)
    history = train_model(
        model,
        train_loader,
        val_loader,
        criterion,
        device,
        epochs=epochs,
        checkpoint_path=ckpt,
    )
    history = pd.DataFrame(history)
    history.to_csv(out / "training_history.csv", index=False)
    return history, ckpt


def run_builtin_benchmark(config_path, epochs=150, output_dir="results/generated/benchmark"):
    cfg, _, _, train, val, _, mass_mean, mass_std = prepare_metadata(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = ParquetWindowDataset(
        train, cfg["parquet_dir"], mass_mean, mass_std,
        REPORT_TEMPORAL_FEATURES, random_window=True
    )
    val_ds = ParquetWindowDataset(
        val, cfg["parquet_dir"], mass_mean, mass_std,
        REPORT_TEMPORAL_FEATURES, random_window=False
    )
    train_loader = make_loader(train_ds, batch_size=16, shuffle=True)
    val_loader = make_loader(val_ds, batch_size=16, shuffle=False)

    n_stable = int((train[LABEL_COL] == STABLE).sum())
    n_unstable = int((train[LABEL_COL] == UNSTABLE).sum())
    criterion = weighted_bce(
        pos_weight=n_unstable / max(n_stable, 1),
        device=device,
    )

    models = {
        "TCN": TCNClassifier(input_dim=23),
        "GRU": GRUClassifier(input_dim=23),
        "InceptionTime": InceptionTimeClassifier(input_dim=23),
        "Transformer": StabilityTransformer(input_dim=23),
        "Transformer + Attention": StabilityTransformerWithAttention(input_dim=23),
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, model in models.items():
        seed_everything(42)
        model = model.to(device)
        history = pd.DataFrame(
            train_model(
                model,
                train_loader,
                val_loader,
                criterion,
                device,
                epochs=epochs,
                checkpoint_path=out / f"{name.lower().replace(' ', '_').replace('+', 'plus')}_best.pt",
            )
        )
        history.to_csv(out / f"{name.lower().replace(' ', '_').replace('+', 'plus')}_history.csv", index=False)
        best = history.loc[history["val_auc"].idxmax()]
        rows.append(
            {
                "model": name,
                "best_epoch": int(best["epoch"]),
                "val_auc": float(best["val_auc"]),
                "val_loss": float(best["val_loss"]),
            }
        )

    summary = pd.DataFrame(rows).sort_values("val_auc", ascending=False)
    summary.to_csv(out / "benchmark_summary.csv", index=False)
    return summary


def run_chaos_ablation(config_path, ablation_config="configs/ablation.yaml", epochs=150,
                       output_dir="results/generated/ablation"):
    cfg, _, _, train, val, _, mass_mean, mass_std = prepare_metadata(config_path)
    with open(ablation_config, "r", encoding="utf-8") as f:
        feature_sets = yaml.safe_load(f)["feature_sets"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_stable = int((train[LABEL_COL] == STABLE).sum())
    n_unstable = int((train[LABEL_COL] == UNSTABLE).sum())
    criterion = weighted_bce(
        pos_weight=n_unstable / max(n_stable, 1),
        device=device,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    for name, chaos in feature_sets.items():
        features = BASE_FEATURES + list(chaos)
        input_dim = len(features) + 3

        train_ds = ParquetWindowDataset(
            train, cfg["parquet_dir"], mass_mean, mass_std,
            features, random_window=True
        )
        val_ds = ParquetWindowDataset(
            val, cfg["parquet_dir"], mass_mean, mass_std,
            features, random_window=False
        )

        train_loader = make_loader(train_ds, batch_size=16, shuffle=True)
        val_loader = make_loader(val_ds, batch_size=16, shuffle=False)

        seed_everything(42)
        model = StabilityTransformerWithAttention(input_dim=input_dim).to(device)

        history = pd.DataFrame(
            train_model(
                model,
                train_loader,
                val_loader,
                criterion,
                device,
                epochs=epochs,
                checkpoint_path=out / f"{name}_best.pt",
            )
        )
        best = history.loc[history["val_auc"].idxmax()]
        rows.append(
            {
                "configuration": name,
                "val_auc": float(best["val_auc"]),
                "val_loss": float(best["val_loss"]),
            }
        )

    summary = pd.DataFrame(rows).sort_values("val_auc", ascending=False)
    summary.to_csv(out / "ablation_summary.csv", index=False)
    return summary


def run_prefix_reliability(
    config_path,
    prefix_lengths=(1, 5, 10, 20, 30, 40, 50, 64, 80, 96, 112, 128),
    output_dir="results/generated/prefix",
):
    cfg, _, _, _, val, _, mass_mean, mass_std = prepare_metadata(config_path)
    model, device = load_selected_model(config_path)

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

        for length in prefix_lengths:
            if len(x) < length:
                continue
            p_stable = predict_p_stable_padded(model, x[:length], device, window_size=WINDOW_SIZE)
            rows.append(
                {
                    "runstring": row[RUNSTRING_COL],
                    "label": int(row[LABEL_COL]),
                    "prefix_len": int(length),
                    "prefix_years": int(length) * YEARS_PER_TIMESTEP,
                    "p_stable": p_stable,
                    "p_unstable": 1.0 - p_stable,
                }
            )

    frame = pd.DataFrame(rows)
    summary = summarize_prefix_predictions(frame)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "prefix_predictions.csv", index=False)
    summary.to_csv(out / "prefix_summary.csv", index=False)
    return frame, summary


def run_matched_horizon(config_path, output_dir="results/generated/matched_horizon"):
    cfg, _, _, _, _, test, mass_mean, mass_std = prepare_metadata(config_path)
    model, device = load_selected_model(config_path)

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
        p_stable = predict_p_stable_padded(model, x[:length], device, window_size=WINDOW_SIZE)
        p_unstable = 1.0 - p_stable

        dl_prediction = STABLE if p_stable >= STABILITY_THRESHOLD else UNSTABLE
        megno_prediction_value = megno_prediction(megno, length, threshold=MEGNO_THRESHOLD)

        hits = np.where(np.asarray(megno) > MEGNO_THRESHOLD)[0]
        t_megno_full = float(times[int(hits[0])]) if len(hits) else np.nan

        rows.append(
            {
                "runstring": row[RUNSTRING_COL],
                "label": int(row[LABEL_COL]),
                "T": len(x),
                "n_used": length,
                "p_stable": p_stable,
                "p_unstable": p_unstable,
                "dl_prediction": dl_prediction,
                "megno_prediction": megno_prediction_value,
                "t_dl_time": float(times[length - 1]),
                "t_megno_time_full": t_megno_full,
                "max_megno_observed": float(np.nanmax(np.asarray(megno)[:length])),
            }
        )

    frame = pd.DataFrame(rows)
    metrics = []
    for method, col in [("Transformer", "dl_prediction"), ("MEGNO", "megno_prediction")]:
        metrics.append(
            {
                "method": method,
                "n": len(frame),
                "accuracy": float(accuracy_score(frame["label"], frame[col])),
                "confusion_matrix": confusion_matrix(frame["label"], frame[col], labels=[0, 1]).tolist(),
            }
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "matched_horizon_predictions.csv", index=False)
    pd.DataFrame(metrics).to_json(out / "classification_metrics.json", orient="records", indent=2)
    return frame, pd.DataFrame(metrics)


def auc_comparison(matched_horizon_predictions, output_path=None):
    frame = (
        pd.read_csv(matched_horizon_predictions)
        if isinstance(matched_horizon_predictions, (str, Path))
        else matched_horizon_predictions.copy()
    )
    y_unstable = (frame["label"] == UNSTABLE).astype(int)
    result = pd.DataFrame(
        {
            "method": ["Transformer", "MEGNO"],
            "roc_auc": [
                roc_auc_score(y_unstable, frame["p_unstable"]),
                roc_auc_score(y_unstable, frame["max_megno_observed"]),
            ],
        }
    )
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_path, index=False)
    return result


def lead_time_analysis(matched_horizon_predictions, output_dir="results/generated/timing"):
    frame = (
        pd.read_csv(matched_horizon_predictions)
        if isinstance(matched_horizon_predictions, (str, Path))
        else matched_horizon_predictions.copy()
    )
    pairwise = frame[
        (frame["label"] == UNSTABLE)
        & (frame["dl_prediction"] == UNSTABLE)
        & frame["t_megno_time_full"].notna()
    ].copy()

    pairwise["lead_time"] = pairwise["t_megno_time_full"] - pairwise["t_dl_time"]
    grouped, q1, q2 = add_early_late_groups(pairwise, time_col="t_megno_time_full")

    summary = pd.DataFrame([lead_time_summary(pairwise)])
    regime_summary = (
        grouped[grouped["instability_group"].isin(["Early", "Late"])]
        .groupby("instability_group")
        .agg(
            N=("lead_time", "size"),
            median_lead=("lead_time", "median"),
            mean_lead=("lead_time", "mean"),
            dl_earlier_pct=("lead_time", lambda x: 100 * (x > 0).mean()),
            megno_earlier_pct=("lead_time", lambda x: 100 * (x < 0).mean()),
        )
        .reset_index()
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(out / "pairwise_timing.csv", index=False)
    summary.to_csv(out / "timing_summary.csv", index=False)
    regime_summary.to_csv(out / "early_late_summary.csv", index=False)
    return grouped, summary, regime_summary, (q1, q2)


def run_cumulative_detection(config_path, output_dir="results/generated/cumulative"):
    cfg, _, _, _, _, test, mass_mean, mass_std = prepare_metadata(config_path)
    test = test[test[LABEL_COL].astype(int) == UNSTABLE].copy()
    model, device = load_selected_model(config_path)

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

        t_megno = first_megno_crossing(megno, times, threshold=MEGNO_THRESHOLD)
        t_dl = np.nan

        if len(x) < WINDOW_SIZE:
            p_stable = predict_p_stable_padded(model, x, device, window_size=WINDOW_SIZE)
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
    curve = cumulative_curve(
        detections["t_dl"],
        detections["t_megno"],
        time_grid,
        denominator=len(detections),
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    detections.to_csv(out / "detection_times.csv", index=False)
    curve.to_csv(out / "cumulative_curve.csv", index=False)
    return detections, curve
