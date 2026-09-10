import argparse
from pathlib import Path

import pandas as pd
import torch

from _common import REPORT_TEMPORAL_FEATURES, load_paths, prepare_metadata
from caml.data.dataset import ParquetWindowDataset, make_loader
from caml.models.baselines import TCNClassifier, GRUClassifier, InceptionTimeClassifier
from caml.models.transformer import StabilityTransformer, StabilityTransformerWithAttention
from caml.training.engine import seed_everything, train_model
from caml.training.losses import weighted_bce


def built_in_models(input_dim):
    return {
        "tcn": TCNClassifier(input_dim=input_dim),
        "gru": GRUClassifier(input_dim=input_dim),
        "inceptiontime": InceptionTimeClassifier(input_dim=input_dim),
        "transformer": StabilityTransformer(input_dim=input_dim),
        "transformer_attn": StabilityTransformerWithAttention(input_dim=input_dim),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument(
        "--models",
        nargs="*",
        default=["tcn", "gru", "inceptiontime", "transformer", "transformer_attn"],
    )
    args = parser.parse_args()

    cfg = load_paths(args.config)
    _, _, train, val, _, mass_mean, mass_std = prepare_metadata(cfg)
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

    n_stable = int((train["charline_stability"] == 1).sum())
    n_unstable = int((train["charline_stability"] == 0).sum())
    criterion = weighted_bce(
        pos_weight=n_unstable / max(n_stable, 1),
        device=device,
    )

    registry = built_in_models(input_dim=23)
    out = Path("results/generated/benchmark")
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in args.models:
        if name not in registry:
            raise ValueError(
                f"{name!r} is not a built-in model. "
                "External adapters are under src/caml/models/external/."
            )

        seed_everything(42)
        model = registry[name].to(device)
        history = train_model(
            model,
            train_loader,
            val_loader,
            criterion,
            device,
            epochs=args.epochs,
            checkpoint_path=out / f"{name}_best.pt",
        )
        hist = pd.DataFrame(history)
        hist.to_csv(out / f"{name}_history.csv", index=False)
        best = hist.loc[hist["val_auc"].idxmax()]
        rows.append(
            {
                "model": name,
                "best_epoch": int(best["epoch"]),
                "val_auc": float(best["val_auc"]),
                "val_loss": float(best["val_loss"]),
            }
        )

    pd.DataFrame(rows).to_csv(out / "benchmark_summary.csv", index=False)


if __name__ == "__main__":
    main()
