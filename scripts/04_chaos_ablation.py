import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml

from _common import BASE_FEATURES, load_paths, prepare_metadata
from caml.data.dataset import ParquetWindowDataset, make_loader
from caml.models.transformer import StabilityTransformerWithAttention
from caml.training.engine import seed_everything, train_model
from caml.training.losses import weighted_bce


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ablation-config", default="configs/ablation.yaml")
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args()

    cfg = load_paths(args.config)
    with open(args.ablation_config, "r", encoding="utf-8") as f:
        feature_sets = yaml.safe_load(f)["feature_sets"]

    _, _, train, val, _, mass_mean, mass_std = prepare_metadata(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_stable = int((train["charline_stability"] == 1).sum())
    n_unstable = int((train["charline_stability"] == 0).sum())
    criterion = weighted_bce(
        pos_weight=n_unstable / max(n_stable, 1),
        device=device,
    )

    out = Path("results/generated/ablation")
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
                epochs=args.epochs,
                checkpoint_path=out / f"{name}_best.pt",
            )
        )
        history.to_csv(out / f"{name}_history.csv", index=False)
        best = history.loc[history["val_auc"].idxmax()]
        rows.append(
            {
                "configuration": name,
                "val_auc": float(best["val_auc"]),
                "val_loss": float(best["val_loss"]),
            }
        )

    pd.DataFrame(rows).to_csv(out / "ablation_summary.csv", index=False)


if __name__ == "__main__":
    main()
