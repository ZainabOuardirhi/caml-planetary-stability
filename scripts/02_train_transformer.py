import argparse
from pathlib import Path

import pandas as pd
import torch

from _common import (
    REPORT_TEMPORAL_FEATURES,
    load_paths,
    prepare_metadata,
    build_selected_model,
)
from caml.data.dataset import ParquetWindowDataset, make_loader
from caml.training.engine import seed_everything, train_model
from caml.training.losses import weighted_bce


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args()

    cfg = load_paths(args.config)
    _, _, train, val, _, mass_mean, mass_std = prepare_metadata(cfg)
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

    model = build_selected_model(device)

    n_stable = int((train["charline_stability"] == 1).sum())
    n_unstable = int((train["charline_stability"] == 0).sum())
    pos_weight = n_unstable / max(n_stable, 1)
    criterion = weighted_bce(pos_weight=pos_weight, device=device)

    out = Path("results/generated/training")
    out.mkdir(parents=True, exist_ok=True)
    ckpt = Path("checkpoints/Megno-Lyapunov_TransformerAttn_retrained.pt")

    history = train_model(
        model,
        train_loader,
        val_loader,
        criterion,
        device,
        epochs=args.epochs,
        checkpoint_path=ckpt,
    )
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)


if __name__ == "__main__":
    main()
