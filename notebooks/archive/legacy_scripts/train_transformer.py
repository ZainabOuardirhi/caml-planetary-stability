from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from caml.config import load_config
from caml.data import (
    ParquetSequenceDataset,
    collate_pad,
    load_labels,
    merge_masses,
    stratified_split,
    mass_normalization_stats,
)
from caml.models import build_model
from caml.training import seed_all, build_loss, run_epoch

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="checkpoints/transformer_attn.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_all(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labels = load_labels(
        cfg["data"]["labels_path"],
        cfg["data"]["runstring_col"],
        cfg["data"]["label_col"],
    )
    df = merge_masses(
        labels,
        cfg["data"]["masses_path"],
        cfg["data"]["runstring_col"],
        cfg["data"]["mass_cols"],
    )
    train_df, val_df, test_df = stratified_split(
        df,
        label_col=cfg["data"]["label_col"],
        train_size=cfg["data"]["train_fraction"],
        val_size=cfg["data"]["val_fraction"],
        test_size=cfg["data"]["test_fraction"],
        random_state=cfg["seed"],
    )

    mass_mean, mass_std = mass_normalization_stats(
        train_df, cfg["data"]["mass_cols"]
    )
    features = cfg["features"]["base"] + cfg["features"]["chaos"]

    def make_loader(frame, shuffle):
        ds = ParquetSequenceDataset(
            frame,
            cfg["data"]["parquet_dir"],
            features,
            window_size=cfg["time"]["window_size"],
            runstring_col=cfg["data"]["runstring_col"],
            label_col=cfg["data"]["label_col"],
            mass_cols=cfg["data"]["mass_cols"],
            mass_mean=mass_mean,
            mass_std=mass_std,
            random_windows=shuffle,
        )
        return DataLoader(
            ds,
            batch_size=cfg["training"]["batch_size"],
            shuffle=shuffle,
            num_workers=cfg["training"]["num_workers"],
            collate_fn=lambda b: collate_pad(b, cfg["time"]["window_size"]),
        )

    train_loader = make_loader(train_df, True)
    val_loader = make_loader(val_df, False)

    input_dim = len(features) + len(cfg["data"]["mass_cols"])
    model = build_model("transformerattn", input_dim, cfg["model"]).to(device)

    pos_frac = float(train_df[cfg["data"]["label_col"]].mean())
    pos_weight = torch.tensor(
        (1.0 - pos_frac) / max(pos_frac, 1e-8),
        dtype=torch.float32,
        device=device,
    )
    criterion = build_loss(cfg, pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["training"]["epochs"],
        eta_min=cfg["training"]["learning_rate"] * 0.05,
    )

    best_auc = -np.inf
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        train_metrics = run_epoch(
            train_loader, model, criterion, device, optimizer=optimizer
        )
        val_metrics = run_epoch(
            val_loader, model, criterion, device, optimizer=None
        )
        scheduler.step()

        print(
            f"{epoch:03d} "
            f"train_auc={train_metrics['auc']:.4f} "
            f"val_auc={val_metrics['auc']:.4f} "
            f"val_ap={val_metrics['ap']:.4f} "
            f"val_acc={val_metrics['acc']:.4f}"
        )

        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "features": features,
                    "mass_mean": mass_mean,
                    "mass_std": mass_std,
                    "config": cfg,
                },
                output,
            )

    print(f"Best checkpoint saved to {output}")


if __name__ == "__main__":
    main()
