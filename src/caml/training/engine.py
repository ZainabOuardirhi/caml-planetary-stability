import random

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    losses = []
    logits_all = []
    targets_all = []

    for x, y, mask in loader:
        x = x.to(device)
        y = y.to(device)
        mask = mask.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        logits = model(x, key_padding_mask=mask)
        loss = criterion(logits, y)

        if training:
            loss.backward()
            optimizer.step()

        losses.append(float(loss.detach().cpu()))
        logits_all.append(logits.detach().cpu())
        targets_all.append(y.detach().cpu())

    logits = torch.cat(logits_all).numpy()
    targets = torch.cat(targets_all).numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))

    auc = roc_auc_score(targets, probs) if len(np.unique(targets)) == 2 else np.nan
    return float(np.mean(losses)), float(auc)


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    device,
    epochs=150,
    learning_rate=1e-4,
    weight_decay=1e-4,
    checkpoint_path=None,
):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs),
    )

    best_auc = -np.inf
    history = []

    for epoch in range(1, epochs + 1):
        train_loss, train_auc = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_auc = run_epoch(
            model, val_loader, criterion, device, optimizer=None
        )
        scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_auc": train_auc,
                "val_loss": val_loss,
                "val_auc": val_auc,
            }
        )

        if val_auc > best_auc:
            best_auc = val_auc
            if checkpoint_path is not None:
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "val_auc": best_auc,
                        "epoch": epoch,
                    },
                    checkpoint_path,
                )

    return history
