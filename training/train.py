# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Training loop for EvilTwin (Mahix) Value Networks.
"""

from typing import Dict, List, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from neural.value.small_value_net import SmallValueNet
from training.dataset import ChessValueDataset


def evaluate_dataset(model: SmallValueNet, dataloader: DataLoader, criterion: nn.Module) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_abs_error = 0.0
    total_samples = 0

    with torch.no_grad():
        for x, y in dataloader:
            preds = model(x)
            loss = criterion(preds, y)
            total_loss += loss.item() * len(y)
            total_abs_error += torch.sum(torch.abs(preds - y)).item()
            total_samples += len(y)

    return {
        "loss": total_loss / max(1, total_samples),
        "mae": total_abs_error / max(1, total_samples),
    }


def train_value_network(
    model: SmallValueNet,
    train_dataset: ChessValueDataset,
    val_normal_dataset: Optional[ChessValueDataset] = None,
    val_adv_dataset: Optional[ChessValueDataset] = None,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    save_path: Optional[str] = None,
) -> Dict[str, List[float]]:
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_norm_loader = (
        DataLoader(val_normal_dataset, batch_size=batch_size, shuffle=False)
        if val_normal_dataset
        else None
    )
    val_adv_loader = (
        DataLoader(val_adv_dataset, batch_size=batch_size, shuffle=False)
        if val_adv_dataset
        else None
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    history = {
        "train_loss": [],
        "val_normal_loss": [],
        "val_normal_mae": [],
        "val_adv_loss": [],
        "val_adv_mae": [],
    }

    print(f"[Training] Starting {epochs} epochs (Train size: {len(train_dataset)})...")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for x, y in train_loader:
            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(y)
            total_samples += len(y)

        train_loss = running_loss / max(1, total_samples)
        history["train_loss"].append(train_loss)

        log_str = f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.5f}"

        if val_norm_loader:
            norm_metrics = evaluate_dataset(model, val_norm_loader, criterion)
            history["val_normal_loss"].append(norm_metrics["loss"])
            history["val_normal_mae"].append(norm_metrics["mae"])
            log_str += f" | Val Norm MAE: {norm_metrics['mae']:.4f}"

        if val_adv_loader:
            adv_metrics = evaluate_dataset(model, val_adv_loader, criterion)
            history["val_adv_loss"].append(adv_metrics["loss"])
            history["val_adv_mae"].append(adv_metrics["mae"])
            log_str += f" | Val Adv MAE: {adv_metrics['mae']:.4f}"

        print(log_str)

    if save_path:
        model.save_weights(save_path)
        print(f"[Training] Model weights saved to {save_path}")

    return history
