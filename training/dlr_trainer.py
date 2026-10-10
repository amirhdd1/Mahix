"""
Training Routine for Dynamic Latent Rollout (DLR) Networks.
Implements intermediate state deep supervision and thought consistency loss.
"""

from typing import Dict, List, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from neural.recurrent.dlr_net import DLRNetwork
from neural.recurrent.feedforward_baseline import FeedForwardBaseline
from training.dataset import ChessValueDataset


def evaluate_dlr_benchmarks(
    model: DLRNetwork,
    val_datasets: Dict[str, ChessValueDataset],
    steps: int = 4,
    criterion: Optional[nn.Module] = None,
) -> Dict[str, float]:
    model.eval()
    crit = criterion or nn.MSELoss()
    metrics = {}

    with torch.no_grad():
        for b_name, b_ds in val_datasets.items():
            loader = DataLoader(b_ds, batch_size=64, shuffle=False)
            total_loss = 0.0
            total_abs_err = 0.0
            total_count = 0

            for x, y in loader:
                val, unc, _, _ = model(x, steps=steps)
                loss = crit(val, y)
                total_loss += loss.item() * len(y)
                total_abs_err += torch.sum(torch.abs(val - y)).item()
                total_count += len(y)

            metrics[f"{b_name}_mae_T{steps}"] = total_abs_err / max(1, total_count)
            metrics[f"{b_name}_loss_T{steps}"] = total_loss / max(1, total_count)

    return metrics


def train_dlr_network(
    model: DLRNetwork,
    train_dataset: ChessValueDataset,
    val_datasets: Optional[Dict[str, ChessValueDataset]] = None,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1e-3,
    max_thought_steps: int = 4,
    lambda_uncertainty: float = 0.5,
    save_path: Optional[str] = None,
) -> Dict[str, List[float]]:
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    mse = nn.MSELoss()

    # Step supervision weights (e.g. T=4: [0.1, 0.2, 0.3, 0.4])
    step_weights = [math_weight for math_weight in range(1, max_thought_steps + 1)]
    sum_w = sum(step_weights)
    step_weights = [w / sum_w for w in step_weights]

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "value_loss": [],
        "uncertainty_loss": [],
    }

    print(f"[DLR Training] Starting {epochs} epochs (T={max_thought_steps} thought steps, N={len(train_dataset)})...")

    for epoch in range(1, epochs + 1):
        model.train()
        running_total_loss = 0.0
        running_v_loss = 0.0
        running_u_loss = 0.0
        total_samples = 0

        for x, y in train_loader:
            optimizer.zero_grad()
            final_val, final_unc, all_vals, all_uncs = model(x, steps=max_thought_steps)

            # 1. Intermediate State Supervision Loss (Deep Supervision)
            v_loss = 0.0
            for t_idx, v_t in enumerate(all_vals):
                v_loss += step_weights[t_idx] * mse(v_t, y)

            # 2. Thought Consistency Uncertainty Loss
            # Target uncertainty is the observed thought disagreement between T=1 and final T
            thought_disagreement = torch.abs(all_vals[-1].detach() - all_vals[0].detach())
            u_loss = 0.0
            for u_t in all_uncs:
                u_loss += mse(u_t, thought_disagreement)

            # Multi-Task Combined Loss
            total_loss = v_loss + lambda_uncertainty * u_loss
            total_loss.backward()
            optimizer.step()

            running_total_loss += total_loss.item() * len(y)
            running_v_loss += v_loss.item() * len(y)
            running_u_loss += u_loss.item() * len(y)
            total_samples += len(y)

        epoch_tot = running_total_loss / max(1, total_samples)
        epoch_v = running_v_loss / max(1, total_samples)
        epoch_u = running_u_loss / max(1, total_samples)

        history["train_loss"].append(epoch_tot)
        history["value_loss"].append(epoch_v)
        history["uncertainty_loss"].append(epoch_u)

        log_str = f"Epoch {epoch:02d}/{epochs:02d} | Loss: {epoch_tot:.4f} (Val: {epoch_v:.4f}, Unc: {epoch_u:.4f})"

        if val_datasets and (epoch == epochs or epoch % 4 == 0):
            # Evaluate at T=1 and T=4 to track thought refinement
            m_t1 = evaluate_dlr_benchmarks(model, val_datasets, steps=1)
            m_t4 = evaluate_dlr_benchmarks(model, val_datasets, steps=max_thought_steps)
            norm_mae_t1 = m_t1.get("val_normal_mae_T1", 0.0)
            norm_mae_t4 = m_t4.get("val_normal_mae_T4", 0.0)
            tact_mae_t4 = m_t4.get("val_tactical_mae_T4", 0.0)
            log_str += f" | Norm MAE: T1={norm_mae_t1:.4f} -> T{max_thought_steps}={norm_mae_t4:.4f} | Tact T{max_thought_steps}={tact_mae_t4:.4f}"

        print(log_str)

    if save_path:
        model.save_weights(save_path)
        print(f"[DLR Training] Weights saved to {save_path}")

    return history


def train_feedforward_network(
    model: FeedForwardBaseline,
    train_dataset: ChessValueDataset,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1e-3,
    save_path: Optional[str] = None,
) -> Dict[str, List[float]]:
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    mse = nn.MSELoss()

    history = {"train_loss": []}
    print(f"[FF Baseline Training] Starting {epochs} epochs (N={len(train_dataset)})...")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for x, y in train_loader:
            optimizer.zero_grad()
            val, unc = model(x)
            loss = mse(val, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(y)
            total_samples += len(y)

        ep_loss = running_loss / max(1, total_samples)
        history["train_loss"].append(ep_loss)
        if epoch == epochs or epoch % 4 == 0:
            print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {ep_loss:.4f}")

    if save_path:
        model.save_weights(save_path)
        print(f"[FF Baseline Training] Weights saved to {save_path}")

    return history
