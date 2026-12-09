#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
training/weight_space.py — Stage 3 Weight-Space Programming Module for Mahix NNUE

Implements direct parameter-space operations applied during and immediately after the main SGD loop,
prior to int16/int8 quantization export:
  1. Illegal-Square Pawn Weight Clamping (`clamp_illegal_pawn_weights`):
     Zero-clamps impossible pawn features (Ranks 1 and 8: squares 0..7 and 56..63 for Friendly Pawn pt=0
     and Enemy Pawn pt=6) in `w_shared` and all virtual factorizer delta tables at Step 0 and after every
     optimizer step so dead weights never drift or inject quantization bias.
  2. Exponential Moving Average (`ModelEMA`, beta = 0.999 in the final 2 epochs):
     Maintains a shadow float32 parameter dictionary across the final 2 epochs to eliminate straight-through
     quantization boundary jitter around x508 (int16) and x64 (int8).
  3. Specialist Task-Vector Merging (`run_specialist_task_vector_merge`):
     Forks two 0.5-epoch specialist fine-tunes from theta_EMA at lr = 4.0e-5:
       - Tactical Vector (tau_tac = theta_tac - theta_base): p = 2.8, lambda = 0.90 on |eval| > 150 cp
       - Endgame Vector  (tau_end = theta_end - theta_base): lambda = 0.40 on phase buckets pb <= 3
     and runs a 2D grid search over alpha_1, alpha_2 in {0.0, 0.2, 0.4, 0.6} on QAT validation loss.
  4. Closed-Form IRLS / Gauss-Newton Solver for Phase Output Heads (`fit_phase_output_heads_irls`):
     Freezes the feature transformer and hidden layers (dense1, h2, psqt_skip) under QAT quantization
     and performs 3 steps of Iteratively Reweighted Least Squares (IRLS / damped Gauss-Newton in logit
     space with L2 trust-region ridge alpha = 1e-4 around theta_EMA) to solve the globally optimal
     (d2_weight[p], d3_weight[p], d2_bias[p]) for each material phase bucket p in {0..7}.
"""

from __future__ import annotations

import copy
import time
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# In the 768-feature layout (pt * 64 + sq):
#   pt = 0 (Friendly Pawn): sq 0..7 (Rank 1) and sq 56..63 (Rank 8)
#   pt = 6 (Enemy Pawn):    sq 0..7 (Rank 1 -> 384..391) and sq 56..63 (Rank 8 -> 440..447)
ILLEGAL_PAWN_INDICES: List[int] = (
    list(range(0, 8))
    + list(range(56, 64))
    + list(range(6 * 64 + 0, 6 * 64 + 8))
    + list(range(6 * 64 + 56, 6 * 64 + 64))
)


@torch.no_grad()
def clamp_illegal_pawn_weights(model: nn.Module) -> None:
    """
    Stage 3.1: Explicitly zero-clamp impossible pawn features (Ranks 1 and 8) in `w_shared`
    and all virtual factorizer delta tables (`delta_flank`, `delta_center`, `delta_adv_flank`,
    `delta_adv_center`) so dead weights never drift or inject quantization bias.
    """
    idx = getattr(model, "_illegal_pawn_idx_tensor", None)
    device = next(model.parameters()).device
    if idx is None or idx.device != device:
        idx = torch.tensor(ILLEGAL_PAWN_INDICES, dtype=torch.long, device=device)
        setattr(model, "_illegal_pawn_idx_tensor", idx)

    for attr in ("w_shared", "delta_flank", "delta_center", "delta_adv_flank", "delta_adv_center"):
        param = getattr(model, attr, None)
        if isinstance(param, torch.Tensor) and param.ndim == 2 and param.size(0) >= 768:
            param.index_fill_(0, idx, 0.0)
    delta_b = getattr(model, "delta_buckets", None)
    if isinstance(delta_b, torch.Tensor) and delta_b.ndim == 3 and delta_b.size(1) >= 768:
        delta_b.index_fill_(1, idx, 0.0)


class ModelEMA:
    """
    Stage 3.2: Exponential Moving Average (EMA) of model parameters across the final 2 epochs:
        theta_EMA^(t) = beta * theta_EMA^(t-1) + (1 - beta) * theta^(t)
    """

    def __init__(self, model: nn.Module, beta: float = 0.999):
        self.beta = float(beta)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {}
        self.reset_from(model)

    @torch.no_grad()
    def reset_from(self, model: nn.Module) -> None:
        self.num_updates = 0
        self.shadow = {
            name: param.detach().clone().float()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        b = self.beta
        one_minus_b = 1.0 - b
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(b).add_(param.detach().float(), alpha=one_minus_b)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        clamp_illegal_pawn_weights(model)

    def state_dict_copy(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        backup = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        for name, tensor in self.shadow.items():
            if name in backup:
                backup[name] = tensor.detach().cpu().clone()
        return backup


@torch.no_grad()
def evaluate_qat_power_loss(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    loss_exponent: float = 2.5,
) -> float:
    model.eval()
    val_loss_sum = 0.0
    val_count = 0
    for batch in val_loader:
        w_b, b_b, turns_b, targets_b, weights_b = [t if t.device == device else t.to(device, non_blocking=True) for t in batch]
        w_b, b_b, turns_b, targets_b, weights_b = model.augment_2fold_batch(
            w_b, b_b, turns_b, targets_b, weights_b
        )
        preds = model(w_b, b_b, turns_b, use_qat=True)
        err = torch.abs(preds - targets_b).pow(loss_exponent)
        val_loss_sum += float((err * weights_b).sum().item())
        val_count += int(targets_b.numel())
    return val_loss_sum / max(1, val_count)


def extract_frozen_head_features(
    model: nn.Module,
    w_act: torch.Tensor,
    b_act: torch.Tensor,
    turns: torch.Tensor,
    use_qat: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Runs the frozen feature transformer, `dense1`, `h2`, and `psqt_skip` under QAT quantization,
    returning `(pb, z1, z2, s_psqt)` so the phase output heads `(d2_weight[p], d3_weight[p], d2_bias[p])`
    can be solved in closed form via IRLS.
    """
    from training.train_nnue_selfplay_scratch import (
        NUM_PHASE_BUCKETS,
        PADDING_IDX,
        PSQT_QUANT_SCALE,
        compute_phase_buckets_from_w_act,
    )

    w_long = w_act.long()
    b_long = b_act.long()
    pad_idx = int(getattr(model, "padding_idx", PADDING_IDX))
    pb = compute_phase_buckets_from_w_act(w_long, padding_idx=pad_idx)
    w_eff = model.build_effective_weights(use_qat=use_qat)
    fb = model.feature_bias
    if use_qat:
        fb_q = torch.round(fb * 508.0) / 508.0
        fb = fb + (fb_q - fb).detach()

    acc_w = fb + F.embedding_bag(w_long, w_eff, mode="sum", padding_idx=pad_idx)
    acc_b = fb + F.embedding_bag(b_long, w_eff, mode="sum", padding_idx=pad_idx)

    stm_is_white = (turns == 1).unsqueeze(-1)
    acc_stm = torch.where(stm_is_white, acc_w, acc_b)
    acc_opp = torch.where(stm_is_white, acc_b, acc_w)

    h_stm = torch.clamp(acc_stm, 0.0, 1.0).square()
    h_opp = torch.clamp(acc_opp, 0.0, 1.0).square()
    h = torch.cat([h_stm, h_opp], dim=1)
    if use_qat:
        acc_cat = torch.cat([acc_stm, acc_opp], dim=1)
        v_int = torch.clamp(torch.floor(torch.round(acc_cat * 508.0) / 4.0), 0.0, 127.0)
        h_q_full = (v_int * v_int) / 16129.0
        h_q_l1 = torch.floor((v_int * v_int + v_int) / 128.0) / 127.0
        h_l1 = h_q_l1
        h_psqt = h_q_full
    else:
        h_l1 = h
        h_psqt = h

    pb_idx = pb.view(-1, 1, 1).expand(-1, 1, model.m)
    if getattr(model, "is_mnn8", True):
        d1_w = model.d1_weight
        d1_b = model.d1_bias
        if use_qat:
            d1_w = torch.clamp(torch.round(d1_w * 64.0), -128.0, 127.0) / 64.0
            d1_b = torch.round(d1_b * 8128.0) / 8128.0
        d1_all = F.linear(
            h_l1,
            d1_w.reshape(NUM_PHASE_BUCKETS * model.m, 2 * model.k),
            d1_b.reshape(NUM_PHASE_BUCKETS * model.m),
        ).view(-1, NUM_PHASE_BUCKETS, model.m)
        z1 = torch.clamp(d1_all.gather(1, pb_idx).squeeze(1), 0.0, 1.0).square()
    else:
        d1_w = model.dense1.weight
        d1_b = model.dense1.bias
        if use_qat:
            d1_w = torch.clamp(torch.round(d1_w * 64.0), -128.0, 127.0) / 64.0
            d1_b = torch.round(d1_b * 8128.0) / 8128.0
        z1 = torch.clamp(F.linear(h_l1, d1_w, d1_b), 0.0, 1.0).square()

    pw = model.psqt_skip_weight
    if use_qat:
        q_scale = model.output_scale * PSQT_QUANT_SCALE
        pw = torch.clamp(torch.round(pw * q_scale), -32767.0, 32767.0) / q_scale
    s_psqt = (h_psqt * pw[pb]).sum(dim=1)

    h2_all = F.linear(
        z1,
        model.h2_weight.reshape(NUM_PHASE_BUCKETS * model.m, model.m),
        model.h2_bias.reshape(NUM_PHASE_BUCKETS * model.m),
    ).view(-1, NUM_PHASE_BUCKETS, model.m)
    z2 = torch.clamp(h2_all.gather(1, pb_idx).squeeze(1), 0.0, 1.0).square()

    return pb, z1, z2, s_psqt


@torch.no_grad()
def fit_phase_output_heads_irls(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    loss_exponent: float = 2.5,
    ridge_alpha: float = 1e-4,
    num_steps: int = 3,
    max_samples: int = 2_000_000,
    val_loader: Optional[DataLoader] = None,
) -> None:
    """
    Stage 3.3: Closed-Form IRLS / Damped Gauss-Newton Solver for Phase Output Heads.

    Freezes the feature transformer (`w_shared`, deltas) and hidden layers (`dense1`, `h2`, `psqt_skip`)
    under QAT quantization, caches the final-layer design features `X_p = [z1, z2, 1]` (`2*m + 1 = 65` cols)
    grouped by material phase bucket `p in {0..7}`, and performs `num_steps` of IRLS for the exact L^p
    power-law objective with per-bucket trust-region ridge selection to solve the globally optimal
    `(d2_weight[p], d3_weight[p], d2_bias[p])`.
    """
    from training.train_nnue_selfplay_scratch import NUM_PHASE_BUCKETS

    t0 = time.perf_counter()
    model.eval()
    m = int(model.m)
    s_train = float(getattr(model, "s_train", 1.0))

    pb_list: List[torch.Tensor] = []
    z1_list: List[torch.Tensor] = []
    z2_list: List[torch.Tensor] = []
    psqt_list: List[torch.Tensor] = []
    tgt_list: List[torch.Tensor] = []
    wgt_list: List[torch.Tensor] = []

    collected = 0
    for batch in train_loader:
        w_b, b_b, turns_b, targets_b, weights_b = [t if t.device == device else t.to(device, non_blocking=True) for t in batch]
        w_b, b_b, turns_b, targets_b, weights_b = model.augment_2fold_batch(
            w_b, b_b, turns_b, targets_b, weights_b
        )
        pb_b, z1_b, z2_b, s_psqt_b = extract_frozen_head_features(model, w_b, b_b, turns_b, use_qat=True)
        pb_list.append(pb_b.cpu())
        z1_list.append(z1_b.cpu())
        z2_list.append(z2_b.cpu())
        psqt_list.append(s_psqt_b.cpu())
        tgt_list.append(targets_b.cpu())
        wgt_list.append(weights_b.cpu())
        collected += w_b.size(0)
        if collected >= max_samples:
            break

    if not pb_list:
        return

    pb_all = torch.cat(pb_list, dim=0)
    z1_all = torch.cat(z1_list, dim=0)
    z2_all = torch.cat(z2_list, dim=0)
    psqt_all = torch.cat(psqt_list, dim=0)
    tgt_all = torch.cat(tgt_list, dim=0)
    wgt_all = torch.cat(wgt_list, dim=0)

    val_pb_all = val_z1_all = val_z2_all = val_psqt_all = val_tgt_all = val_wgt_all = None
    if val_loader is not None:
        v_pb, v_z1, v_z2, v_psqt, v_tgt, v_wgt = [], [], [], [], [], []
        for batch in val_loader:
            w_b, b_b, turns_b, targets_b, weights_b = [t if t.device == device else t.to(device, non_blocking=True) for t in batch]
            w_b, b_b, turns_b, targets_b, weights_b = model.augment_2fold_batch(
                w_b, b_b, turns_b, targets_b, weights_b
            )
            pb_b, z1_b, z2_b, s_psqt_b = extract_frozen_head_features(model, w_b, b_b, turns_b, use_qat=True)
            v_pb.append(pb_b.cpu())
            v_z1.append(z1_b.cpu())
            v_z2.append(z2_b.cpu())
            v_psqt.append(s_psqt_b.cpu())
            v_tgt.append(targets_b.cpu())
            v_wgt.append(weights_b.cpu())
        if v_pb:
            val_pb_all = torch.cat(v_pb, dim=0)
            val_z1_all = torch.cat(v_z1, dim=0)
            val_z2_all = torch.cat(v_z2, dim=0)
            val_psqt_all = torch.cat(v_psqt, dim=0)
            val_tgt_all = torch.cat(v_tgt, dim=0)
            val_wgt_all = torch.cat(v_wgt, dim=0)

    dim = 2 * m + 1
    eye = torch.eye(dim, dtype=torch.float64, device=device)
    alpha_grid = sorted(set([float(ridge_alpha), 1e-3, 1e-2, 1e-1, 1.0]))

    improved_buckets = 0
    for p in range(NUM_PHASE_BUCKETS):
        mask = pb_all == p
        n_p = int(mask.sum().item())
        if n_p < 128:
            continue

        z1_p = z1_all[mask].to(device=device, dtype=torch.float64)
        z2_p = z2_all[mask].to(device=device, dtype=torch.float64)
        ones_p = torch.ones((n_p, 1), device=device, dtype=torch.float64)
        X_p = torch.cat([z1_p, z2_p, ones_p], dim=1)  # (N_p, 65)
        s_p = psqt_all[mask].to(device=device, dtype=torch.float64)
        y_p = tgt_all[mask].to(device=device, dtype=torch.float64)
        w_p = wgt_all[mask].to(device=device, dtype=torch.float64)
        w_sum = w_p.sum().clamp_min(1e-9)

        X_val_p = s_val_p = y_val_p = w_val_p = None
        if val_pb_all is not None:
            v_mask = val_pb_all == p
            n_vp = int(v_mask.sum().item())
            if n_vp >= 16:
                X_val_p = torch.cat(
                    [
                        val_z1_all[v_mask].to(device=device, dtype=torch.float64),
                        val_z2_all[v_mask].to(device=device, dtype=torch.float64),
                        torch.ones((n_vp, 1), device=device, dtype=torch.float64),
                    ],
                    dim=1,
                )
                s_val_p = val_psqt_all[v_mask].to(device=device, dtype=torch.float64)
                y_val_p = val_tgt_all[v_mask].to(device=device, dtype=torch.float64)
                w_val_p = val_wgt_all[v_mask].to(device=device, dtype=torch.float64)

        beta0 = torch.cat(
            [
                model.d2_weight[p].detach().to(device=device, dtype=torch.float64),
                model.d3_weight[p].detach().to(device=device, dtype=torch.float64),
                model.d2_bias[p].detach().view(1).to(device=device, dtype=torch.float64),
            ],
            dim=0,
        )

        def _bucket_obj(b_vec: torch.Tensor, cur_alpha: float) -> Tuple[float, torch.Tensor, torch.Tensor]:
            logits = X_p.mv(b_vec) + s_p
            probs = torch.sigmoid(logits / s_train)
            err = probs - y_p
            loss_val = float(((w_p * err.abs().pow(loss_exponent)).sum() / w_sum).item())
            reg_val = 0.5 * cur_alpha * float((b_vec - beta0).pow(2).sum().item())
            return loss_val + reg_val, probs, err

        def _bucket_val_loss(b_vec: torch.Tensor) -> float:
            if X_val_p is None:
                return _bucket_obj(b_vec, 0.0)[0]
            v_logits = X_val_p.mv(b_vec) + s_val_p
            v_probs = torch.sigmoid(v_logits / s_train)
            v_err = (v_probs - y_val_p).abs().pow(loss_exponent)
            return float(((w_val_p * v_err).sum() / w_val_p.sum().clamp_min(1e-9)).item())

        best_beta = beta0.clone()
        best_val = _bucket_val_loss(beta0)

        for cur_alpha in alpha_grid:
            beta = beta0.clone()
            cur_obj, probs, err = _bucket_obj(beta, cur_alpha)
            for _ in range(num_steps):
                abs_err = err.abs().clamp_min(1e-6)
                dsig = (probs * (1.0 - probs)) / s_train
                g_logit = (w_p / w_sum) * loss_exponent * abs_err.pow(loss_exponent - 1.0) * torch.sign(err) * dsig
                w_hess = (
                    (w_p / w_sum)
                    * (loss_exponent * max(1.0, loss_exponent - 1.0))
                    * abs_err.pow(loss_exponent - 2.0)
                    * dsig.square()
                )

                grad = X_p.t().mv(g_logit) + cur_alpha * (beta - beta0)
                WX = X_p * w_hess.unsqueeze(1)
                H = X_p.t().mm(WX) + cur_alpha * eye

                try:
                    delta = torch.linalg.solve(H, grad)
                except RuntimeError:
                    break

                accepted = False
                for step_scale in (1.0, 0.5, 0.25, 0.1):
                    cand = beta - step_scale * delta
                    cand_obj, cand_probs, cand_err = _bucket_obj(cand, cur_alpha)
                    if cand_obj < cur_obj:
                        beta = cand
                        cur_obj = cand_obj
                        probs = cand_probs
                        err = cand_err
                        accepted = True
                        break
                if not accepted:
                    break

            cand_val = _bucket_val_loss(beta)
            if cand_val < best_val:
                best_val = cand_val
                best_beta = beta.clone()

        if not torch.equal(best_beta, beta0):
            model.d2_weight[p].copy_(best_beta[:m].to(dtype=model.d2_weight.dtype))
            model.d3_weight[p].copy_(best_beta[m : 2 * m].to(dtype=model.d3_weight.dtype))
            model.d2_bias[p].copy_(best_beta[2 * m].to(dtype=model.d2_bias.dtype))
            improved_buckets += 1

    elapsed = time.perf_counter() - t0
    print(
        f"[WeightSpace IRLS] Solved closed-form phase output heads across {improved_buckets}/{NUM_PHASE_BUCKETS} "
        f"buckets ({collected:,d} samples, {num_steps} IRLS steps, alpha={ridge_alpha:g}) in {elapsed:.2f}s",
        flush=True,
    )


def _finetune_specialist_vector(
    base_model: nn.Module,
    w_sub: torch.Tensor,
    b_sub: torch.Tensor,
    turns_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    weights_sub: torch.Tensor,
    device: torch.device,
    loss_exponent: float,
    lr: float = 4.0e-5,
    batch_size: int = 1024,
    max_steps: int = 2000,
) -> Dict[str, torch.Tensor]:
    """
    Runs a 0.5-epoch specialist fine-tune from `base_model` and returns the parameter delta
    dictionary `tau = theta_specialist - theta_base`.
    """
    spec_model = copy.deepcopy(base_model).to(device)
    spec_model.train()
    base_params = {
        name: param.detach().cpu().clone()
        for name, param in base_model.named_parameters()
        if param.requires_grad
    }

    ds = TensorDataset(w_sub, b_sub, turns_sub, targets_sub, weights_sub)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = optim.AdamW(spec_model.parameters(), lr=lr, weight_decay=1e-6)

    steps = 0
    for batch in loader:
        w_b, b_b, t_b, y_b, wgt_b = [t if t.device == device else t.to(device, non_blocking=True) for t in batch]
        w_aug, b_aug, t_aug, y_aug, wgt_aug = spec_model.augment_2fold_batch(w_b, b_b, t_b, y_b, wgt_b)
        optimizer.zero_grad(set_to_none=True)
        preds = spec_model(w_aug, b_aug, t_aug, use_qat=True)
        err = torch.abs(preds - y_aug).pow(loss_exponent)
        loss = (err * wgt_aug).sum() / wgt_aug.sum().clamp_min(1e-9)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(spec_model.parameters(), 1.0)
        optimizer.step()
        clamp_illegal_pawn_weights(spec_model)
        steps += 1
        if steps >= max_steps:
            break

    tau: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, param in spec_model.named_parameters():
            if name in base_params:
                tau[name] = param.detach().cpu() - base_params[name]
    return tau


def run_specialist_task_vector_merge(
    model: nn.Module,
    w_train: torch.Tensor,
    b_train: torch.Tensor,
    turns_train: torch.Tensor,
    targets_train: torch.Tensor,
    weights_train: torch.Tensor,
    val_loader: DataLoader,
    device: torch.device,
    base_loss_exponent: float = 2.5,
    lr: float = 4.0e-5,
    batch_size: int = 1024,
    alphas: Iterable[float] = (0.0, 0.2, 0.4, 0.6),
    cps_train: Optional[torch.Tensor] = None,
    wdls_train: Optional[torch.Tensor] = None,
    cp_scale: float = 173.7178,
) -> Tuple[float, float, float]:
    """
    Stage 3.4: Specialist Task-Vector Merging:
      - Tactical Vector (`tau_tac`): Fine-tuned with p = 2.8, lambda = 0.90 on |eval| > 150 cp
      - Endgame Vector  (`tau_end`): Fine-tuned with lambda = 0.40 on phase buckets pb <= 3
      - 2D Grid Search over `alpha_1, alpha_2 in {0.0, 0.2, 0.4, 0.6}` on QAT validation loss:
            theta_final = theta_base + alpha_1 * tau_tac + alpha_2 * tau_end
    """
    from training.train_nnue_selfplay_scratch import PADDING_IDX, compute_phase_buckets_from_w_act

    t0 = time.perf_counter()
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    base_val_loss = evaluate_qat_power_loss(model, val_loader, device, loss_exponent=base_loss_exponent)

    n_total = w_train.size(0)
    half_epoch_steps = max(1, (n_total // batch_size) // 2)

    # 1. Build Tactical Specialist subset (|eval| > 150 cp or |target - 0.5| > 0.20)
    if cps_train is not None and wdls_train is not None:
        tac_mask = cps_train.abs() > 150.0
        p_search_tac = torch.sigmoid(cps_train[tac_mask].float() / cp_scale)
        p_white_tac = 0.90 * p_search_tac + 0.10 * wdls_train[tac_mask].float()
        t_tac_sub = turns_train[tac_mask]
        y_tac_sub = torch.where(t_tac_sub == 1, p_white_tac, 1.0 - p_white_tac).float()
    else:
        tac_mask = (targets_train - 0.5).abs() > 0.20
        y_tac_sub = targets_train[tac_mask]

    if int(tac_mask.sum().item()) >= 256:
        tau_tac = _finetune_specialist_vector(
            model,
            w_train[tac_mask],
            b_train[tac_mask],
            turns_train[tac_mask],
            y_tac_sub,
            weights_train[tac_mask],
            device=device,
            loss_exponent=2.8,
            lr=lr,
            batch_size=batch_size,
            max_steps=half_epoch_steps,
        )
    else:
        tau_tac = {name: torch.zeros_like(param.cpu()) for name, param in model.named_parameters() if param.requires_grad}

    # 2. Build Endgame Specialist subset (pb <= 3, lambda = 0.40)
    pad_idx = int(getattr(model, "padding_idx", PADDING_IDX))
    with torch.no_grad():
        pb_train = compute_phase_buckets_from_w_act(w_train.long(), padding_idx=pad_idx)
    end_mask = pb_train <= 3
    if cps_train is not None and wdls_train is not None:
        p_search_end = torch.sigmoid(cps_train[end_mask].float() / cp_scale)
        p_white_end = 0.40 * p_search_end + 0.60 * wdls_train[end_mask].float()
        t_end_sub = turns_train[end_mask]
        y_end_sub = torch.where(t_end_sub == 1, p_white_end, 1.0 - p_white_end).float()
    else:
        y_end_sub = targets_train[end_mask]

    if int(end_mask.sum().item()) >= 256:
        tau_end = _finetune_specialist_vector(
            model,
            w_train[end_mask],
            b_train[end_mask],
            turns_train[end_mask],
            y_end_sub,
            weights_train[end_mask],
            device=device,
            loss_exponent=base_loss_exponent,
            lr=lr,
            batch_size=batch_size,
            max_steps=half_epoch_steps,
        )
    else:
        tau_end = {name: torch.zeros_like(param.cpu()) for name, param in model.named_parameters() if param.requires_grad}

    # 3. 2D Grid Search over (alpha_1, alpha_2) on QAT validation loss
    best_a1 = 0.0
    best_a2 = 0.0
    best_val = base_val_loss
    alpha_list = list(alphas)

    for a1 in alpha_list:
        for a2 in alpha_list:
            if a1 == 0.0 and a2 == 0.0:
                continue
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in base_state and name in tau_tac and name in tau_end:
                        merged = base_state[name] + a1 * tau_tac[name] + a2 * tau_end[name]
                        param.copy_(merged.to(device=param.device, dtype=param.dtype))
                clamp_illegal_pawn_weights(model)
            val_loss = evaluate_qat_power_loss(model, val_loader, device, loss_exponent=base_loss_exponent)
            if val_loss < best_val:
                best_val = val_loss
                best_a1 = float(a1)
                best_a2 = float(a2)

    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in base_state and name in tau_tac and name in tau_end:
                merged = base_state[name] + best_a1 * tau_tac[name] + best_a2 * tau_end[name]
                param.copy_(merged.to(device=param.device, dtype=param.dtype))
        clamp_illegal_pawn_weights(model)

    elapsed = time.perf_counter() - t0
    print(
        f"[WeightSpace TaskVectors] Selected (alpha_tac={best_a1:.2f}, alpha_end={best_a2:.2f}) | "
        f"val_loss: {base_val_loss:.6f} -> {best_val:.6f} in {elapsed:.2f}s",
        flush=True,
    )
    return best_a1, best_a2, best_val
