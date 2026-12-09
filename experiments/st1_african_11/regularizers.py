"""Competition Regularizers & Loss Functions for Long 10-15 Epoch Training on African-11 Languages.

Implements:
1. `ModelEMA` (Exponential Moving Average of trainable weights, decay=0.999 with step-based warmup `min(decay, (1+step)/(10+step))`).
2. `symmetric_kl_rdrop_loss` (R-Drop Regularized Dropout, Liang et al. NeurIPS 2021, alpha_kl = 0.5).
3. `PerLanguageAfricanCBFocalLoss` (Class-Balanced Focal Loss gamma=2.0 computed specifically per African language!).
4. `compute_decoy_sensitivity_losses` (Visual Margin m=0.15 + Soft Label Shift lambda_vis=0.40 + ITM binary cross-entropy).
5. `build_cosine_with_warmup_lambda` (Cosine Annealing LR with 10% linear warmup).
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelEMA:
    """In-memory float32 Exponential Moving Average shadow tracker for trainable parameters (`decay=0.999`).

    Provides a `swap_to_ema(model)` context manager that temporarily swaps EMA shadow weights into `model`
    for validation/test evaluation and cleanly restores live training weights upon exit.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().float().clone()

    def register_new_trainable_params(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad and name not in self.shadow:
                self.shadow[name] = param.detach().float().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        # Warmup decay from ~0.18 at step 1 -> 0.99 at step 1000 -> 0.999 thereafter (timm best practice)
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        one_minus_d = 1.0 - d
        for name, param in model.named_parameters():
            if param.requires_grad:
                if name not in self.shadow:
                    self.shadow[name] = param.detach().float().clone()
                else:
                    self.shadow[name].mul_(d).add_(param.detach().float(), alpha=one_minus_d)

    @contextmanager
    def apply_shadow(self, model: nn.Module) -> Iterator[None]:
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backup[name] = param.data.detach().clone()
                    param.data.copy_(self.shadow[name].to(dtype=param.dtype, device=param.device))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.data.copy_(backup[name])

    def copy_shadow_state_cpu(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Return a complete CPU state_dict of `model` with EMA shadow weights substituted in."""
        out: dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            if k in self.shadow:
                out[k] = self.shadow[k].detach().to(v.dtype).cpu().clone()
            else:
                out[k] = v.detach().cpu().clone()
        return out


def symmetric_kl_rdrop_loss(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Symmetric KL divergence between two stochastic dropout passes:
    0.5 * (KL(P_a || P_b) + KL(P_b || P_a)), averaged over batch.
    """
    log_p = F.log_softmax(logits_a.float(), dim=-1)
    log_q = F.log_softmax(logits_b.float(), dim=-1)
    p = log_p.exp()
    q = log_q.exp()
    kl_pq = torch.sum(p * (log_p - log_q), dim=-1)
    kl_qp = torch.sum(q * (log_q - log_p), dim=-1)
    return 0.5 * (kl_pq + kl_qp).mean()


class PerLanguageAfricanCBFocalLoss(nn.Module):
    """Class-Balanced Focal Loss (gamma=2.0) computed SPECIFICALLY per African language!

    For language l and emotion class c:
        W_{l, c} = (1 - beta) / (1 - beta^{N_{l, c}}), normalized per language so mean_c(W_{l, c}) = 1.0.
    Row 11 (non-African rows during Phase A warm transfer) uses the global mean weights.
    """

    def __init__(
        self,
        per_african_lang_counts: list[list[int]] | np.ndarray,
        beta: float = 0.999,
        gamma: float = 2.0,
    ) -> None:
        super().__init__()
        counts = np.asarray(per_african_lang_counts, dtype=np.float64)  # [11, 8]
        num_af, num_cls = counts.shape
        weight_mat = np.ones((num_af + 1, num_cls), dtype=np.float32)

        for lid in range(num_af):
            row_c = np.maximum(counts[lid], 1.0)
            eff = 1.0 - np.power(beta, row_c)
            w = (1.0 - beta) / eff
            # Clip extreme outlier ratios gently at 4.5x for gradient stability
            w = np.minimum(w / np.mean(w), 4.5)
            w = w / np.mean(w)
            weight_mat[lid] = w.astype(np.float32)

        # Fallback row (index 11) for non-African Phase A samples
        global_c = np.maximum(counts.sum(axis=0), 1.0)
        g_w = (1.0 - beta) / (1.0 - np.power(beta, global_c))
        weight_mat[num_af] = (g_w / np.mean(g_w)).astype(np.float32)

        self.register_buffer("weight_matrix", torch.tensor(weight_mat, dtype=torch.float32))
        self.gamma = gamma

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        african_lang_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        probs = log_probs.exp()
        wm = self.weight_matrix.to(logits.device)
        if african_lang_ids is None:
            lids = torch.full((logits.size(0),), wm.size(0) - 1, dtype=torch.long, device=logits.device)
        else:
            lids = african_lang_ids.clamp(min=0, max=wm.size(0) - 1)

        if targets.dim() == 1:
            pt_log = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            sample_w = wm[lids, targets]
            loss = -sample_w * torch.pow(1.0 - pt, self.gamma) * pt_log
            return loss.mean()
        else:
            # Soft target distribution [B, 8]
            row_w = wm[lids]  # [B, 8]
            focal = torch.pow(1.0 - probs, self.gamma)
            loss = -torch.sum(targets.float() * row_w * focal * log_probs, dim=-1)
            return loss.mean()


def compute_decoy_sensitivity_losses(
    real_logits: torch.Tensor,
    decoy_logits: torch.Tensor,
    real_labels: torch.Tensor,
    decoy_labels: torch.Tensor,
    itm_real_logits: torch.Tensor | None = None,
    itm_decoy_logits: torch.Tensor | None = None,
    cb_focal: PerLanguageAfricanCBFocalLoss | None = None,
    african_lang_ids: torch.Tensor | None = None,
    margin: float = 0.15,
    lambda_vis: float = 0.40,
) -> dict[str, torch.Tensor]:
    """Decoy-Aware Visual Sensitivity Losses:
    1) Margin loss: P(y_i | I_real, T_i) - P(y_i | I_decoy, T_i) >= margin (0.15)
    2) Soft-label shift on decoy: (1 - lambda_vis)*one_hot(y_real) + lambda_vis*one_hot(y_decoy)
    3) ITM binary cross-entropy: 1 for real pair, 0 for decoy pair.
    """
    num_classes = real_logits.size(-1)
    real_probs = F.softmax(real_logits.float(), dim=-1)
    decoy_probs = F.softmax(decoy_logits.float(), dim=-1)

    p_real_yi = real_probs.gather(1, real_labels.unsqueeze(1)).squeeze(1)
    p_decoy_yi = decoy_probs.gather(1, real_labels.unsqueeze(1)).squeeze(1)
    margin_loss = F.relu(margin - (p_real_yi - p_decoy_yi)).mean()

    one_hot_real = F.one_hot(real_labels, num_classes=num_classes).float()
    one_hot_decoy = F.one_hot(decoy_labels, num_classes=num_classes).float()
    soft_targets = (1.0 - lambda_vis) * one_hot_real + lambda_vis * one_hot_decoy

    if cb_focal is not None:
        soft_cls_loss = cb_focal(decoy_logits, soft_targets, african_lang_ids=african_lang_ids)
    else:
        log_decoy = F.log_softmax(decoy_logits.float(), dim=-1)
        soft_cls_loss = -torch.sum(soft_targets * log_decoy, dim=-1).mean()

    itm_loss = torch.tensor(0.0, device=real_logits.device)
    if itm_real_logits is not None and itm_decoy_logits is not None:
        itm_r = F.binary_cross_entropy_with_logits(
            itm_real_logits.view(-1).float(),
            torch.ones_like(itm_real_logits.view(-1), dtype=torch.float32),
        )
        itm_d = F.binary_cross_entropy_with_logits(
            itm_decoy_logits.view(-1).float(),
            torch.zeros_like(itm_decoy_logits.view(-1), dtype=torch.float32),
        )
        itm_loss = 0.5 * (itm_r + itm_d)

    return {
        "margin_loss": margin_loss,
        "soft_decoy_loss": soft_cls_loss,
        "itm_loss": itm_loss,
    }


def build_cosine_with_warmup_lambda(total_steps: int, warmup_frac: float = 0.10, min_lr_ratio: float = 0.03):
    """Cosine Annealing LR schedule with 10% linear warmup."""
    warmup_steps = max(1, int(total_steps * warmup_frac))

    def _lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return _lr_lambda
