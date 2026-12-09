"""Loss engineering for Macro-F1 optimization and Anti-Decoy Multimodal sensitivity."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_effective_class_weights(
    class_counts: list[int] | np.ndarray,
    beta: float = 0.9999,
) -> torch.Tensor:
    """Compute Effective Number of Samples weights: w_c = (1 - beta) / (1 - beta^{N_c}).

    Normalized so mean(w) == 1.0.
    """
    counts = np.asarray(class_counts, dtype=np.float64)
    counts = np.maximum(counts, 1.0)
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / effective_num
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


class ClassBalancedFocalLoss(nn.Module):
    """Class-Balanced Focal Loss: L = - w_y * (1 - p_y)^gamma * log(p_y)."""

    def __init__(
        self,
        class_counts: list[int] | np.ndarray,
        beta: float = 0.9999,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        weights = compute_effective_class_weights(class_counts, beta=beta)
        self.register_buffer("class_weights", weights)
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Supports hard integer targets [B] or soft target distributions [B, C]."""
        log_probs = F.log_softmax(logits.float(), dim=-1)
        probs = log_probs.exp()
        focal_factor = torch.pow(1.0 - probs, self.gamma)
        cb_weights = self.class_weights.to(logits.device).unsqueeze(0)  # [1, C]

        if targets.dim() == 1:
            num_classes = logits.size(-1)
            if self.label_smoothing > 0.0:
                with torch.no_grad():
                    true_dist = torch.full_like(log_probs, self.label_smoothing / (num_classes - 1))
                    true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
                loss = -torch.sum(true_dist * cb_weights * focal_factor * log_probs, dim=-1)
            else:
                pt_log = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
                pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
                wt = self.class_weights.to(logits.device)[targets]
                loss = -wt * torch.pow(1.0 - pt, self.gamma) * pt_log
            return loss.mean()
        else:
            # Soft target distribution q in [B, C]
            loss = -torch.sum(targets.float() * cb_weights * focal_factor * log_probs, dim=-1)
            return loss.mean()


def compute_decoy_sensitivity_losses(
    real_logits: torch.Tensor,
    decoy_logits: torch.Tensor,
    real_labels: torch.Tensor,
    decoy_labels: torch.Tensor,
    itm_real_logits: torch.Tensor | None = None,
    itm_decoy_logits: torch.Tensor | None = None,
    cb_focal: ClassBalancedFocalLoss | None = None,
    margin: float = 0.15,
    lambda_vis: float = 0.42,
) -> dict[str, torch.Tensor]:
    """Compute On-the-fly Decoy Sensitivity Loss + ITM Loss.

    1) Margin loss:
       L_margin = (1/B) sum_i max(0, m - (P(y_i | I_i, T_i) - P(y_i | I_decoy(i), T_i)))
    2) Soft-label decoy classification loss:
       q_decoy = (1 - lambda_vis) * one_hot(y_i) + lambda_vis * one_hot(y_decoy(i))
    3) Image-Text Matching (ITM) binary cross-entropy on real (1) vs decoy (0).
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
        soft_cls_loss = cb_focal(decoy_logits, soft_targets)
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
