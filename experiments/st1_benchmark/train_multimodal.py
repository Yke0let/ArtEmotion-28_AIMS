"""Part II.C — Multimodal Fusion Trainer with All 3 Anti-Modality-Collapse Mechanisms & Decoy Gate Verification.

Implements:
1. Multi-Backbone Visual Cache (ViT + SigLIP + DINOv2 global CLS + Spatial Patch Grids + 32-dim HSV/CIELAB Color)
   loaded directly in RAM/VRAM with zero disk I/O bottleneck during training!
2. Modality Dropout & Emotional Token Masking (p_drop = 0.30: 50% token masking + feature masking on text).
3. On-the-fly Decoy Contrastive Training + ITM Head + Decoy Sensitivity Loss (margin m=0.15 + soft visual label lambda_vis=0.40).
4. Differential Multimodal Learning Rate (1.5e-5 on text encoder vs 9.0e-5 on visual/fusion/classifier) + On-the-fly Gradient Modulation (OGM).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from config import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_NUM_WORKERS,
    EMOTIONS,
    POSITIVE_EMOTIONS,
    PREDS_DIR,
    SEED,
    configure_torch_hpc,
)
from data_utils import format_text_input, load_st1_data, load_test_data, set_global_seed
from evaluate_st1_gate import compute_st1_metrics, official_lang_macro_f1, save_run_outputs_and_register
from losses import ClassBalancedFocalLoss, compute_decoy_sensitivity_losses
from multimodal_models import UnifiedMultimodalEmotionModel
from precompute_multimodal_features import load_cached_visual_features
from train_encoder import build_slanted_triangular_lr_lambda


class MultimodalIndexedDataset(Dataset):
    """Lightweight dataset indexing directly into RAM/VRAM-resident visual & color tensors."""

    def __init__(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        img_indices: np.ndarray,
        lang_ids: np.ndarray,
        labels: np.ndarray | None = None,
        painting_maj_labels: np.ndarray | None = None,
    ) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.img_indices = img_indices
        self.lang_ids = lang_ids
        self.labels = labels
        self.painting_maj_labels = painting_maj_labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "input_ids": torch.from_numpy(self.input_ids[idx]),
            "attention_mask": torch.from_numpy(self.attention_mask[idx]),
            "img_idx": torch.tensor(self.img_indices[idx], dtype=torch.long),
            "lang_ids": torch.tensor(self.lang_ids[idx], dtype=torch.long),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.painting_maj_labels is not None:
            item["painting_maj_label"] = torch.tensor(self.painting_maj_labels[idx], dtype=torch.long)
        return item


def build_in_batch_decoys(
    img_idx: torch.Tensor,
    real_labels: torch.Tensor,
    painting_maj_labels: torch.Tensor,
    pos_mask_by_class: torch.Tensor,  # [8] bool tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """For each row i in batch, select another row j in batch with img_idx[j] != img_idx[i]
    and painting_maj_labels[j] != real_labels[i] (preferring opposite sentiment valence)."""
    B = img_idx.size(0)
    diff_img = img_idx.unsqueeze(1) != img_idx.unsqueeze(0)  # [B, B]
    diff_emo = real_labels.unsqueeze(1) != painting_maj_labels.unsqueeze(0)  # [B, B]

    real_pos = pos_mask_by_class[real_labels]          # [B]
    cand_pos = pos_mask_by_class[painting_maj_labels]  # [B]
    opp_valence = real_pos.unsqueeze(1) != cand_pos.unsqueeze(0)  # [B, B]

    # Score candidate matrix: 3.0 for diff_img & diff_emo & opp_valence, 2.0 for diff_img & diff_emo, 1.0 for diff_img
    scores = (
        diff_img.float() * 1.0
        + (diff_img & diff_emo).float() * 1.0
        + (diff_img & diff_emo & opp_valence).float() * 1.0
        + 0.25 * torch.rand((B, B), device=img_idx.device)
    )
    scores.fill_diagonal_(-1.0)
    chosen_j = scores.argmax(dim=1)
    return img_idx[chosen_j], painting_maj_labels[chosen_j]


def apply_emotional_token_and_modality_dropout(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_token_id: int,
    special_ids_tensor: torch.Tensor,
    p_drop: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mechanism 1: For p_drop (30%) of examples in batch, mask 50% of text tokens AND attenuate h_text
    (or zero out h_text for half of dropped samples) so the model MUST rely on painting + color features."""
    B, L = input_ids.shape
    device = input_ids.device
    drop_flags = torch.rand(B, device=device) < p_drop  # [B]

    mod_ids = input_ids.clone()
    if drop_flags.any():
        is_special = torch.isin(mod_ids, special_ids_tensor) | (attention_mask == 0)
        tok_mask = (torch.rand((B, L), device=device) < 0.50) & (~is_special) & drop_flags.unsqueeze(1)
        mod_ids[tok_mask] = mask_token_id

    # For half of the p_drop rows (15% of batch), apply strong feature attenuation (0.15x) on h_text
    strong_drop = drop_flags & (torch.rand(B, device=device) < 0.50)
    h_mult = torch.ones((B, 1), device=device, dtype=torch.float32)
    h_mult[drop_flags] = 0.55
    h_mult[strong_drop] = 0.10
    return mod_ids, h_mult


@torch.no_grad()
def predict_multimodal_probs(
    model: UnifiedMultimodalEmotionModel,
    loader: DataLoader,
    vis_global_gpu: torch.Tensor,
    color_gpu: torch.Tensor,
    vis_patches_cpu_or_gpu: torch.Tensor | None,
    device: torch.device,
    use_amp: bool = True,
) -> np.ndarray:
    model.eval()
    probs_list: list[np.ndarray] = []
    need_patches = model.fusion_type == "mm_cross_attn"

    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        i_idx = batch["img_idx"].to(device, non_blocking=True)
        lids = batch["lang_ids"].to(device, non_blocking=True)

        h_img = vis_global_gpu[i_idx]
        h_col = color_gpu[i_idx]
        H_V = None
        if need_patches and vis_patches_cpu_or_gpu is not None:
            if vis_patches_cpu_or_gpu.device == device:
                H_V = vis_patches_cpu_or_gpu[i_idx].float()
            else:
                H_V = vis_patches_cpu_or_gpu[i_idx.cpu()].to(device, non_blocking=True).float()

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda" and use_amp)):
            out = model(ids, mask, h_img, h_col, lids, H_V=H_V)
            logits = out["logits"].float()

        probs_list.append(F.softmax(logits, dim=-1).cpu().numpy())

    return np.concatenate(probs_list, axis=0)


def train_multimodal_experiment(
    run_name: str,
    fusion_type: str,
    text_backbone: str,
    vis_backbones: list[str] = ("vit", "siglip", "dinov2"),
    patch_backbone: str = "siglip",
    epochs: int = 4,
    batch_size: int = 128,
    text_lr: float = 1.5e-5,
    fusion_lr: float = 9.0e-5,
    p_drop: float = 0.30,
    margin: float = 0.15,
    lambda_vis: float = 0.40,
    ogm_alpha: float = 0.35,
    cb_beta: float = 0.999,
    focal_gamma: float = 1.0,
    device_str: str = "cuda:0",
    patience: int = 0,
    force: bool = False,
) -> dict[str, Any]:
    existing_metrics = PREDS_DIR / run_name / "metrics.json"
    if existing_metrics.is_file() and not force:
        print(f"[{run_name}] Already evaluated, skipping.")
        return json.loads(existing_metrics.read_text(encoding="utf-8"))

    configure_torch_hpc()
    set_global_seed(SEED)
    t0 = time.time()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    train_df, val_df, meta = load_st1_data()
    test_df = load_test_data()

    need_patches = fusion_type == "mm_cross_attn"
    vis_cache = load_cached_visual_features(
        backbones=sorted(set(list(vis_backbones) + ([patch_backbone] if need_patches else []))),
        load_patches=need_patches,
        mmap=False,
    )
    img_to_idx = vis_cache["image_to_idx"]

    # Concatenate requested global CLS embeddings (e.g. ViT + SigLIP + DINOv2 -> 2304 dims)
    # Fit L2-normalization per backbone so all 3 backbones have balanced norm scale!
    cls_blocks: list[np.ndarray] = []
    for b in vis_backbones:
        arr = vis_cache["cls"][b].astype(np.float32)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True).clip(min=1e-6)
        cls_blocks.append(arr / norms)
    vis_global_np = np.concatenate(cls_blocks, axis=-1)  # [1658, 768 * len(vis_backbones)]
    vis_global_gpu = torch.from_numpy(vis_global_np).to(device)
    color_gpu = torch.from_numpy(vis_cache["color"].astype(np.float32)).to(device)

    vis_patches_tensor: torch.Tensor | None = None
    vis_patch_dim = 768
    if need_patches:
        # 1,658 * 196 * 768 * 2B = 499 MB -> fits effortlessly directly in L40S 46GB VRAM!
        p_arr = vis_cache["patches"][patch_backbone]  # [1658, L_v, 768] float16
        vis_patch_dim = int(p_arr.shape[-1])
        vis_patches_tensor = torch.from_numpy(p_arr).to(device)

    # Compute majority emotion per training painting for clean decoy soft-label supervision
    painting_maj: dict[str, int] = {}
    for p_name, grp in train_df.groupby("painting"):
        cnt = np.bincount(grp["label"].to_numpy(), minlength=len(EMOTIONS))
        painting_maj[p_name] = int(np.argmax(cnt))
    tr_painting_maj = np.array([painting_maj[p] for p in train_df["painting"]], dtype=np.int64)

    print(f"[{run_name}] Tokenizing captions with {text_backbone} & building RAM/VRAM-indexed loaders...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(text_backbone, use_fast=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(text_backbone, use_fast=False)
    tr_texts = format_text_input(train_df["caption"], train_df["language"], fmt="lang_prefix")
    va_texts = format_text_input(val_df["caption"], val_df["language"], fmt="lang_prefix")
    te_texts = format_text_input(test_df["caption"], test_df["language"], fmt="lang_prefix")

    def tok_np(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        enc = tokenizer(texts, truncation=True, max_length=DEFAULT_MAX_LENGTH, padding="max_length", return_tensors="np")
        return enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)

    tr_ids, tr_mask = tok_np(tr_texts)
    va_ids, va_mask = tok_np(va_texts)
    te_ids, te_mask = tok_np(te_texts)

    tr_img_idx = np.array([img_to_idx[x] for x in train_df["image_name"]], dtype=np.int64)
    va_img_idx = np.array([img_to_idx[x] for x in val_df["image_name"]], dtype=np.int64)
    va_decoy_img_idx = np.array([img_to_idx[x] for x in val_df["decoy_image_name"]], dtype=np.int64)
    te_img_idx = np.array([img_to_idx[x] for x in test_df["image_name"]], dtype=np.int64)

    tr_ds = MultimodalIndexedDataset(tr_ids, tr_mask, tr_img_idx, train_df["lang_id"].to_numpy(), train_df["label"].to_numpy(), tr_painting_maj)
    va_real_ds = MultimodalIndexedDataset(va_ids, va_mask, va_img_idx, val_df["lang_id"].to_numpy(), val_df["label"].to_numpy())
    va_decoy_ds = MultimodalIndexedDataset(va_ids, va_mask, va_decoy_img_idx, val_df["lang_id"].to_numpy(), val_df["label"].to_numpy())
    te_ds = MultimodalIndexedDataset(te_ids, te_mask, te_img_idx, test_df["lang_id"].to_numpy())

    nw = min(8, DEFAULT_NUM_WORKERS)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=nw, pin_memory=True, persistent_workers=(nw > 0), prefetch_factor=4 if nw > 0 else None)
    va_real_loader = DataLoader(va_real_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)
    va_decoy_loader = DataLoader(va_decoy_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)

    is_deberta = "deberta" in text_backbone.lower()
    model = UnifiedMultimodalEmotionModel(
        fusion_type=fusion_type,
        text_backbone=text_backbone,
        vis_global_dim=vis_global_np.shape[1],
        vis_patch_dim=vis_patch_dim,
        color_dim=32,
        d_common=512,
        num_classes=len(EMOTIONS),
    )
    if is_deberta:
        model = model.float()
    else:
        model = model.float()
    use_amp = (device.type == "cuda") and (not is_deberta)
    model = model.to(device)

    # Mechanism 3: Differential Multimodal Learning Rate (low LR on text encoder, ~6x higher on visual/fusion/heads)
    text_params = list(model.text_encoder.parameters())
    text_param_ids = {id(p) for p in text_params}
    fusion_params = [p for p in model.parameters() if id(p) not in text_param_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": text_params, "lr": text_lr, "weight_decay": 0.01},
            {"params": fusion_params, "lr": fusion_lr, "weight_decay": 0.02},
        ]
    )
    total_steps = epochs * len(tr_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, build_slanted_triangular_lr_lambda(total_steps, cut_frac=0.10))

    cb_focal = ClassBalancedFocalLoss(meta["train_class_counts"], beta=cb_beta, gamma=focal_gamma).to(device)
    special_ids_tensor = torch.tensor(sorted(tokenizer.all_special_ids), dtype=torch.long, device=device)
    mask_token_id = tokenizer.mask_token_id if tokenizer.mask_token_id is not None else 0
    pos_mask_by_class = torch.tensor([e in POSITIVE_EMOTIONS for e in EMOTIONS], dtype=torch.bool, device=device)

    best_score = -1.0
    best_val_probs = None
    best_val_decoy_probs = None
    best_state = None
    no_improve = 0

    print(
        f"[{run_name}] Training {fusion_type} | vis={'+'.join(vis_backbones)} | "
        f"text_lr={text_lr} fusion_lr={fusion_lr} p_drop={p_drop} margin={margin} lambda_vis={lambda_vis}"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        sum_cls, sum_mar, sum_itm = 0.0, 0.0, 0.0

        for step, batch in enumerate(tr_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            mask_cpu = batch["attention_mask"]
            max_b = max(8, ((int(mask_cpu.sum(dim=1).max().item()) + 7) // 8) * 8)
            ids = batch["input_ids"][:, :max_b].to(device, non_blocking=True)
            mask = mask_cpu[:, :max_b].to(device, non_blocking=True)
            i_idx = batch["img_idx"].to(device, non_blocking=True)
            lids = batch["lang_ids"].to(device, non_blocking=True)
            y_real = batch["labels"].to(device, non_blocking=True)
            p_maj = batch["painting_maj_label"].to(device, non_blocking=True)

            # Mechanism 1: Modality Dropout & Emotional Token Masking (p_drop = 0.30)
            mod_ids, h_mult = apply_emotional_token_and_modality_dropout(
                ids, mask, mask_token_id, special_ids_tensor, p_drop=p_drop
            )

            # Mechanism 2: On-the-fly Decoy Pair Construction (different painting & different majority emotion)
            decoy_i_idx, decoy_y = build_in_batch_decoys(i_idx, y_real, p_maj, pos_mask_by_class)

            real_h_img = vis_global_gpu[i_idx]
            real_h_col = color_gpu[i_idx]
            decoy_h_img = vis_global_gpu[decoy_i_idx]
            decoy_h_col = color_gpu[decoy_i_idx]

            real_HV = vis_patches_tensor[i_idx].float() if (need_patches and vis_patches_tensor is not None) else None
            decoy_HV = vis_patches_tensor[decoy_i_idx].float() if (need_patches and vis_patches_tensor is not None) else None

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                # Encode text ONCE (with modality-dropped tokens for real pass)
                h_text_mod, H_T_mod = model.encode_text(mod_ids, mask)
                real_out = model.fuse_from_encoded_text(
                    h_text=h_text_mod,
                    H_T=H_T_mod,
                    attention_mask=mask,
                    h_img_raw=real_h_img,
                    h_color_raw=real_h_col,
                    lang_ids=lids,
                    H_V_raw=real_HV,
                    modality_drop_mask=h_mult,
                )

                # Reuse clean un-attenuated text encoding on the decoy image to enforce genuine visual sensitivity!
                decoy_out = model.fuse_from_encoded_text(
                    h_text=h_text_mod,
                    H_T=H_T_mod,
                    attention_mask=mask,
                    h_img_raw=decoy_h_img,
                    h_color_raw=decoy_h_col,
                    lang_ids=lids,
                    H_V_raw=decoy_HV,
                    modality_drop_mask=None,
                )

                loss_cls = cb_focal(real_out["logits"], y_real)
                decoy_losses = compute_decoy_sensitivity_losses(
                    real_logits=real_out["logits"],
                    decoy_logits=decoy_out["logits"],
                    real_labels=y_real,
                    decoy_labels=decoy_y,
                    itm_real_logits=real_out["itm_logits"],
                    itm_decoy_logits=decoy_out["itm_logits"],
                    cb_focal=cb_focal,
                    margin=margin,
                    lambda_vis=lambda_vis,
                )

                loss = (
                    loss_cls
                    + 0.30 * decoy_losses["soft_decoy_loss"]
                    + 0.55 * decoy_losses["margin_loss"]
                    + 0.25 * decoy_losses["itm_loss"]
                )

            loss.backward()

            # Mechanism 3B: On-the-fly Gradient Modulation (OGM) — prevent text encoder gradients from starving vision
            if ogm_alpha > 0.0:
                with torch.no_grad():
                    p_r = F.softmax(real_out["logits"].detach().float(), dim=-1).gather(1, y_real.unsqueeze(1)).mean()
                    p_d = F.softmax(decoy_out["logits"].detach().float(), dim=-1).gather(1, y_real.unsqueeze(1)).mean()
                    vis_gap = (p_r - p_d).clamp(min=0.0)
                    # When visual sensitivity gap is still below margin, attenuate text encoder gradients
                    if vis_gap < margin:
                        kappa = float(1.0 - ogm_alpha * (1.0 - (vis_gap / margin).item()))
                        for p in text_params:
                            if p.grad is not None:
                                p.grad.mul_(kappa)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            sum_cls += float(loss_cls.item())
            sum_mar += float(decoy_losses["margin_loss"].item())
            sum_itm += float(decoy_losses["itm_loss"].item())

        # Evaluate on BOTH real validation set AND Synthetic Validation Decoys!
        val_probs = predict_multimodal_probs(model, va_real_loader, vis_global_gpu, color_gpu, vis_patches_tensor, device, use_amp=use_amp)
        val_decoy_probs = predict_multimodal_probs(model, va_decoy_loader, vis_global_gpu, color_gpu, vis_patches_tensor, device, use_amp=use_amp)

        ep_metrics = compute_st1_metrics(
            val_df=val_df,
            val_probs=val_probs,
            val_decoy_probs=val_decoy_probs,
            track="multimodal",
            model_name=run_name,
            family=f"Multimodal ({fusion_type})",
        )
        f1_28 = ep_metrics["macro_f1_28"]
        p_mcn = ep_metrics["mcnemar_p_value"]
        b_win = ep_metrics["mcnemar_b_real_wins"]
        c_win = ep_metrics["mcnemar_c_decoy_wins"]
        gate = ep_metrics["gate_status"]
        print(
            f"  [{run_name}] Epoch {epoch}/{epochs} | cls={sum_cls/len(tr_loader):.4f} mar={sum_mar/len(tr_loader):.4f} "
            f"itm={sum_itm/len(tr_loader):.4f} | val_F1_28={f1_28:.4f} (decoy_F1={ep_metrics['macro_f1_decoy_28']:.4f}) | "
            f"McNemar b/c={b_win}/{c_win} p={p_mcn:.2e} [{gate}] ({time.time() - t0:.1f}s)",
            flush=True,
        )

        # Select checkpoint that passes McNemar Decoy Gate with highest Macro-F1 (28 langs)
        selection_score = f1_28 if gate == "PASS" else (f1_28 - 0.10)
        if selection_score > best_score:
            best_score = selection_score
            best_val_probs = val_probs
            best_val_decoy_probs = val_decoy_probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f"  [{run_name}] Early stopping triggered at epoch {epoch}/{epochs} (best_score={best_score:.4f})", flush=True)
                break

    assert best_state is not None and best_val_probs is not None and best_val_decoy_probs is not None
    model.load_state_dict(best_state)
    test_probs = predict_multimodal_probs(model, te_loader, vis_global_gpu, color_gpu, vis_patches_tensor, device, use_amp=use_amp)
    elapsed = time.time() - t0

    metrics = save_run_outputs_and_register(
        model_name=run_name,
        track="multimodal",
        family=f"Multimodal Fusion ({fusion_type})",
        val_df=val_df,
        val_probs=best_val_probs,
        val_decoy_probs=best_val_decoy_probs,
        test_probs=test_probs,
        train_time_sec=elapsed,
        notes=f"text={Path(text_backbone).name} | vis={'+'.join(vis_backbones)}+Color32D | ModDrop={p_drop}+DecoyMargin+ITM+OGM | epochs={epochs}",
    )
    print(
        f"[{run_name}] DONE | Best Val Macro-F1: {metrics['macro_f1_28']:.4f} | "
        f"McNemar p={metrics['mcnemar_p_value']:.2e} [{metrics['gate_status']}] ({elapsed:.1f}s)"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--fusion_type", required=True, choices=["mm_concat", "mm_gmu", "mm_cross_attn", "mm_film"])
    parser.add_argument("--text_backbone", required=True)
    parser.add_argument("--vis_backbones", default="vit,siglip,dinov2", help="Comma-separated subset of vit,siglip,dinov2")
    parser.add_argument("--patch_backbone", default="siglip", choices=["vit", "siglip", "dinov2"])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--text_lr", type=float, default=1.5e-5)
    parser.add_argument("--fusion_lr", type=float, default=9.0e-5)
    parser.add_argument("--p_drop", type=float, default=0.30)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--lambda_vis", type=float, default=0.40)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    vis_list = [x.strip() for x in args.vis_backbones.split(",") if x.strip()]
    train_multimodal_experiment(
        run_name=args.run_name,
        fusion_type=args.fusion_type,
        text_backbone=args.text_backbone,
        vis_backbones=vis_list,
        patch_backbone=args.patch_backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        text_lr=args.text_lr,
        fusion_lr=args.fusion_lr,
        p_drop=args.p_drop,
        margin=args.margin,
        lambda_vis=args.lambda_vis,
        device_str=args.device,
        patience=args.patience,
        force=args.force,
    )


if __name__ == "__main__":
    main()
