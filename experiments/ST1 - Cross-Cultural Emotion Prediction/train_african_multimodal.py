"""Étape 3.2 — The 5 Champion African-11 Multimodal Models on 'Large' Vision + `afroxlmr_large_cpt_african11` (`train_african_multimodal.py`).

Zero `concat` fusion! Implements ONLY winning anti-decoy multimodal architectures over:
- Text Backbone : `afroxlmr_large_cpt_african11` (12-epoch Stacked LAPT+DAPT+TAPT AfroXLMR-Large, hidden=1024)
- Global Vision : `SigLIP-Large-384 (1024) + DINOv2-Large (1024) + ViT-Large-224 (1024)` = 3,072-dim VRAM cache
- Spatial Patches: `SigLIP-Large-384 (144 tokens) + DINOv2-Large (64 pooled tokens)` = 208 high-capacity 1024-dim spatial tokens
- Chromatic 32D : 32-dim HSV + CIELAB descriptors (`StandardScaler` on train paintings)
- Cultural Tags : Learned Global Language Embedding (64d) + African Macro-Region Embedding (32d: North/West/East/South)

Anti-Collapse & Long-Epoch Regularizers active on all 5 models:
- Modality & Emotional Token Dropout (`p_drop = 0.30`)
- On-the-fly Permuted Decoy Painting Pairs + ITM Head + Visual Margin (`m = 0.15`) + Soft Label Shift (`lambda_vis = 0.40`)
- Differential LR (`text_lr = 1.4e-5`, `fusion_lr = 1.0e-4`) + On-the-fly Gradient Modulation (OGM)
- Fusion-Head R-Drop Symmetric KL (`rdrop_alpha = 0.35`, two stochastic fusion dropout passes at near-zero extra VRAM!)
- Exponential Moving Average (`ModelEMA`, `decay = 0.999`) + Cosine Annealing LR (10% warmup)

Supported Champion Models (`--model_key`):
1. `mm_1`        -> `mm_1_cross_attn_afroxlmr_large_cpt_patches_ep12` (Bidirectional Cross-Modal Patch Attention + Multi-Task Head, 12 ep)
2. `mm_2`        -> `mm_2_gmu_afroxlmr_large_cpt_ep12`                (Gated Multimodal Unit on Large 3-Vis + HSV/LAB, 12 ep)
3. `mm_3`        -> `mm_3_film_afroxlmr_large_cpt_ep12`               (Chromatic & Regional African FiLM Modulation, 12 ep)
4. `mm_4`        -> `mm_4_hybrid_cross_attn_gmu_film_ep12`            (Unified Hybrid: Cross-Attention + Regional/Color FiLM + GMU Gate, 12 ep)
5. `mm_5_region` -> Regional Multimodal Specialist (`North`, `West`, `East`, `South`, Hybrid Cross-Attn+GMU, 10 ep warm-started from `mm_4`)
   `mm_5_merge`  -> Unified `mm_5_regional_multimodal_specialists_ep10`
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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModel, AutoTokenizer

from config import (
    AFRICAN_LANGUAGES,
    AFRICAN_REGIONS,
    AFRICAN_SET,
    ALL_LANGUAGES,
    CHECKPOINTS_DIR,
    DEFAULT_MAX_LENGTH,
    DEFAULT_NUM_WORKERS,
    EMOTIONS,
    POSITIVE_EMOTIONS,
    PREDS_DIR,
    REGION_NAMES,
    SEED,
    build_rebalanced_language_weights,
    configure_torch_hpc,
    format_african_series,
    load_st1_african_and_global_splits,
    load_test_data,
    set_global_seed,
)
from evaluate_african_gate import compute_african11_metrics, save_african_run_and_register
from precompute_large_vision import load_large_visual_caches
from regularizers import (
    ModelEMA,
    PerLanguageAfricanCBFocalLoss,
    build_cosine_with_warmup_lambda,
    compute_decoy_sensitivity_losses,
    symmetric_kl_rdrop_loss,
)


class AttentionPooling(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, seq: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        scores = self.scorer(seq).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)
        w = F.softmax(scores, dim=-1)
        return torch.bmm(w.unsqueeze(1), seq).squeeze(1)


class SwiGLUBlock(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.w1 = nn.Linear(in_dim, hidden_dim)
        self.w2 = nn.Linear(in_dim, hidden_dim)
        self.w3 = nn.Linear(hidden_dim, out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return self.w3(self.drop(F.silu(self.w1(h)) * self.w2(h)))


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_norm(x + self.net(x))


class AfricanChampionMultimodalModel(nn.Module):
    """Supports `mm_cross_attn`, `mm_gmu`, `mm_film`, and `mm_hybrid` (Cross-Attention + FiLM + GMU) + Multi-Task Heads."""

    def __init__(
        self,
        fusion_type: str,
        text_backbone: str,
        vis_global_dim: int = 3072,   # SigLIP-Large (1024) + DINOv2-Large (1024) + ViT-Large (1024)
        vis_patch_dim: int = 1024,    # 208 spatial tokens of dim 1024
        color_dim: int = 32,
        num_langs: int = 28,
        num_regions: int = 5,
        d_common: int = 512,
        num_emotions: int = 8,
        num_art_styles: int = 27,
        num_genres: int = 9,
        multitask: bool = True,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        assert fusion_type in ("mm_cross_attn", "mm_gmu", "mm_film", "mm_hybrid")
        self.fusion_type = fusion_type
        self.multitask = multitask
        self.d_common = d_common

        try:
            self.text_encoder = AutoModel.from_pretrained(text_backbone, attn_implementation="sdpa")
        except Exception:
            self.text_encoder = AutoModel.from_pretrained(text_backbone)

        d_text_raw = self.text_encoder.config.hidden_size
        self.d_text_pooled = d_text_raw * 2
        cult_dim = 64 + 32

        self.lang_emb = nn.Embedding(num_langs, 64)
        self.region_emb = nn.Embedding(num_regions, 32)

        self.vis_norm = nn.LayerNorm(vis_global_dim)
        self.vis_drop = nn.Dropout(dropout)
        self.color_mlp = nn.Sequential(
            nn.LayerNorm(color_dim),
            nn.Linear(color_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, color_dim),
            nn.LayerNorm(color_dim),
        )

        # ITM (Image-Text Matching) Head
        self.itm_text_proj = nn.Sequential(nn.LayerNorm(self.d_text_pooled), nn.Linear(self.d_text_pooled, 256))
        self.itm_vis_proj = nn.Sequential(nn.LayerNorm(vis_global_dim + color_dim), nn.Linear(vis_global_dim + color_dim, 256))
        self.itm_head = nn.Sequential(
            nn.Linear(256 * 3, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

        if fusion_type == "mm_gmu":
            self.t_norm = nn.LayerNorm(self.d_text_pooled + cult_dim)
            self.v_norm = nn.LayerNorm(vis_global_dim + color_dim)
            self.W_t = nn.Linear(self.d_text_pooled + cult_dim, d_common)
            self.W_v = nn.Linear(vis_global_dim + color_dim, d_common)
            self.W_z = nn.Linear(self.d_text_pooled + vis_global_dim + color_dim + cult_dim, d_common)
            nn.init.constant_(self.W_z.bias, 0.45)
            self.post_norm = nn.LayerNorm(d_common)
            self.res_mlp = ResidualMLPBlock(d_common, dropout=dropout)
            cls_in_dim = d_common

        elif fusion_type == "mm_cross_attn":
            self.seq_t_proj = nn.Sequential(nn.LayerNorm(d_text_raw), nn.Linear(d_text_raw, d_common))
            self.seq_v_proj = nn.Sequential(nn.LayerNorm(vis_patch_dim), nn.Linear(vis_patch_dim, d_common))
            self.mha_t2v = nn.MultiheadAttention(embed_dim=d_common, num_heads=8, dropout=dropout, batch_first=True)
            self.mha_v2t = nn.MultiheadAttention(embed_dim=d_common, num_heads=8, dropout=dropout, batch_first=True)
            self.ln_t2v = nn.LayerNorm(d_common)
            self.ln_v2t = nn.LayerNorm(d_common)
            self.pool_t = AttentionPooling(d_common)
            self.pool_v = AttentionPooling(d_common)
            self.glob_v_proj = nn.Sequential(nn.Linear(vis_global_dim, 256), nn.LayerNorm(256), nn.GELU())
            swiglu_in = d_common * 2 + 256 + color_dim + cult_dim
            self.swiglu = SwiGLUBlock(swiglu_in, hidden_dim=d_common * 2, out_dim=d_common, dropout=dropout)
            self.post_norm = nn.LayerNorm(d_common)
            cls_in_dim = d_common

        elif fusion_type == "mm_film":
            cond_dim = vis_global_dim + color_dim + cult_dim
            self.W_t = nn.Sequential(nn.LayerNorm(self.d_text_pooled), nn.Linear(self.d_text_pooled, d_common))
            self.W_v = nn.Sequential(nn.Linear(vis_global_dim, d_common), nn.LayerNorm(d_common), nn.GELU())
            self.film_gen = nn.Sequential(
                nn.LayerNorm(cond_dim),
                nn.Linear(cond_dim, d_common),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_common, d_common * 2),
            )
            nn.init.normal_(self.film_gen[-1].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.film_gen[-1].bias)
            self.film_ln = nn.LayerNorm(d_common)
            self.res_mlp = ResidualMLPBlock(d_common * 2, dropout=dropout)
            cls_in_dim = d_common * 2

        elif fusion_type == "mm_hybrid":
            # 1) Bidirectional Cross-Attention over Spatial Visual Patches
            self.seq_t_proj = nn.Sequential(nn.LayerNorm(d_text_raw), nn.Linear(d_text_raw, d_common))
            self.seq_v_proj = nn.Sequential(nn.LayerNorm(vis_patch_dim), nn.Linear(vis_patch_dim, d_common))
            self.mha_t2v = nn.MultiheadAttention(embed_dim=d_common, num_heads=8, dropout=dropout, batch_first=True)
            self.mha_v2t = nn.MultiheadAttention(embed_dim=d_common, num_heads=8, dropout=dropout, batch_first=True)
            self.ln_t2v = nn.LayerNorm(d_common)
            self.ln_v2t = nn.LayerNorm(d_common)
            self.pool_t = AttentionPooling(d_common)
            self.pool_v = AttentionPooling(d_common)

            # 2) FiLM Modulation by Colors + African Region/Language + Global Vision on `[h_text || c_t2v]`
            self.glob_v_short = nn.Sequential(nn.Linear(vis_global_dim, 256), nn.LayerNorm(256), nn.GELU())
            film_cond_dim = 256 + color_dim + cult_dim
            self.ctx_proj = nn.Sequential(nn.LayerNorm(self.d_text_pooled + d_common), nn.Linear(self.d_text_pooled + d_common, d_common))
            self.film_gen = nn.Sequential(
                nn.LayerNorm(film_cond_dim),
                nn.Linear(film_cond_dim, d_common),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_common, d_common * 2),
            )
            nn.init.normal_(self.film_gen[-1].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.film_gen[-1].bias)
            self.film_ln = nn.LayerNorm(d_common)

            # 3) GMU Gate fusing the FiLM-modulated Cross-Attention branch & Multi-Backbone Visual+Patch+Color branch
            vis_branch_dim = vis_global_dim + d_common + color_dim
            self.v_branch_proj = nn.Sequential(nn.LayerNorm(vis_branch_dim), nn.Linear(vis_branch_dim, d_common))
            self.gmu_gate = nn.Linear(d_common * 2 + cult_dim, d_common)
            nn.init.constant_(self.gmu_gate.bias, 0.45)
            self.swiglu = SwiGLUBlock(d_common, hidden_dim=d_common * 2, out_dim=d_common, dropout=dropout)
            self.res_mlp = ResidualMLPBlock(d_common, dropout=dropout)
            cls_in_dim = d_common

        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(cls_in_dim, num_emotions))
        if multitask:
            self.sentiment_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(cls_in_dim, 2))
            self.art_style_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(cls_in_dim, num_art_styles))
            self.genre_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(cls_in_dim, num_genres))

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        H_T = out.last_hidden_state
        cls_v = H_T[:, 0, :]
        mask_f = attention_mask.unsqueeze(-1).to(H_T.dtype)
        mean_v = (H_T * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        h_text = torch.cat([cls_v, mean_v], dim=-1)
        return h_text, H_T

    def _run_cross_attn(
        self,
        H_T: torch.Tensor,
        attention_mask: torch.Tensor,
        H_V_raw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        H_V_in = (H_V_raw + 0.02 * torch.randn_like(H_V_raw)) if self.training else H_V_raw
        qt = self.seq_t_proj(H_T)
        kv = self.seq_v_proj(H_V_in)

        t2v_out, _ = self.mha_t2v(query=qt, key=kv, value=kv, need_weights=False)
        H_t_from_v = self.ln_t2v(qt + t2v_out)

        key_pad = (attention_mask == 0)
        all_m = key_pad.all(dim=-1)
        if all_m.any():
            key_pad = key_pad.clone()
            key_pad[all_m, 0] = False
        v2t_out, _ = self.mha_v2t(query=kv, key=qt, value=qt, key_padding_mask=key_pad, need_weights=False)
        H_v_from_t = self.ln_v2t(kv + v2t_out)

        c_t2v = self.pool_t(H_t_from_v, mask=attention_mask)
        c_v2t = self.pool_v(H_v_from_t, mask=None)
        return c_t2v, c_v2t

    def fuse_from_encoded_text(
        self,
        h_text: torch.Tensor,
        H_T: torch.Tensor,
        attention_mask: torch.Tensor,
        h_img_raw: torch.Tensor,
        h_color_raw: torch.Tensor,
        global_lang_ids: torch.Tensor,
        region_ids: torch.Tensor,
        H_V_raw: torch.Tensor | None = None,
        modality_drop_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if modality_drop_mask is not None:
            h_text = h_text * modality_drop_mask.to(h_text.dtype)
            H_T = H_T * modality_drop_mask.unsqueeze(-1).to(H_T.dtype)

        h_img = self.vis_drop(self.vis_norm(h_img_raw))
        if self.training:
            h_img = h_img + 0.03 * torch.randn_like(h_img)
        h_color = self.color_mlp(h_color_raw)
        e_cult = torch.cat([self.lang_emb(global_lang_ids), self.region_emb(region_ids)], dim=-1)

        t_itm = F.normalize(self.itm_text_proj(h_text), p=2, dim=-1)
        v_itm = F.normalize(self.itm_vis_proj(torch.cat([h_img, h_color], dim=-1)), p=2, dim=-1)
        itm_logits = self.itm_head(torch.cat([t_itm, v_itm, t_itm * v_itm], dim=-1)).squeeze(-1)

        if self.fusion_type == "mm_gmu":
            t_in = self.t_norm(torch.cat([h_text, e_cult], dim=-1))
            v_in = self.v_norm(torch.cat([h_img, h_color], dim=-1))
            ht = torch.tanh(self.W_t(t_in))
            hv = torch.tanh(self.W_v(v_in))
            z = torch.sigmoid(self.W_z(torch.cat([t_in, v_in], dim=-1)))
            fused = self.res_mlp(self.post_norm(z * ht + (1.0 - z) * hv))

        elif self.fusion_type == "mm_cross_attn":
            assert H_V_raw is not None
            c_t2v, c_v2t = self._run_cross_attn(H_T, attention_mask, H_V_raw)
            glob_v = self.glob_v_proj(h_img)
            fused = self.post_norm(self.swiglu(torch.cat([c_t2v, c_v2t, glob_v, h_color, e_cult], dim=-1)))

        elif self.fusion_type == "mm_film":
            cond = torch.cat([h_img, h_color, e_cult], dim=-1)
            gamma, beta = self.film_gen(cond).chunk(2, dim=-1)
            h_tilde = self.film_ln((1.0 + gamma) * self.W_t(h_text) + beta)
            hv = self.W_v(h_img)
            fused = self.res_mlp(torch.cat([h_tilde, hv], dim=-1))

        elif self.fusion_type == "mm_hybrid":
            assert H_V_raw is not None
            c_t2v, c_v2t = self._run_cross_attn(H_T, attention_mask, H_V_raw)
            glob_short = self.glob_v_short(h_img)
            gamma, beta = self.film_gen(torch.cat([glob_short, h_color, e_cult], dim=-1)).chunk(2, dim=-1)
            ctx_base = self.ctx_proj(torch.cat([h_text, c_t2v], dim=-1))
            h_ctx_film = torch.tanh(self.film_ln((1.0 + gamma) * ctx_base + beta))
            h_vis_branch = torch.tanh(self.v_branch_proj(torch.cat([h_img, c_v2t, h_color], dim=-1)))
            z = torch.sigmoid(self.gmu_gate(torch.cat([h_ctx_film, h_vis_branch, e_cult], dim=-1)))
            gated = z * h_ctx_film + (1.0 - z) * h_vis_branch
            fused = self.res_mlp(gated + self.swiglu(gated))

        res: dict[str, torch.Tensor] = {
            "logits": self.classifier(fused),
            "itm_logits": itm_logits,
            "fused": fused,
        }
        if self.multitask:
            res["sentiment_logits"] = self.sentiment_head(fused)
            res["art_style_logits"] = self.art_style_head(fused)
            res["genre_logits"] = self.genre_head(fused)
        return res


class MultimodalAfricanDataset(Dataset):
    def __init__(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        img_indices: np.ndarray,
        global_lang_ids: np.ndarray,
        region_ids: np.ndarray,
        african_lang_ids: np.ndarray,
        labels: np.ndarray | None = None,
        painting_maj_labels: np.ndarray | None = None,
        sentiment_labels: np.ndarray | None = None,
        art_style_labels: np.ndarray | None = None,
        genre_labels: np.ndarray | None = None,
    ) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.img_indices = img_indices
        self.global_lang_ids = global_lang_ids
        self.region_ids = region_ids
        self.african_lang_ids = african_lang_ids
        self.labels = labels
        self.painting_maj_labels = painting_maj_labels
        self.sentiment_labels = sentiment_labels
        self.art_style_labels = art_style_labels
        self.genre_labels = genre_labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "input_ids": torch.from_numpy(self.input_ids[idx]),
            "attention_mask": torch.from_numpy(self.attention_mask[idx]),
            "img_idx": torch.tensor(self.img_indices[idx], dtype=torch.long),
            "global_lang_ids": torch.tensor(self.global_lang_ids[idx], dtype=torch.long),
            "region_ids": torch.tensor(self.region_ids[idx], dtype=torch.long),
            "african_lang_ids": torch.tensor(self.african_lang_ids[idx], dtype=torch.long),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.painting_maj_labels is not None:
            item["painting_maj_label"] = torch.tensor(self.painting_maj_labels[idx], dtype=torch.long)
        if self.sentiment_labels is not None:
            item["sentiment_labels"] = torch.tensor(self.sentiment_labels[idx], dtype=torch.long)
        if self.art_style_labels is not None:
            item["art_style_labels"] = torch.tensor(self.art_style_labels[idx], dtype=torch.long)
        if self.genre_labels is not None:
            item["genre_labels"] = torch.tensor(self.genre_labels[idx], dtype=torch.long)
        return item


def build_in_batch_decoys(
    img_idx: torch.Tensor,
    real_labels: torch.Tensor,
    painting_maj_labels: torch.Tensor,
    pos_mask_by_class: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B = img_idx.size(0)
    diff_img = img_idx.unsqueeze(1) != img_idx.unsqueeze(0)
    diff_emo = real_labels.unsqueeze(1) != painting_maj_labels.unsqueeze(0)
    real_pos = pos_mask_by_class[real_labels]
    cand_pos = pos_mask_by_class[painting_maj_labels]
    opp_val = real_pos.unsqueeze(1) != cand_pos.unsqueeze(0)

    scores = (
        diff_img.float()
        + (diff_img & diff_emo).float()
        + (diff_img & diff_emo & opp_val).float()
        + 0.25 * torch.rand((B, B), device=img_idx.device)
    )
    scores.fill_diagonal_(-1.0)
    chosen = scores.argmax(dim=1)
    return img_idx[chosen], painting_maj_labels[chosen]


def apply_modality_dropout(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_token_id: int,
    special_ids_tensor: torch.Tensor,
    p_drop: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, L = input_ids.shape
    device = input_ids.device
    drop_flags = torch.rand(B, device=device) < p_drop
    mod_ids = input_ids.clone()
    if drop_flags.any():
        is_special = torch.isin(input_ids, special_ids_tensor)
        valid = (attention_mask.bool()) & (~is_special) & drop_flags.unsqueeze(1)
        tok_mask = (torch.rand((B, L), device=device) < 0.50) & valid
        mod_ids[tok_mask] = mask_token_id

    h_mult = torch.ones((B, 1), dtype=torch.float32, device=device)
    if drop_flags.any():
        strong = drop_flags & (torch.rand(B, device=device) < 0.50)
        mild = drop_flags & (~strong)
        h_mult[strong] = 0.15
        h_mult[mild] = 0.45
    return mod_ids, h_mult


def build_combined_208_large_patches(vis_cache: dict[str, Any], device: torch.device) -> torch.Tensor:
    """Combine `siglip_large_patches` [1658, 144, 1024] + 2x2-pooled `dinov2_large_patches` [1658, 64, 1024] -> [1658, 208, 1024] fp16 on GPU!"""
    sig_p = torch.from_numpy(vis_cache["patches"]["siglip_large"]).to(device, dtype=torch.float16)  # [1658, 144, 1024]
    dino_raw = torch.from_numpy(vis_cache["patches"]["dinov2_large"]).to(device, dtype=torch.float32)  # [1658, 256, 1024]
    N, L_d, D = dino_raw.shape
    grid_d = dino_raw.transpose(1, 2).reshape(N, D, 16, 16)
    dino_64 = F.avg_pool2d(grid_d, kernel_size=2, stride=2).reshape(N, D, 64).transpose(1, 2).to(torch.float16)
    return torch.cat([sig_p, dino_64], dim=1)  # [1658, 208, 1024] (~700 MB VRAM)


@torch.no_grad()
def predict_mm_probs(
    model: AfricanChampionMultimodalModel,
    loader: DataLoader,
    vis_global_gpu: torch.Tensor,
    color_gpu: torch.Tensor,
    vis_patches_gpu: torch.Tensor | None,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    need_p = model.fusion_type in ("mm_cross_attn", "mm_hybrid")
    chunks: list[np.ndarray] = []
    for batch in loader:
        mask_cpu = batch["attention_mask"]
        max_b = max(8, ((int(mask_cpu.sum(dim=1).max().item()) + 7) // 8) * 8)
        ids = batch["input_ids"][:, :max_b].to(device, non_blocking=True)
        mask = mask_cpu[:, :max_b].to(device, non_blocking=True)
        i_idx = batch["img_idx"].to(device, non_blocking=True)
        g_lids = batch["global_lang_ids"].to(device, non_blocking=True)
        r_ids = batch["region_ids"].to(device, non_blocking=True)
        HV = vis_patches_gpu[i_idx].float() if (need_p and vis_patches_gpu is not None) else None

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h_t, H_T = model.encode_text(ids, mask)
            out = model.fuse_from_encoded_text(
                h_text=h_t,
                H_T=H_T,
                attention_mask=mask,
                h_img_raw=vis_global_gpu[i_idx],
                h_color_raw=color_gpu[i_idx],
                global_lang_ids=g_lids,
                region_ids=r_ids,
                H_V_raw=HV,
                modality_drop_mask=None,
            )
            probs = F.softmax(out["logits"].float(), dim=-1)
        chunks.append(probs.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def train_multimodal_african_champion(
    run_name: str,
    family: str,
    fusion_type: str,
    text_backbone: str,
    phase_a_epochs: int = 2,
    phase_b_epochs: int = 10,
    batch_size: int = 64,
    text_lr: float = 1.4e-5,
    fusion_lr: float = 1.0e-4,
    p_drop: float = 0.30,
    margin: float = 0.15,
    lambda_vis: float = 0.40,
    rdrop_alpha: float = 0.35,
    ema_decay: float = 0.999,
    init_state_path: Path | None = None,
    save_state_path: Path | None = None,
    region_filter: str | None = None,
    device_str: str = "cuda:0",
    force: bool = False,
) -> dict[str, Any]:
    existing_m = PREDS_DIR / run_name / "metrics.json"
    if existing_m.is_file() and not force and (save_state_path is None or save_state_path.is_file()):
        print(f"[{run_name}] Already completed, skipping (pass --force to re-run).", flush=True)
        return json.loads(existing_m.read_text(encoding="utf-8"))

    configure_torch_hpc()
    set_global_seed(SEED)
    t0 = time.time()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    train_global_df, train_african_df, _, val_african_df, meta = load_st1_african_and_global_splits()
    test_df = load_test_data()
    test_african_df = test_df[test_df["is_african"]].reset_index(drop=True)

    need_patches = fusion_type in ("mm_cross_attn", "mm_hybrid")
    vis_cache = load_large_visual_caches(load_patches=need_patches)
    image_to_idx = vis_cache["image_to_idx"]
    painting_to_idx = vis_cache["painting_to_idx"]

    vis_global_np = np.concatenate(
        [vis_cache["cls"]["siglip_large"], vis_cache["cls"]["dinov2_large"], vis_cache["cls"]["vit_large"]], axis=-1
    ).astype(np.float32)  # [1658, 3072]
    vis_global_gpu = torch.from_numpy(vis_global_np).to(device)
    color_gpu = torch.from_numpy(vis_cache["color"]).to(device)
    vis_patches_gpu = build_combined_208_large_patches(vis_cache, device) if need_patches else None

    # Majority emotion per painting on global train split for Decoy opposite-emotion matching
    p_maj_map: dict[int, int] = {}
    all_tr_img_idx = np.array([image_to_idx[x] for x in train_global_df["image_name"]], dtype=np.int64)
    for img_i, grp in pd.DataFrame({"img": all_tr_img_idx, "lbl": train_global_df["label"].to_numpy()}).groupby("img"):
        p_maj_map[int(img_i)] = int(np.bincount(grp["lbl"].to_numpy(), minlength=len(EMOTIONS)).argmax())

    tokenizer = AutoTokenizer.from_pretrained(text_backbone, use_fast=True)

    def build_mm_dataset(df_in: pd.DataFrame, is_train: bool, use_decoy_cols: bool = False) -> MultimodalAfricanDataset:
        texts = format_african_series(df_in["language"], df_in["caption"], explicit_region=True)
        enc = tokenizer(texts, truncation=True, max_length=DEFAULT_MAX_LENGTH, padding="max_length", return_tensors="np")
        if use_decoy_cols:
            imgs = np.array([image_to_idx.get(x, painting_to_idx.get(p, 0)) for x, p in zip(df_in["decoy_image_name"], df_in["decoy_painting"])], dtype=np.int64)
        else:
            imgs = np.array([image_to_idx[x] for x in df_in["image_name"]], dtype=np.int64)
        pmaj = np.array([p_maj_map.get(int(i), 0) for i in imgs], dtype=np.int64) if is_train else None
        return MultimodalAfricanDataset(
            input_ids=enc["input_ids"].astype(np.int64),
            attention_mask=enc["attention_mask"].astype(np.int64),
            img_indices=imgs,
            global_lang_ids=df_in["global_lang_id"].to_numpy(),
            region_ids=df_in["region_id"].to_numpy(),
            african_lang_ids=df_in["african_lang_id"].to_numpy(),
            labels=df_in["label"].to_numpy() if "label" in df_in.columns and is_train else (df_in["label"].to_numpy() if "label" in df_in.columns else None),
            painting_maj_labels=pmaj,
            sentiment_labels=df_in["sentiment_label"].to_numpy() if is_train else None,
            art_style_labels=df_in["art_style_label"].to_numpy() if is_train else None,
            genre_labels=df_in["genre_label"].to_numpy() if is_train else None,
        )

    if region_filter is not None:
        reg_langs = set(AFRICAN_REGIONS[region_filter])
        reg_tr = train_african_df[train_african_df["language"].isin(reg_langs)].reset_index(drop=True)
        if region_filter == "North Africa":
            ar_pool = train_global_df[train_global_df["language"] == "Arabic"].reset_index(drop=True)
            n_ar = int(round(len(reg_tr) / 3.0))
            rng = np.random.default_rng(SEED)
            ar_sub = ar_pool.iloc[rng.choice(len(ar_pool), size=min(len(ar_pool), n_ar), replace=False)]
            active_train_df = pd.concat([reg_tr, ar_sub], ignore_index=True)
            sample_weights = np.ones(len(active_train_df), dtype=np.float64)
        else:
            active_train_df = reg_tr
            sample_weights = build_rebalanced_language_weights(active_train_df["language"], power=0.55)
        eval_sub_df = val_african_df[val_african_df["language"].isin(reg_langs)].reset_index(drop=True)
        eval_mask_in_af11 = val_african_df["language"].isin(reg_langs).to_numpy()
        phase_a_epochs = 0
    else:
        active_train_df = train_african_df
        sample_weights = build_rebalanced_language_weights(active_train_df["language"], power=0.55)
        eval_sub_df = val_african_df
        eval_mask_in_af11 = np.ones(len(val_african_df), dtype=bool)

    print(
        f"[{run_name}] Building Multimodal datasets (fusion={fusion_type}, PhaseA={phase_a_epochs}ep+PhaseB={phase_b_epochs}ep, "
        f"vis_global=3072d, patches={'208x1024d' if need_patches else 'None'})...",
        flush=True,
    )

    tr_b_ds = build_mm_dataset(active_train_df, is_train=True)
    va_real_ds = build_mm_dataset(val_african_df, is_train=False, use_decoy_cols=False)
    va_decoy_ds = build_mm_dataset(val_african_df, is_train=False, use_decoy_cols=True)
    te_ds = build_mm_dataset(test_african_df, is_train=False, use_decoy_cols=False)

    nw = min(6, DEFAULT_NUM_WORKERS)
    va_real_loader = DataLoader(va_real_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)
    va_decoy_loader = DataLoader(va_decoy_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)

    model = AfricanChampionMultimodalModel(
        fusion_type=fusion_type,
        text_backbone=text_backbone,
        vis_global_dim=3072,
        vis_patch_dim=1024,
        color_dim=32,
        num_langs=len(ALL_LANGUAGES),
        num_regions=5,
        d_common=512,
        num_emotions=len(EMOTIONS),
        num_art_styles=meta["num_art_styles"],
        num_genres=meta["num_genres"],
        multitask=True,
        dropout=0.25,
    ).float().to(device)

    if init_state_path is not None and init_state_path.is_file():
        print(f"[{run_name}] Warm-loading initial multimodal weights from {init_state_path}", flush=True)
        model.load_state_dict(torch.load(init_state_path, map_location="cpu", weights_only=True), strict=False)

    text_params = list(model.text_encoder.parameters())
    text_ids_set = {id(p) for p in text_params}
    fusion_params = [p for p in model.parameters() if id(p) not in text_ids_set]

    phase_a_target = 36_000
    total_epochs = phase_a_epochs + phase_b_epochs
    steps_a = phase_a_epochs * ((phase_a_target + batch_size - 1) // batch_size)
    steps_b = phase_b_epochs * ((len(tr_b_ds) + batch_size - 1) // batch_size)
    total_steps = max(1, steps_a + steps_b)

    optimizer = torch.optim.AdamW(
        [
            {"params": text_params, "lr": text_lr, "weight_decay": 0.01},
            {"params": fusion_params, "lr": fusion_lr, "weight_decay": 0.01},
        ]
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, build_cosine_with_warmup_lambda(total_steps, warmup_frac=0.10, min_lr_ratio=0.04)
    )
    ema = ModelEMA(model, decay=ema_decay)
    cb_focal = PerLanguageAfricanCBFocalLoss(meta["per_african_lang_class_counts"], beta=0.999, gamma=1.75).to(device)

    special_ids_tensor = torch.tensor(sorted(set(tokenizer.all_special_ids)), dtype=torch.long, device=device)
    mask_token_id = int(tokenizer.mask_token_id if tokenizer.mask_token_id is not None else 0)
    pos_mask_by_class = torch.tensor([e in POSITIVE_EMOTIONS for e in EMOTIONS], dtype=torch.bool, device=device)

    best_sel_score = -1.0
    best_val_probs: np.ndarray | None = None
    best_val_decoy_probs: np.ndarray | None = None
    best_cpu_state: dict[str, torch.Tensor] | None = None

    for ep in range(1, total_epochs + 1):
        in_phase_a = (ep <= phase_a_epochs)
        if in_phase_a:
            rng = np.random.default_rng(SEED + ep * 53)
            af_p = train_global_df[train_global_df["language"].isin(AFRICAN_SET)]
            non_p = train_global_df[~train_global_df["language"].isin(AFRICAN_SET)]
            pa_df = pd.concat(
                [
                    af_p.iloc[rng.choice(len(af_p), size=phase_a_target // 2, replace=False)],
                    non_p.iloc[rng.choice(len(non_p), size=phase_a_target - phase_a_target // 2, replace=False)],
                ],
                ignore_index=True,
            )
            pa_ds = build_mm_dataset(pa_df, is_train=True)
            tr_loader = DataLoader(pa_ds, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=True)
            phase_tag = f"PhaseA {ep}/{phase_a_epochs}"
        else:
            pb_ep = ep - phase_a_epochs
            gen = torch.Generator()
            gen.manual_seed(SEED + pb_ep * 701)
            sampler = WeightedRandomSampler(
                weights=torch.from_numpy(sample_weights).double(),
                num_samples=len(tr_b_ds),
                replacement=True,
                generator=gen,
            )
            tr_loader = DataLoader(tr_b_ds, batch_size=batch_size, sampler=sampler, num_workers=nw, pin_memory=True)
            phase_tag = f"PhaseB {pb_ep}/{phase_b_epochs}"

        model.train()
        sum_cls, sum_mar, sum_itm = 0.0, 0.0, 0.0

        for batch in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            mask_cpu = batch["attention_mask"]
            max_b = max(8, ((int(mask_cpu.sum(dim=1).max().item()) + 7) // 8) * 8)

            ids = batch["input_ids"][:, :max_b].to(device, non_blocking=True)
            mask = mask_cpu[:, :max_b].to(device, non_blocking=True)
            i_idx = batch["img_idx"].to(device, non_blocking=True)
            g_lids = batch["global_lang_ids"].to(device, non_blocking=True)
            r_ids = batch["region_ids"].to(device, non_blocking=True)
            af_lids = batch["african_lang_ids"].to(device, non_blocking=True)
            y_real = batch["labels"].to(device, non_blocking=True)
            p_maj = batch["painting_maj_label"].to(device, non_blocking=True)
            y_sent = batch["sentiment_labels"].to(device, non_blocking=True)
            y_style = batch["art_style_labels"].to(device, non_blocking=True)
            y_genre = batch["genre_labels"].to(device, non_blocking=True)

            mod_ids, h_mult = apply_modality_dropout(ids, mask, mask_token_id, special_ids_tensor, p_drop=p_drop)
            decoy_i_idx, decoy_y = build_in_batch_decoys(i_idx, y_real, p_maj, pos_mask_by_class)

            real_HV = vis_patches_gpu[i_idx].float() if (need_patches and vis_patches_gpu is not None) else None
            decoy_HV = vis_patches_gpu[decoy_i_idx].float() if (need_patches and vis_patches_gpu is not None) else None

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h_t_mod, H_T_mod = model.encode_text(mod_ids, mask)

                # Two stochastic fusion passes on real pair for R-Drop KL consistency at near-zero extra VRAM!
                real_out1 = model.fuse_from_encoded_text(
                    h_t_mod, H_T_mod, mask, vis_global_gpu[i_idx], color_gpu[i_idx], g_lids, r_ids, H_V_raw=real_HV, modality_drop_mask=h_mult
                )
                real_out2 = model.fuse_from_encoded_text(
                    h_t_mod, H_T_mod, mask, vis_global_gpu[i_idx], color_gpu[i_idx], g_lids, r_ids, H_V_raw=real_HV, modality_drop_mask=h_mult
                )
                decoy_out = model.fuse_from_encoded_text(
                    h_t_mod, H_T_mod, mask, vis_global_gpu[decoy_i_idx], color_gpu[decoy_i_idx], g_lids, r_ids, H_V_raw=decoy_HV, modality_drop_mask=None
                )

                loss_cls1 = cb_focal(real_out1["logits"], y_real, african_lang_ids=af_lids)
                loss_cls2 = cb_focal(real_out2["logits"], y_real, african_lang_ids=af_lids)
                loss_cls = 0.5 * (loss_cls1 + loss_cls2) + rdrop_alpha * symmetric_kl_rdrop_loss(real_out1["logits"], real_out2["logits"])

                loss_aux = (
                    0.25 * F.cross_entropy(real_out1["sentiment_logits"], y_sent)
                    + 0.12 * F.cross_entropy(real_out1["art_style_logits"], y_style)
                    + 0.12 * F.cross_entropy(real_out1["genre_logits"], y_genre)
                )

                decoy_losses = compute_decoy_sensitivity_losses(
                    real_logits=real_out1["logits"],
                    decoy_logits=decoy_out["logits"],
                    real_labels=y_real,
                    decoy_labels=decoy_y,
                    itm_real_logits=real_out1["itm_logits"],
                    itm_decoy_logits=decoy_out["itm_logits"],
                    cb_focal=cb_focal,
                    african_lang_ids=af_lids,
                    margin=margin,
                    lambda_vis=lambda_vis,
                )

                loss = (
                    loss_cls
                    + loss_aux
                    + 0.30 * decoy_losses["soft_decoy_loss"]
                    + 0.55 * decoy_losses["margin_loss"]
                    + 0.25 * decoy_losses["itm_loss"]
                )

            loss.backward()

            # On-the-fly Gradient Modulation (OGM)
            with torch.no_grad():
                p_r = F.softmax(real_out1["logits"].detach().float(), dim=-1).gather(1, y_real.unsqueeze(1)).mean()
                p_d = F.softmax(decoy_out["logits"].detach().float(), dim=-1).gather(1, y_real.unsqueeze(1)).mean()
                vis_gap = (p_r - p_d).clamp(min=0.0)
                if vis_gap < margin:
                    kappa = float(1.0 - 0.35 * (1.0 - (vis_gap / margin).item()))
                    for p in text_params:
                        if p.grad is not None:
                            p.grad.mul_(kappa)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ema.update(model)

            sum_cls += float(loss_cls1.item())
            sum_mar += float(decoy_losses["margin_loss"].item())
            sum_itm += float(decoy_losses["itm_loss"].item())

        # Evaluate EMA shadow weights AND live weights on African-11 Real + Synthetic Decoys
        raw_vp = predict_mm_probs(model, va_real_loader, vis_global_gpu, color_gpu, vis_patches_gpu, device)
        raw_vdp = predict_mm_probs(model, va_decoy_loader, vis_global_gpu, color_gpu, vis_patches_gpu, device)
        with ema.apply_shadow(model):
            ema_vp = predict_mm_probs(model, va_real_loader, vis_global_gpu, color_gpu, vis_patches_gpu, device)
            ema_vdp = predict_mm_probs(model, va_decoy_loader, vis_global_gpu, color_gpu, vis_patches_gpu, device)

        def score_candidate(vp_cand: np.ndarray, vdp_cand: np.ndarray) -> tuple[float, dict[str, Any]]:
            m_full = compute_african11_metrics(val_african_df, vp_cand, vdp_cand, track="multimodal", model_name=run_name, family=family)
            if region_filter is not None:
                target_f1 = m_full["regional_f1"][region_filter]
                # Check regional McNemar concordance too (b > c on regional subset)
                g_sub = eval_sub_df["label"].to_numpy()
                pr_sub = np.argmax(vp_cand[eval_mask_in_af11], axis=-1)
                pd_sub = np.argmax(vdp_cand[eval_mask_in_af11], axis=-1)
                b_sub = int(np.sum((pr_sub == g_sub) & (pd_sub != g_sub)))
                c_sub = int(np.sum((pr_sub != g_sub) & (pd_sub == g_sub)))
                gate_ok = (b_sub > c_sub)
            else:
                target_f1 = m_full["macro_f1_african_11"]
                gate_ok = (m_full["gate_status"] == "PASS")
            sel = target_f1 if gate_ok else (target_f1 - 0.15)
            return sel, m_full

        sc_ema, m_ema = score_candidate(ema_vp, ema_vdp)
        sc_raw, m_raw = score_candidate(raw_vp, raw_vdp)
        if sc_ema >= sc_raw:
            chosen_sc, chosen_m, chosen_vp, chosen_vdp, tag_w = sc_ema, m_ema, ema_vp, ema_vdp, "EMA"
        else:
            chosen_sc, chosen_m, chosen_vp, chosen_vdp, tag_w = sc_raw, m_raw, raw_vp, raw_vdp, "RAW"

        print(
            f"  [{run_name} | {phase_tag}] cls={sum_cls/len(tr_loader):.4f} mar={sum_mar/len(tr_loader):.4f} itm={sum_itm/len(tr_loader):.4f} | "
            f"af11_F1={chosen_m['macro_f1_african_11']:.4f} (sel={chosen_sc:.4f}) | McNemar b/c={chosen_m['mcnemar_b_real_wins']}/{chosen_m['mcnemar_c_decoy_wins']} "
            f"p={chosen_m['mcnemar_p_value']:.2e} [{chosen_m['gate_status']}|{tag_w}] ({time.time()-t0:.1f}s)",
            flush=True,
        )

        if (not in_phase_a or phase_b_epochs == 0) and chosen_sc > best_sel_score:
            best_sel_score = chosen_sc
            best_val_probs = chosen_vp
            best_val_decoy_probs = chosen_vdp
            if tag_w == "EMA":
                best_cpu_state = ema.copy_shadow_state_cpu(model)
            else:
                best_cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_cpu_state is not None and best_val_probs is not None and best_val_decoy_probs is not None
    model.load_state_dict(best_cpu_state)

    if save_state_path is not None:
        save_state_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_cpu_state, save_state_path)
        print(f"  [{run_name}] Saved best multimodal checkpoint -> {save_state_path}", flush=True)

    test_probs = predict_mm_probs(model, te_loader, vis_global_gpu, color_gpu, vis_patches_gpu, device)
    elapsed = time.time() - t0

    notes = (
        f"fusion={fusion_type} | text={Path(text_backbone).name} | vis=SigLIP_L+DINOv2_L+ViT_L(3072d)+Color32D | "
        f"PhaseA={phase_a_epochs}ep+PhaseB={phase_b_epochs}ep | DecoyMargin+ITM+ModDrop+RDrop+EMA"
        + (f" | region={region_filter}" if region_filter else "")
    )
    metrics = save_african_run_and_register(
        model_name=run_name,
        track="multimodal",
        family=family,
        val_african_df=val_african_df,
        val_african_probs=best_val_probs,
        val_african_decoy_probs=best_val_decoy_probs,
        test_african_probs=test_probs,
        train_time_sec=elapsed,
        notes=notes,
    )
    print(
        f"[{run_name}] DONE | African-11 F1={metrics['macro_f1_african_11']:.4f} | "
        f"McNemar p={metrics['mcnemar_p_value']:.2e} [{metrics['gate_status']}] ({elapsed:.1f}s)",
        flush=True,
    )
    return metrics


def merge_regional_multimodal_specialists(force: bool = False) -> dict[str, Any]:
    """Combine the 4 Regional Multimodal Specialists (North, West, East, South) into `mm_5_regional_multimodal_specialists_ep10`."""
    run_name = "mm_5_regional_multimodal_specialists_ep10"
    if (PREDS_DIR / run_name / "metrics.json").is_file() and not force:
        return json.loads((PREDS_DIR / run_name / "metrics.json").read_text(encoding="utf-8"))

    _, _, _, val_african_df, _ = load_st1_african_and_global_splits()
    test_african_df = load_test_data()
    test_african_df = test_african_df[test_african_df["is_african"]].reset_index(drop=True)

    merged_val = np.zeros((len(val_african_df), len(EMOTIONS)), dtype=np.float32)
    merged_decoy = np.zeros((len(val_african_df), len(EMOTIONS)), dtype=np.float32)
    merged_test = np.zeros((len(test_african_df), len(EMOTIONS)), dtype=np.float32)
    total_time = 0.0

    for reg in REGION_NAMES:
        slug = reg.lower().replace(" ", "_")
        sub_dir = PREDS_DIR / f"mm_5_spec_{slug}"
        vp = np.load(sub_dir / "val_african_probs.npy")
        vdp = np.load(sub_dir / "val_african_decoy_probs.npy")
        tp = np.load(sub_dir / "test_african_probs.npy")
        total_time += float(json.loads((sub_dir / "metrics.json").read_text())["train_time_sec"])

        reg_langs = set(AFRICAN_REGIONS[reg])
        v_m = val_african_df["language"].isin(reg_langs).to_numpy()
        t_m = test_african_df["language"].isin(reg_langs).to_numpy()
        merged_val[v_m] = vp[v_m]
        merged_decoy[v_m] = vdp[v_m]
        merged_test[t_m] = tp[t_m]

    return save_african_run_and_register(
        model_name=run_name,
        track="multimodal",
        family="Regional Multimodal Specialists (North/West/East/South, 10ep Hybrid CrossAttn+GMU)",
        val_african_df=val_african_df,
        val_african_probs=merged_val,
        val_african_decoy_probs=merged_decoy,
        test_african_probs=merged_test,
        train_time_sec=total_time,
        notes="4 dedicated regional multimodal specialists (North+25%AR, West, East, South) warm-started from mm_4 for 10 epochs",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_key",
        required=True,
        choices=["mm_1", "mm_2", "mm_3", "mm_4", "mm_5_region", "mm_5_merge"],
    )
    parser.add_argument("--region", default=None, choices=REGION_NAMES)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    # Prefer supervised African-warm encoder checkpoint if available (or direct CPT Large backbone as specified!)
    cpt_large_dir = str(CHECKPOINTS_DIR / "afroxlmr_large_cpt_african11")

    if args.model_key == "mm_1":
        train_multimodal_african_champion(
            run_name="mm_1_cross_attn_afroxlmr_large_cpt_patches_ep12",
            family="Bidirectional Cross-Modal Patch Attention (AfroXLMR-Large-CPT + Large 208-Patches, 12ep)",
            fusion_type="mm_cross_attn",
            text_backbone=cpt_large_dir,
            phase_a_epochs=2,
            phase_b_epochs=10,
            batch_size=64,
            device_str=args.device,
            force=args.force,
        )
    elif args.model_key == "mm_2":
        train_multimodal_african_champion(
            run_name="mm_2_gmu_afroxlmr_large_cpt_ep12",
            family="Gated Multimodal Unit GMU (AfroXLMR-Large-CPT + 3xLarge-Vis + Color32D, 12ep)",
            fusion_type="mm_gmu",
            text_backbone=cpt_large_dir,
            phase_a_epochs=2,
            phase_b_epochs=10,
            batch_size=64,
            device_str=args.device,
            force=args.force,
        )
    elif args.model_key == "mm_3":
        train_multimodal_african_champion(
            run_name="mm_3_film_afroxlmr_large_cpt_ep12",
            family="Feature-wise Linear Modulation FiLM (AfroXLMR-Large-CPT + Regional/Color FiLM, 12ep)",
            fusion_type="mm_film",
            text_backbone=cpt_large_dir,
            phase_a_epochs=2,
            phase_b_epochs=10,
            batch_size=64,
            device_str=args.device,
            force=args.force,
        )
    elif args.model_key == "mm_4":
        # Warm-start mm_4's text encoder from txt_2_encoder_backbone if ready (else cpt_large_dir) for extra cross-stage power & diversity!
        txt2_enc = CHECKPOINTS_DIR / "txt_2_encoder_backbone"
        tb_mm4 = str(txt2_enc) if (txt2_enc / "config.json").is_file() else cpt_large_dir
        train_multimodal_african_champion(
            run_name="mm_4_hybrid_cross_attn_gmu_film_ep12",
            family="Unified Hybrid Cross-Attention + Regional/Color FiLM + GMU Gate (12ep)",
            fusion_type="mm_hybrid",
            text_backbone=tb_mm4,
            phase_a_epochs=2,
            phase_b_epochs=10,
            batch_size=64,
            save_state_path=CHECKPOINTS_DIR / "mm_4_best_state.pt",
            device_str=args.device,
            force=args.force,
        )
    elif args.model_key == "mm_5_region":
        assert args.region in REGION_NAMES, "--region required for mm_5_region"
        slug = args.region.lower().replace(" ", "_")
        txt2_enc = CHECKPOINTS_DIR / "txt_2_encoder_backbone"
        tb_mm5 = str(txt2_enc) if (txt2_enc / "config.json").is_file() else cpt_large_dir
        train_multimodal_african_champion(
            run_name=f"mm_5_spec_{slug}",
            family=f"Regional Multimodal Specialist ({args.region}, 10ep Hybrid CrossAttn+GMU)",
            fusion_type="mm_hybrid",
            text_backbone=tb_mm5,
            phase_a_epochs=0,
            phase_b_epochs=10,
            batch_size=48,
            text_lr=8.0e-6,
            fusion_lr=5.0e-5,
            init_state_path=CHECKPOINTS_DIR / "mm_4_best_state.pt",
            region_filter=args.region,
            device_str=args.device,
            force=args.force,
        )
    elif args.model_key == "mm_5_merge":
        merge_regional_multimodal_specialists(force=args.force)


if __name__ == "__main__":
    main()
