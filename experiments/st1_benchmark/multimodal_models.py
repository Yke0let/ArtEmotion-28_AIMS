"""Part II.B — 4 Multimodal Fusion Architectures with ITM & Anti-Collapse Conditioning.

Implements exact specifications for:
1. `mm_concat`     : Modality projections to d=512, concatenation [h_t || h_v || h_c || e_lang] + Residual LayerNorm MLP
2. `mm_gmu`        : Gated Multimodal Unit (h_fused = z * tanh(W_t[h_text||e_lang]) + (1-z) * tanh(W_v[h_img||h_color]))
3. `mm_cross_attn` : Bidirectional Cross-Modal Attention (Text Tokens <-> Image Spatial Patches) + Attention Pooling + SwiGLU
4. `mm_film`       : Feature-wise Linear Modulation of Text by Image + Color + Cultural Language Embedding ((1+gamma)*W_t h_text + beta)
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class AttentionPooling(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, seq: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        scores = self.scorer(seq).squeeze(-1)  # [B, L]
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)
        weights = F.softmax(scores, dim=-1)
        return torch.bmm(weights.unsqueeze(1), seq).squeeze(1)


class SwiGLUBlock(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.w1 = nn.Linear(in_dim, hidden_dim)
        self.w2 = nn.Linear(in_dim, hidden_dim)
        self.w3 = nn.Linear(hidden_dim, out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gated = F.silu(self.w1(h)) * self.w2(h)
        return self.w3(self.drop(gated))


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


class UnifiedMultimodalEmotionModel(nn.Module):
    def __init__(
        self,
        fusion_type: str,
        text_backbone: str,
        vis_global_dim: int = 2304,   # e.g. ViT (768) + SigLIP (768) + DINOv2 (768)
        vis_patch_dim: int = 768,     # e.g. SigLIP or ViT spatial patch dim
        color_dim: int = 32,
        num_langs: int = 28,
        lang_dim: int = 64,
        d_common: int = 512,
        num_classes: int = 8,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        assert fusion_type in ("mm_concat", "mm_gmu", "mm_cross_attn", "mm_film")
        self.fusion_type = fusion_type
        self.d_common = d_common

        try:
            self.text_encoder = AutoModel.from_pretrained(text_backbone, attn_implementation="sdpa")
        except Exception:
            self.text_encoder = AutoModel.from_pretrained(text_backbone)

        d_text_raw = self.text_encoder.config.hidden_size
        self.d_text_pooled = d_text_raw * 2  # [CLS || MaskedMeanPool]

        # Cultural language embedding e_lang in R^64
        self.lang_emb = nn.Embedding(num_langs, lang_dim)

        # Normalized visual & chromatic input encoders (prevents visual overfitting to 1,572 train paintings)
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

        # Cross-modal ITM (Image-Text Matching) bilinear/interaction projection
        self.itm_text_proj = nn.Sequential(nn.LayerNorm(self.d_text_pooled), nn.Linear(self.d_text_pooled, 256))
        self.itm_vis_proj = nn.Sequential(nn.LayerNorm(vis_global_dim + color_dim), nn.Linear(vis_global_dim + color_dim, 256))
        self.itm_head = nn.Sequential(
            nn.Linear(256 * 3, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

        if fusion_type == "mm_concat":
            self.proj_t = nn.Sequential(nn.LayerNorm(self.d_text_pooled), nn.Linear(self.d_text_pooled, d_common), nn.GELU())
            self.proj_v = nn.Sequential(nn.Linear(vis_global_dim, d_common), nn.LayerNorm(d_common), nn.GELU())
            self.proj_c = nn.Sequential(nn.Linear(color_dim, d_common), nn.LayerNorm(d_common), nn.GELU())
            self.proj_l = nn.Sequential(nn.Linear(lang_dim, d_common), nn.LayerNorm(d_common), nn.GELU())
            self.compress = nn.Linear(d_common * 4, d_common * 2)
            self.res_mlp = ResidualMLPBlock(d_common * 2, dropout=dropout)
            cls_in_dim = d_common * 2

        elif fusion_type == "mm_gmu":
            # h_t = tanh(W_t [h_text || e_lang]), h_v = tanh(W_v [h_img || h_color])
            # z = sigmoid(W_z [h_text || h_img || h_color || e_lang])
            # h_fused = z * h_t + (1 - z) * h_v
            self.t_norm = nn.LayerNorm(self.d_text_pooled + lang_dim)
            self.v_norm = nn.LayerNorm(vis_global_dim + color_dim)
            self.W_t = nn.Linear(self.d_text_pooled + lang_dim, d_common)
            self.W_v = nn.Linear(vis_global_dim + color_dim, d_common)
            self.W_z = nn.Linear(self.d_text_pooled + vis_global_dim + color_dim + lang_dim, d_common)
            # Bias gate slightly so visual branch starts active (~0.65 text / 0.35 vision)
            nn.init.constant_(self.W_z.bias, 0.5)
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
            swiglu_in = d_common * 2 + 256 + color_dim + lang_dim
            self.swiglu = SwiGLUBlock(swiglu_in, hidden_dim=d_common * 2, out_dim=d_common, dropout=dropout)
            self.post_norm = nn.LayerNorm(d_common)
            cls_in_dim = d_common

        elif fusion_type == "mm_film":
            # (gamma, beta) from [h_img || h_color || e_lang]
            cond_dim = vis_global_dim + color_dim + lang_dim
            self.W_t = nn.Sequential(nn.LayerNorm(self.d_text_pooled), nn.Linear(self.d_text_pooled, d_common))
            self.W_v = nn.Sequential(nn.Linear(vis_global_dim, d_common), nn.LayerNorm(d_common), nn.GELU())
            self.film_gen = nn.Sequential(
                nn.LayerNorm(cond_dim),
                nn.Linear(cond_dim, d_common),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_common, d_common * 2),
            )
            # Initialize last FiLM layer near zero so (1 + gamma) ~ 1, beta ~ 0 at step 0
            nn.init.normal_(self.film_gen[-1].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.film_gen[-1].bias)
            self.film_ln = nn.LayerNorm(d_common)
            self.res_mlp = ResidualMLPBlock(d_common * 2, dropout=dropout)
            cls_in_dim = d_common * 2

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(cls_in_dim, num_classes),
        )

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        H_T = out.last_hidden_state  # [B, L_t, D_raw]
        cls_v = H_T[:, 0, :]
        mask_f = attention_mask.unsqueeze(-1).to(H_T.dtype)
        mean_v = (H_T * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        h_text = torch.cat([cls_v, mean_v], dim=-1)
        return h_text, H_T

    def fuse_from_encoded_text(
        self,
        h_text: torch.Tensor,
        H_T: torch.Tensor,
        attention_mask: torch.Tensor,
        h_img_raw: torch.Tensor,
        h_color_raw: torch.Tensor,
        lang_ids: torch.Tensor,
        H_V_raw: torch.Tensor | None = None,
        modality_drop_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Fuse already-encoded text features with visual, color, and cultural language representations.

        Allows reusing (h_text, H_T) on both real (I_i, T_i) and on-the-fly decoy (I_decoy(i), T_i) pairs!
        """
        if modality_drop_mask is not None:
            # modality_drop_mask: [B, 1] float multiplier (e.g. 0.0 or 0.5 dropout on text representation)
            h_text = h_text * modality_drop_mask.to(h_text.dtype)
            H_T = H_T * modality_drop_mask.unsqueeze(-1).to(H_T.dtype)

        h_img = self.vis_drop(self.vis_norm(h_img_raw))
        if self.training:
            # Mild Gaussian feature jitter prevents memorizing the 1,572 training paintings
            h_img = h_img + 0.03 * torch.randn_like(h_img)
        h_color = self.color_mlp(h_color_raw)
        e_lang = self.lang_emb(lang_ids)

        # ITM interaction score (image-text semantic & chromatic consistency)
        t_itm = F.normalize(self.itm_text_proj(h_text), p=2, dim=-1)
        v_itm = F.normalize(self.itm_vis_proj(torch.cat([h_img, h_color], dim=-1)), p=2, dim=-1)
        itm_feat = torch.cat([t_itm, v_itm, t_itm * v_itm], dim=-1)
        itm_logits = self.itm_head(itm_feat).squeeze(-1)  # [B]

        if self.fusion_type == "mm_concat":
            ht = self.proj_t(h_text)
            hv = self.proj_v(h_img)
            hc = self.proj_c(h_color)
            hl = self.proj_l(e_lang)
            cat = torch.cat([ht, hv, hc, hl], dim=-1)
            fused = self.res_mlp(F.gelu(self.compress(cat)))

        elif self.fusion_type == "mm_gmu":
            t_in = self.t_norm(torch.cat([h_text, e_lang], dim=-1))
            v_in = self.v_norm(torch.cat([h_img, h_color], dim=-1))
            ht = torch.tanh(self.W_t(t_in))
            hv = torch.tanh(self.W_v(v_in))
            z = torch.sigmoid(self.W_z(torch.cat([t_in, v_in], dim=-1)))
            fused = self.res_mlp(self.post_norm(z * ht + (1.0 - z) * hv))

        elif self.fusion_type == "mm_cross_attn":
            assert H_V_raw is not None, "mm_cross_attn requires spatial patch tokens H_V_raw"
            if self.training:
                H_V_in = H_V_raw + 0.02 * torch.randn_like(H_V_raw)
            else:
                H_V_in = H_V_raw
            qt = self.seq_t_proj(H_T)     # [B, L_t, d]
            kv = self.seq_v_proj(H_V_in)  # [B, L_v, d]

            # Text -> Image patches cross-attention
            t2v_out, _ = self.mha_t2v(query=qt, key=kv, value=kv, need_weights=False)
            H_t_from_v = self.ln_t2v(qt + t2v_out)

            # Image patches -> Text cross-attention (masking padded text tokens)
            key_pad_mask = (attention_mask == 0)
            # Ensure no row is 100% masked to prevent NaN in softmax
            all_masked = key_pad_mask.all(dim=-1)
            if all_masked.any():
                key_pad_mask = key_pad_mask.clone()
                key_pad_mask[all_masked, 0] = False
            v2t_out, _ = self.mha_v2t(query=kv, key=qt, value=qt, key_padding_mask=key_pad_mask, need_weights=False)
            H_v_from_t = self.ln_v2t(kv + v2t_out)

            pooled_t = self.pool_t(H_t_from_v, mask=attention_mask)
            pooled_v = self.pool_v(H_v_from_t, mask=None)
            glob_v = self.glob_v_proj(h_img)
            cat = torch.cat([pooled_t, pooled_v, glob_v, h_color, e_lang], dim=-1)
            fused = self.post_norm(self.swiglu(cat))

        elif self.fusion_type == "mm_film":
            cond = torch.cat([h_img, h_color, e_lang], dim=-1)
            gamma_beta = self.film_gen(cond)
            gamma, beta = gamma_beta.chunk(2, dim=-1)
            wt_h = self.W_t(h_text)
            h_tilde = self.film_ln((1.0 + gamma) * wt_h + beta)
            hv = self.W_v(h_img)
            fused = self.res_mlp(torch.cat([h_tilde, hv], dim=-1))

        logits = self.classifier(fused)
        return {"logits": logits, "itm_logits": itm_logits, "fused": fused}

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        h_img: torch.Tensor,
        h_color: torch.Tensor,
        lang_ids: torch.Tensor,
        H_V: torch.Tensor | None = None,
        modality_drop_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h_text, H_T = self.encode_text(input_ids, attention_mask)
        return self.fuse_from_encoded_text(
            h_text=h_text,
            H_T=H_T,
            attention_mask=attention_mask,
            h_img_raw=h_img,
            h_color_raw=h_color,
            lang_ids=lang_ids,
            H_V_raw=H_V,
            modality_drop_mask=modality_drop_mask,
        )
