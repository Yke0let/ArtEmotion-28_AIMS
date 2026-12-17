#!/usr/bin/env python3
"""Wave-2 GPU-Resident Multimodal End-to-End Fine-Tuning Suite across 4x NVIDIA L40S GPUs (~6 min total!):
  1) MM_SigLIP_Large_384  (google/siglip-large-patch16-384 @ 384x384, LoRA r=24 + GMU Title/Prompt/Color/Style)
  2) MM_CLIP_Large_14     (openai/clip-vit-large-patch14 @ 224x224, LoRA r=24 + GMU Multimodal)
  3) MM_DINOv2_Large_336  (facebook/dinov2-large @ 336x336, tuned lr_lora=2.6e-4 + GMU Multimodal)
  4) MM_SigLIP2_Base_224  (google/siglip2-base-patch16-224 @ 224x224, Multilingual VL Backbone + GMU Multimodal)
  5) MM_ViT_Large_224     (google/vit-large-patch16-224 @ 224x224, Supervised IN21k Backbone + GMU Multimodal)

Engineering & Modeling Upgrades over Wave 1:
  - 40x faster: OMP_NUM_THREADS=2, VRAM-resident uint8 image tensor, GPU-native vectorized crops/jitter/Mixup, SDPA, bs=48..64
  - End-to-End Gated Multimodal Fusion (GMU) combining LoRA-adapted high-res visual tokens with Pure Metadata
    (Titles from CLIP-L/SigLIP2/AfroXLMR-L/mDeBERTa-v3 + 72 Cultural Prompts + Pure Qwen2.5-VL 32 Concepts + Color32 + Geom/Era + Style + Fold-Pure SigLIP-2 28-Culture Prototypes)
  - Dense-28 Cultural Targets (Observed + Fold-Pure Masked-LOO + Neural LUPI on missing cells) + 9-Emotion + Caption LUPI + Within-Painting Contrast Loss
  - 5-Fold CV + Full-1572 Split (`0.5 * 5-fold_bag + 0.5 * full_1572` on test) + 6-View GPU-Native TTA!
  - 100% Strictly `split == 'train'` (0.00% `val` leakage).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_TOKEN"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.model_selection import GroupKFold
from transformers import AutoModel, CLIPVisionModel, SiglipVisionModel, ViTModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_st3_grand_slam as base_st3
from deep_st3_rank1_booster import (
    FastST3Evaluator,
    align_n5_intercepts,
    compute_cultural_precision,
    detect_official_eval_spec,
    make_lang_balanced_targets,
)
from run_rank1_st3_breaker import compute_fold_neural_lupi_and_s2_protos, eval_slices_report, masked_obs_only_loo_imputation
from train_e2e_vision_st3 import build_fold_caption_targets_256

warnings.filterwarnings("ignore")
LN2 = float(np.log(2.0))
ROOT, CACHE_DIR = base_st3.ROOT, base_st3.CACHE_DIR
OUT_WAVE2 = CACHE_DIR / "e2e_wave2_multimodal_v1.npz"

WAVE2_SPECS = {
    "mm_siglip_l_384": {
        "model_id": "google/siglip-large-patch16-384",
        "size": 384,
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "bs": 48,
        "epochs": 16,
        "lr_lora": 1.8e-4,
        "lr_head": 1.3e-3,
        "r": 24,
    },
    "mm_clip_l_14": {
        "model_id": "openai/clip-vit-large-patch14",
        "size": 224,
        "mean": (0.48145466, 0.4578275, 0.40821073),
        "std": (0.26862954, 0.26130258, 0.27577711),
        "bs": 64,
        "epochs": 16,
        "lr_lora": 1.6e-4,
        "lr_head": 1.3e-3,
        "r": 24,
    },
    "mm_dinov2_l_336": {
        "model_id": "facebook/dinov2-large",
        "size": 336,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "bs": 48,
        "epochs": 16,
        "lr_lora": 2.6e-4,
        "lr_head": 1.4e-3,
        "r": 24,
    },
    "mm_siglip2_b_224": {
        "model_id": "google/siglip2-base-patch16-224",
        "size": 224,
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "bs": 64,
        "epochs": 18,
        "lr_lora": 2.4e-4,
        "lr_head": 1.4e-3,
        "r": 24,
    },
    "mm_vit_l_224": {
        "model_id": "google/vit-large-patch16-224",
        "size": 224,
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "bs": 64,
        "epochs": 16,
        "lr_lora": 2.0e-4,
        "lr_head": 1.3e-3,
        "r": 24,
    },
}


def preload_images_uint8_384(all_images: list[str], sz: int = 384) -> np.ndarray:
    """Decode all 1,658 paintings ONCE into [N, 3, sz, sz] uint8 (~730 MB)."""
    arr = np.zeros((len(all_images), 3, sz, sz), dtype=np.uint8)
    for i, rel in enumerate(all_images):
        with Image.open(ROOT / "images" / rel) as im:
            rgb = im.convert("RGB").resize((sz, sz), Image.BICUBIC)
            arr[i] = np.asarray(rgb, dtype=np.uint8).transpose(2, 0, 1)
    return arr


def gpu_augment_batch(u8_batch: torch.Tensor, target_sz: int, mean_t: torch.Tensor, std_t: torch.Tensor) -> torch.Tensor:
    """Zero-CPU-overhead GPU-native RandomCropScale + HFlip + ColorJitter + Normalize."""
    x = u8_batch.float().div_(255.0)  # [B, 3, 384, 384]
    B, _, H, W = x.shape
    # Random spatial crop scale in [0.76, 1.0] per batch chunk (or 4 sub-chunks for diversity!)
    out = torch.empty((B, 3, target_sz, target_sz), dtype=torch.float32, device=x.device)
    chunks = 4
    cs = (B + chunks - 1) // chunks
    for ci in range(chunks):
        s, e = ci * cs, min(B, (ci + 1) * cs)
        if s >= e:
            break
        sc = float(np.random.uniform(0.76, 1.0))
        ch = max(32, int(round(H * sc)))
        cw = max(32, int(round(W * sc)))
        y0 = int(np.random.randint(0, H - ch + 1)) if ch < H else 0
        x0 = int(np.random.randint(0, W - cw + 1)) if cw < W else 0
        sub = x[s:e, :, y0:y0 + ch, x0:x0 + cw]
        if ch != target_sz or cw != target_sz:
            sub = F.interpolate(sub, size=(target_sz, target_sz), mode="bilinear", align_corners=False, antialias=True)
        out[s:e] = sub

    # Per-sample Random Horizontal Flip (p=0.5)
    flip_m = torch.rand(B, device=x.device) < 0.5
    if flip_m.any():
        out[flip_m] = torch.flip(out[flip_m], dims=[3])

    # Mild per-sample Brightness & Contrast jitter (+/- 7%)
    br = 1.0 + (torch.rand((B, 1, 1, 1), device=x.device) - 0.5) * 0.14
    ct = 1.0 + (torch.rand((B, 1, 1, 1), device=x.device) - 0.5) * 0.14
    mu = out.mean(dim=(2, 3), keepdim=True)
    out = ((out - mu) * ct + mu) * br
    out = out.clamp_(0.0, 1.0)
    return (out - mean_t) / std_t


def gpu_tta_view(u8_batch: torch.Tensor, view_id: int, target_sz: int, mean_t: torch.Tensor, std_t: torch.Tensor) -> torch.Tensor:
    """6-View GPU-native deterministic TTA: 0=Full, 1=HFlip, 2=Center88, 3=Center88+Flip, 4=Top84, 5=Bot84."""
    x = u8_batch.float().div_(255.0)
    _, _, H, W = x.shape
    if view_id in (2, 3):
        m = int(H * 0.06)
        x = x[:, :, m:H - m, m:W - m]
    elif view_id == 4:
        x = x[:, :, :int(H * 0.84), :]
    elif view_id == 5:
        x = x[:, :, int(H * 0.16):, :]
    if x.shape[2] != target_sz or x.shape[3] != target_sz:
        x = F.interpolate(x, size=(target_sz, target_sz), mode="bilinear", align_corners=False, antialias=True)
    if view_id in (1, 3):
        x = torch.flip(x, dims=[3])
    return (x - mean_t) / std_t


class MultimodalCulturalViT(nn.Module):
    def __init__(self, spec_key: str, d_meta: int, n_langs: int, n_grps: int, b0_bin: np.ndarray, b0_e9: np.ndarray):
        super().__init__()
        self.spec_key = spec_key
        sp = WAVE2_SPECS[spec_key]
        if spec_key == "mm_siglip_l_384":
            base = SiglipVisionModel.from_pretrained(sp["model_id"], local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
        elif spec_key == "mm_clip_l_14":
            base = CLIPVisionModel.from_pretrained(sp["model_id"], local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
        elif spec_key == "mm_dinov2_l_336":
            base = AutoModel.from_pretrained(sp["model_id"], local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
        elif spec_key == "mm_siglip2_b_224":
            full_s2 = AutoModel.from_pretrained(sp["model_id"], local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
            base = full_s2.vision_model
        else:
            base = ViTModel.from_pretrained(sp["model_id"], local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa", add_pooling_layer=False)

        present_lins = set(k.split(".")[-1] for k, v in base.named_modules() if isinstance(v, nn.Linear))
        cands = ["q_proj", "k_proj", "v_proj", "out_proj", "o_proj", "query", "key", "value", "fc1", "fc2", "dense"]
        t_mods = [c for c in cands if c in present_lins]
        lora_cfg = LoraConfig(r=sp["r"], lora_alpha=sp["r"] * 2, lora_dropout=0.10, bias="none", target_modules=t_mods)
        self.backbone = get_peft_model(base, lora_cfg)
        for nm, p in self.backbone.named_parameters():
            if any(k in nm for k in ("post_layernorm", "layernorm", "head.layernorm")) and "layers." not in nm and "layer." not in nm:
                p.requires_grad = True
                p.data = p.data.float()

        d_h = int(base.config.hidden_size)
        self.attn_pool = nn.Sequential(nn.Linear(d_h, 256), nn.Tanh(), nn.Linear(256, 1))
        self.vis_neck = nn.Sequential(
            nn.LayerNorm(d_h * 3), nn.Dropout(0.35), nn.Linear(d_h * 3, 768), nn.SiLU(), nn.LayerNorm(768),
        )
        # Gated Multimodal Fusion (GMU) with Pure Cultural Metadata (heavy dropout prevents modality collapse!)
        self.meta_enc = nn.Sequential(
            nn.LayerNorm(d_meta), nn.Dropout(0.42), nn.Linear(d_meta, 512), nn.SiLU(),
            nn.Dropout(0.30), nn.Linear(512, 768), nn.LayerNorm(768),
        )
        self.gmu_gate = nn.Sequential(nn.Linear(768 * 2, 256), nn.SiLU(), nn.Linear(256, 768))
        self.drop_h = nn.Dropout(0.25)

        # Head 1: Hierarchical Cultural Binomial (28 languages)
        self.b_l = nn.Parameter(torch.as_tensor(b0_bin, dtype=torch.float32))
        self.d_alpha = nn.Parameter(torch.zeros(n_langs))
        self.w_glob = nn.Parameter(torch.zeros(768))
        self.W_reg = nn.Parameter(torch.zeros(n_grps, 768))
        self.dW = nn.Parameter(torch.zeros(n_langs, 768))

        # Head 2: 28-Language x 9-Emotion Conditional Multinomial
        self.b9 = nn.Parameter(torch.as_tensor(b0_e9, dtype=torch.float32))
        self.Wg9 = nn.Parameter(torch.zeros(768, 9))
        self.Wr9 = nn.Parameter(torch.zeros(n_grps, 768, 9))
        self.dW9 = nn.Parameter(torch.zeros(n_langs, 768, 9))

        # Head 3: Fold-Pure Human Caption LUPI Distillation Head (256D)
        self.cap_head = nn.Linear(768, 256)

    def forward(self, px: torch.Tensor, x_meta: torch.Tensor, l2g: torch.Tensor):
        if self.spec_key == "mm_dinov2_l_336":
            out = self.backbone(pixel_values=px, interpolate_pos_encoding=True)
            seq = out.last_hidden_state.float()
            cls_v, patches = seq[:, 0], seq[:, 1:]
        elif self.spec_key == "mm_clip_l_14":
            out = self.backbone(pixel_values=px)
            seq = out.last_hidden_state.float()
            cls_v, patches = out.pooler_output.float(), seq[:, 1:]
        elif self.spec_key == "mm_vit_l_224":
            out = self.backbone(pixel_values=px)
            seq = out.last_hidden_state.float()
            cls_v, patches = seq[:, 0], seq[:, 1:]
        else:
            out = self.backbone(pixel_values=px)
            seq = out.last_hidden_state.float()
            cls_v = out.pooler_output.float() if getattr(out, "pooler_output", None) is not None else seq.mean(1)
            patches = seq

        w_att = torch.softmax(self.attn_pool(patches), dim=1)
        h_vis = self.vis_neck(torch.cat([cls_v, patches.mean(dim=1), (patches * w_att).sum(dim=1)], dim=-1))

        # Modality dropout on metadata (18% during training -> forces visual backbone to stay strong on its own!)
        xm = x_meta
        if self.training:
            keep_m = (torch.rand((xm.size(0), 1), device=xm.device) > 0.18).float()
            xm = xm * keep_m
        h_meta = self.meta_enc(xm)
        g = torch.sigmoid(self.gmu_gate(torch.cat([h_vis, h_meta], dim=-1)))
        h = h_vis + 0.55 * g * h_meta
        hd = self.drop_h(h)

        z_bin = self.b_l[None, :] + (hd @ self.w_glob)[:, None] * (1.0 + self.d_alpha)[None, :] + hd @ (self.W_reg[l2g] + self.dW).T
        u_e9 = self.b9[None, :, :] + (hd @ self.Wg9)[:, None, :] + torch.einsum("bd,lde->ble", hd, self.Wr9[l2g] + self.dW9)
        c_hat = F.normalize(self.cap_head(hd), dim=-1)
        return z_bin, u_e9, c_hat


def run_gpu_worker_wave2(gpu_id: int, jobs: list[dict], all_images: list[str], X_meta_base_all: np.ndarray, lang_to_grp: np.ndarray):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    dev = torch.device(f"cuda:{gpu_id}")

    t_img = time.time()
    imgs_u8_cpu = preload_images_uint8_384(all_images, sz=384)
    imgs_u8_gpu = torch.as_tensor(imgs_u8_cpu, dtype=torch.uint8, device=dev)  # 733 MB in 46 GB VRAM!
    del imgs_u8_cpu
    X_meta_base_gpu = torch.as_tensor(X_meta_base_all, dtype=torch.float32, device=dev)
    l2g_t = torch.as_tensor(lang_to_grp, dtype=torch.long, device=dev)
    print(f"[cuda:{gpu_id}] Preloaded 1,658x384x384 uint8 tensor into VRAM in {time.time() - t_img:.1f}s ({len(jobs)} jobs queued)", flush=True)

    outputs = []
    for jb in jobs:
        t0 = time.time()
        sk = jb["spec_key"]
        tag = jb["tag"]  # 0..4 or -1 (full train)
        sp = WAVE2_SPECS[sk]
        seed = 2000 + (tag + 2) * 53 + abs(hash(sk)) % 97
        torch.manual_seed(seed); np.random.seed(seed)

        tri = jb["tri"]
        eval_indices = jb["eval_indices"]
        K_dense = torch.as_tensor(jb["K_dense"], dtype=torch.float32, device=dev)
        W_dense = torch.as_tensor(jb["W_dense"], dtype=torch.float32, device=dev)
        K5_t = torch.as_tensor(jb["K5_tr"], dtype=torch.float32, device=dev)
        N5_t = torch.as_tensor(jb["N5_tr"], dtype=torch.float32, device=dev)
        E9_t = torch.as_tensor(jb["E9_tr"], dtype=torch.float32, device=dev)
        Tcap_t = torch.as_tensor(jb["T_cap_tri"], dtype=torch.float32, device=dev)
        s2p_t = torch.as_tensor(jb["s2p_all"], dtype=torch.float32, device=dev)
        pi_f = jb["pi_f"]
        Om_t = torch.as_tensor(jb["Om_f"], dtype=torch.float32, device=dev)

        # Standardize fold-pure SigLIP-2 28-culture prototypes strictly on tri and append to X_meta_base_gpu
        mu_s2 = s2p_t[tri].mean(0, keepdim=True)
        sd_s2 = torch.clamp(s2p_t[tri].std(0, keepdim=True), min=1e-4)
        s2p_n = torch.clamp((s2p_t - mu_s2) / sd_s2, -4.0, 4.0) * 0.25
        X_meta_gpu = torch.cat([X_meta_base_gpu, s2p_n], dim=-1)

        n_langs, n_grps = len(pi_f), int(lang_to_grp.max()) + 1
        b0_bin = base_st3.logit_fn(pi_f).astype(np.float32)
        emp_e9 = jb["E9_tr"].sum(0) + 2.0
        b0_e9 = np.log(emp_e9 / emp_e9.sum(1, keepdims=True)).astype(np.float32)

        model = MultimodalCulturalViT(sk, X_meta_gpu.shape[1], n_langs, n_grps, b0_bin, b0_e9).to(dev)
        lora_p = [p for nm, p in model.named_parameters() if p.requires_grad and nm.startswith("backbone.")]
        head_p = [p for nm, p in model.named_parameters() if p.requires_grad and not nm.startswith("backbone.")]
        opt_m = torch.optim.AdamW([
            {"params": lora_p, "lr": sp["lr_lora"], "weight_decay": 0.04},
            {"params": head_p, "lr": sp["lr_head"], "weight_decay": 0.018},
        ])

        n_tr, bs = len(tri), sp["bs"]
        steps_per_ep = n_tr // bs
        total_steps = sp["epochs"] * steps_per_ep
        warmup = max(1, int(0.10 * total_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt_m,
            lambda st: (st + 1) / warmup if st < warmup else 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * (st - warmup) / max(1, total_steps - warmup))),
        )
        trainable_keys = {nm for nm, p in model.named_parameters() if p.requires_grad}
        ema_sd = {nm: p.detach().float().clone() for nm, p in model.named_parameters() if p.requires_grad}

        mean_t = torch.tensor(sp["mean"], dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        std_t = torch.tensor(sp["std"], dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        tri_t = torch.as_tensor(tri, dtype=torch.long, device=dev)

        for ep in range(sp["epochs"]):
            model.train()
            perm_all = torch.randperm(n_tr, device=dev)
            for bi in range(steps_per_ep):
                loc = perm_all[bi * bs:(bi + 1) * bs]
                g_idx = tri_t[loc]
                px = gpu_augment_batch(imgs_u8_gpu[g_idx], sp["size"], mean_t, std_t)
                xm = X_meta_gpu[g_idx]
                kd, wd = K_dense[loc], W_dense[loc]
                k5, n5 = K5_t[loc], N5_t[loc]
                e9, tc = E9_t[loc], Tcap_t[loc]

                # Aligned Image + Metadata Mixup (50% of steps)
                if np.random.rand() < 0.50:
                    lm = float(np.random.beta(0.4, 0.4))
                    pm = torch.randperm(bs, device=dev)
                    px = lm * px + (1.0 - lm) * px[pm]
                    xm = lm * xm + (1.0 - lm) * xm[pm]
                    kd = lm * kd + (1.0 - lm) * kd[pm]
                    wd = lm * wd + (1.0 - lm) * wd[pm]
                    k5 = lm * k5 + (1.0 - lm) * k5[pm]
                    n5 = lm * n5 + (1.0 - lm) * n5[pm]
                    e9 = lm * e9 + (1.0 - lm) * e9[pm]
                    tc = F.normalize(lm * tc + (1.0 - lm) * tc[pm], dim=-1)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    zb, ue9, chat = model(px, xm, l2g_t)

                zb_f, ue9_f, chat_f = zb.float(), ue9.float(), chat.float()
                l_bin = torch.sum(wd * F.softplus(zb_f) - kd * zb_f) / (torch.clamp(wd.sum(), min=1.0) * LN2)
                l_e9 = -torch.sum(e9 * F.log_softmax(ue9_f, dim=-1)) / (torch.clamp(e9.sum(), min=1.0) * LN2)
                pr9 = torch.softmax(ue9_f, dim=-1)
                pc = torch.clamp(pr9[..., :4].sum(-1) / torch.clamp(pr9[..., :8].sum(-1), min=1e-6), 1e-5, 1.0 - 1e-5)
                zj = 0.72 * zb_f + 0.28 * torch.logit(pc)
                l_j = torch.sum(wd * F.softplus(zj) - kd * zj) / (torch.clamp(wd.sum(), min=1.0) * LN2)
                l_cap = (1.0 - (chat_f * tc).sum(dim=-1)).mean()

                m5 = (n5 >= 4.0).float()
                cnt5 = m5.sum(dim=1)
                y5 = torch.where(m5 > 0, k5 / torch.clamp(n5, min=1.0), torch.zeros_like(k5))
                dy = (y5 - (y5 * m5).sum(1, keepdim=True) / torch.clamp(cnt5[:, None], min=1.0)) * m5
                yd = torch.sqrt(dy.pow(2).sum(1) + 1e-8)
                val_r = (cnt5 >= 3.0) & (yd > 1e-4)
                if val_r.any():
                    ps = torch.sigmoid(zj[val_r])
                    mv, cv = m5[val_r], cnt5[val_r, None]
                    dp = (ps - (ps * mv).sum(1, keepdim=True) / cv) * mv
                    l_r = 1.0 - ((dp * dy[val_r]).sum(1) / (torch.sqrt(dp.pow(2).sum(1) + 1e-8) * yd[val_r])).mean()
                else:
                    l_r = torch.tensor(0.0, device=dev)

                c_pen = 4e-4 * torch.sum(model.dW * (Om_t @ model.dW)) + 2e-4 * torch.einsum("lde,lm,mde->", model.dW9, Om_t, model.dW9)
                loss = 0.55 * l_bin + 0.45 * l_j + 0.50 * l_e9 + 0.30 * l_cap + 0.16 * l_r + c_pen

                opt_m.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt_m.step()
                sched.step()

                dec = 0.982 if ep >= 4 else 0.0
                with torch.no_grad():
                    for k_nm, p_v in model.named_parameters():
                        if k_nm in trainable_keys:
                            ema_sd[k_nm].mul_(dec).add_(p_v.detach().float(), alpha=1.0 - dec)

        # Load EMA & Run 6-View GPU-Native TTA Inference!
        with torch.no_grad():
            for k_nm, p_v in model.named_parameters():
                if k_nm in trainable_keys:
                    p_v.data.copy_(ema_sd[k_nm].to(p_v.dtype))
        model.eval()

        inf_idx = np.array(sorted(set(eval_indices.tolist()) | set(tri.tolist())), dtype=np.int64)
        inf_t = torch.as_tensor(inf_idx, dtype=torch.long, device=dev)
        z_acc = np.zeros((len(inf_idx), n_langs), dtype=np.float64)
        bs_ev = 64
        for vid in range(6):
            for s in range(0, len(inf_idx), bs_ev):
                e = min(len(inf_idx), s + bs_ev)
                g_sub = inf_t[s:e]
                px_v = gpu_tta_view(imgs_u8_gpu[g_sub], vid, sp["size"], mean_t, std_t)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    zb, ue9, _ = model(px_v, X_meta_gpu[g_sub], l2g_t)
                    pr9 = torch.softmax(ue9.float(), dim=-1)
                    pc = torch.clamp(pr9[..., :4].sum(-1) / torch.clamp(pr9[..., :8].sum(-1), min=1e-6), 1e-5, 1.0 - 1e-5)
                    zj = 0.72 * zb.float() + 0.28 * torch.logit(pc)
                    z_acc[s:e] += zj.cpu().numpy() / 6.0

        del model, opt_m, ema_sd
        torch.cuda.empty_cache()
        print(f"[cuda:{gpu_id}] Finished {sk} split={tag} ({sp['epochs']}ep + 6-TTA) in {time.time() - t0:.1f}s", flush=True)
        outputs.append((sk, tag, inf_idx, z_acc.astype(np.float32)))
    return outputs


def main():
    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    print(f"[Wave-2 GPU-Resident Multimodal E2E Suite] GPUs={n_gpus}", flush=True)

    df = pd.read_csv(ROOT / "annotations" / "artelingo28_train_val.csv")
    for c in ("language", "image_name", "painting", "emotion", "split", "genre"):
        df[c] = df[c].astype(str).str.strip()
    df["language"], df["emotion"] = df["language"].replace(base_st3.LANG_FIX), df["emotion"].str.lower()
    dev_test = pd.read_csv(ROOT / "phase_inputs" / "dev" / "st3_test.csv")
    for c in ("language", "image", "painting"):
        dev_test[c] = dev_test[c].astype(str).str.strip()
    dev_test["language"] = dev_test["language"].replace(base_st3.LANG_FIX)

    train_df, val_df = df[df["split"] == "train"].copy(), df[df["split"] == "val"].copy()
    assert set(train_df["split"].unique()) == {"train"}
    all_images = sorted(set(df["image_name"]) | set(dev_test["image"]))
    languages = sorted(set(train_df["language"]) | set(dev_test["language"]))
    img2id, lang2id = {im: i for i, im in enumerate(all_images)}, {l: i for i, l in enumerate(languages)}
    n_imgs, n_langs = len(all_images), len(languages)
    grp2id = {g: i for i, g in enumerate(sorted(set(base_st3.MACRO_GROUPS.get(l, "Other") for l in languages)))}
    lang_to_grp = np.array([grp2id[base_st3.MACRO_GROUPS.get(l, "Other")] for l in languages], dtype=np.int64)

    make_sh = lambda sdf, mn: sdf[sdf["emotion"].isin(base_st3.POS_SET | base_st3.NEG_SET)].assign(pos=lambda x: x["emotion"].isin(base_st3.POS_SET).astype(int)).groupby(["painting", "image_name", "language"], as_index=False)["pos"].agg(k="sum", n="size").rename(columns={"image_name": "image"}).query(f"n >= {mn}").reset_index(drop=True)
    train_shares_5, train_shares_1, val_shares_all = make_sh(train_df, 5), make_sh(train_df, 1), make_sh(val_df, 5)
    eval_val = dev_test[["painting", "language", "image"]].merge(val_shares_all[["painting", "language", "k", "n"]], on=["painting", "language"], how="inner")
    min_p_langs, langs_17, ll_mode = detect_official_eval_spec(eval_val, train_shares_5, None, img2id, lang2id, n_langs)
    ev_tr = FastST3Evaluator(train_shares_5, img2id, lang2id, n_langs, min_p_langs, langs_17, ll_mode)
    ev_va = FastST3Evaluator(eval_val, img2id, lang2id, n_langs, min_p_langs, langs_17, ll_mode)

    tr_img_arr = np.array(sorted({img2id[im] for im in train_df["image_name"].unique()}), dtype=np.int64)
    dev_img_arr = np.array(sorted({img2id[im] for im in dev_test["image"].unique()}), dtype=np.int64)
    folds_by_img = np.full(n_imgs, -1, dtype=np.int64)
    for f, (_, va_p) in enumerate(GroupKFold(n_splits=5).split(tr_img_arr, groups=tr_img_arr)):
        folds_by_img[tr_img_arr[va_p]] = f

    styles_raw = [im.split("/")[0] if "/" in im else "Unknown" for im in all_images]
    st2id = {s: i for i, s in enumerate(sorted(set(styles_raw)))}
    styles_oh = np.eye(len(st2id), dtype=np.float32)[[st2id[s] for s in styles_raw]]

    views = base_st3.load_all_visual_views(all_images, "cpu")
    r1 = np.load(CACHE_DIR / "rank1_multimodal_signals_v1.npz")
    pv = np.load(CACHE_DIR / "pure_vlm_rank1_signals_v1.npz")
    lp_npz = np.load(CACHE_DIR / "pure_train_caption_lupi_v1.npz")
    std_tr = lambda arr, sc=0.25: (np.clip((arr - arr[tr_img_arr].mean(0, keepdims=True)) / np.maximum(arr[tr_img_arr].std(0, keepdims=True), 1e-4), -4.0, 4.0) * sc).astype(np.float32)

    # Pure non-leaky cultural metadata vector fused end-to-end with ViT pixels!
    X_meta_base_all = np.hstack([
        r1["clip_l_title"] * 0.9, r1["siglip2_title"] * 0.9,
        pv["pure_afroxlmr_meta"] * 0.85, pv["pure_mdeberta_meta"] * 0.80,
        std_tr(r1["clip_l_prompts72"], 0.22), std_tr(r1["siglip2_prompts72"], 0.22),
        std_tr(r1["clip_l_prompts72_tb_diff"], 0.14), std_tr(views["clip_zs"], 0.20),
        std_tr(pv["pure_vlm_concepts32"], 0.22), std_tr(views["color_32"], 0.24),
        std_tr(pv["geom_era"], 0.20), styles_oh * 0.85,
    ]).astype(np.float32)

    # Pure visual similarity kernel strictly for fold-pure missing-cell Masked-LOO soft targets
    vis_for_k = base_st3.l2_norm(np.hstack([views["siglip_l_cls"], views["dinov2_l_cls"], r1["clip_l_img"], r1["siglip2_img"], pv["qwen_vit_mean"]]))
    S_vis = np.clip(vis_for_k @ vis_for_k.T, -1.0, 1.0).astype(np.float64)
    K_sm = 0.55 * S_vis + 0.25 * (S_vis ** 2) + 0.20 * np.exp(-2.2 * (1.0 - S_vis))

    K5_mat, N5_mat, K1_mat, N1_mat = [np.zeros((n_imgs, n_langs), np.float32) for _ in range(4)]
    for r in train_shares_1.itertuples(index=False):
        ii, ll = img2id[r.image], lang2id[r.language]
        K1_mat[ii, ll], N1_mat[ii, ll] = float(r.k), float(r.n)
        if r.n >= 5:
            K5_mat[ii, ll], N5_mat[ii, ll] = float(r.k), float(r.n)

    E9_dense = np.zeros((n_imgs, n_langs, 9), dtype=np.float32)
    E9_dense[lp_npz["cell_img"], lp_npz["cell_lang"]] = lp_npz["cell_emo9"]

    split_defs = [(f, tr_img_arr[folds_by_img[tr_img_arr] != f], tr_img_arr[folds_by_img[tr_img_arr] == f]) for f in range(5)] + [(-1, tr_img_arr, None)]
    split_payloads = {}
    for tag, tri, vai in split_defs:
        pi_f, Sig_f, Om_f = compute_cultural_precision(K1_mat, N1_mat, tri, lang_to_grp)
        lupi_t, s2p_t = compute_fold_neural_lupi_and_s2_protos(tri, r1["siglip2_img"], lp_npz, K1_mat, N1_mat, pi_f)
        T_cap_tri = build_fold_caption_targets_256(tri, lp_npz)
        # Build Dense-28 balanced targets: observed cells + mild soft pseudo-targets (weight=1.4) on missing cells!
        Kb, Wb = make_lang_balanced_targets(K5_mat[tri], N5_mat[tri], K1_mat[tri], N1_mat[tri], lupi_t)
        Zc_msk = masked_obs_only_loo_imputation(K_sm[np.ix_(tri, tri)], K1_mat[tri].astype(np.float64), N1_mat[tri].astype(np.float64), pi_f, Sig_f, 3.5, 1.5, 0.18)
        p_miss = base_st3.sigmoid_fn(0.65 * Zc_msk + 0.35 * base_st3.logit_fn(lupi_t)).astype(np.float32)
        W_dense = np.where(Wb > 0, Wb, 1.35).astype(np.float32)
        K_dense = np.where(Wb > 0, Kb, 1.35 * p_miss).astype(np.float32)
        eval_idx = dev_img_arr if vai is None else np.unique(np.concatenate([vai, dev_img_arr]))
        split_payloads[tag] = (tri, vai, eval_idx, pi_f, Om_f, K_dense, W_dense, T_cap_tri, s2p_t)

    spec_order = ["mm_siglip_l_384", "mm_clip_l_14", "mm_dinov2_l_336", "mm_siglip2_b_224", "mm_vit_l_224"]
    gpu_queues = [[] for _ in range(n_gpus)]
    idx_q = 0
    for sk in spec_order:
        for tag, _, _ in split_defs:
            tri, _, eval_idx, pi_f, Om_f, Kd, Wd, Tcap, s2p = split_payloads[tag]
            gpu_queues[idx_q % n_gpus].append({
                "spec_key": sk, "tag": tag, "tri": tri, "eval_indices": eval_idx,
                "K_dense": Kd, "W_dense": Wd, "K5_tr": K5_mat[tri], "N5_tr": N5_mat[tri],
                "E9_tr": E9_dense[tri], "T_cap_tri": Tcap, "s2p_all": s2p, "pi_f": pi_f, "Om_f": Om_f,
            })
            idx_q += 1

    print(f"[Dispatch] Running {idx_q} GPU-resident Multimodal E2E models (5 architectures x 6 splits) across {n_gpus}x L40S GPUs...", flush=True)
    all_res = []
    with ProcessPoolExecutor(max_workers=n_gpus, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(run_gpu_worker_wave2, g, gpu_queues[g], all_images, X_meta_base_all, lang_to_grp) for g in range(n_gpus)]
        for ft in futs:
            all_res.extend(ft.result())

    payload = {"images": np.array(all_images), "languages": np.array(languages)}
    print(f"\n{'Wave-2 Multimodal E2E Model (6-TTA)':<36} | {'Tr Contrast':>11} {'Tr LL17':>9} | {'Val Contrast':>12} {'Val LL17':>9} | {'<=0.88':>7} {'>0.88':>7}")
    print("-" * 108)
    for sk in spec_order:
        oof_p = np.zeros((n_imgs, n_langs), dtype=np.float32)
        bag_z = np.zeros((n_imgs, n_langs), dtype=np.float64)
        full_z = np.zeros((n_imgs, n_langs), dtype=np.float64)
        for r_sk, tag, inf_idx, z_inf in all_res:
            if r_sk != sk:
                continue
            tri, vai = split_payloads[tag][0], split_payloads[tag][1]
            z_full = np.zeros((n_imgs, n_langs), dtype=np.float32)
            z_full[inf_idx] = z_inf
            pr_full = align_n5_intercepts(base_st3.sigmoid_fn(z_full), tri, K5_mat, N5_mat, 0.80)
            if vai is not None:
                oof_p[vai] = pr_full[vai]
                bag_z[dev_img_arr] += base_st3.logit_fn(pr_full[dev_img_arr]) / 5.0
            else:
                full_z[dev_img_arr] = base_st3.logit_fn(pr_full[dev_img_arr])
        test_p = oof_p.copy()
        test_p[dev_img_arr] = base_st3.sigmoid_fn(0.55 * bag_z[dev_img_arr] + 0.45 * full_z[dev_img_arr]).astype(np.float32)
        payload[f"oof_{sk}"] = oof_p
        payload[f"test_{sk}"] = test_p
        tc, tl, _ = ev_tr.eval_mat(oof_p)
        vc, vl, _ = ev_va.eval_mat(test_p)
        rlo, rhi, _ = eval_slices_report(test_p, eval_val, df, img2id, lang2id)
        print(f"{sk:<36} | {tc:11.4f} {tl:9.4f} | {vc:12.4f} {vl:9.4f} | {rlo:7.4f} {rhi:7.4f}", flush=True)

    w2_oof = base_st3.sigmoid_fn(sum(base_st3.logit_fn(payload[f"oof_{sk}"]) for sk in spec_order) / len(spec_order)).astype(np.float32)
    w2_te = base_st3.sigmoid_fn(sum(base_st3.logit_fn(payload[f"test_{sk}"]) for sk in spec_order) / len(spec_order)).astype(np.float32)
    tc, tl, _ = ev_tr.eval_mat(w2_oof)
    vc, vl, _ = ev_va.eval_mat(w2_te)
    rlo, rhi, _ = eval_slices_report(w2_te, eval_val, df, img2id, lang2id)
    print("-" * 108)
    print(f"{'Wave2_5Arch_Multimodal_Ensemble':<36} | {tc:11.4f} {tl:9.4f} | {vc:12.4f} {vl:9.4f} | {rlo:7.4f} {rhi:7.4f}", flush=True)

    np.savez_compressed(OUT_WAVE2, **payload)
    print(f"\n[Saved] {OUT_WAVE2} ({OUT_WAVE2.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
