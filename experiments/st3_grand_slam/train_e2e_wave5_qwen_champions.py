#!/usr/bin/env python3
"""Wave-5 Definitive Qwen2.5-VL Champions Suite across 4x NVIDIA L40S GPUs (100.00% Strictly `split == 'train'`):
Applies the EXACT proven 0.5094 Wave-3 recipe (`zj = 0.72*z_bin + 0.28*logit(p_cond_9emo)` at BOTH train & inference,
`0.55*l_bin + 0.45*l_j + 0.50*l_e9 + 0.30*l_cap + 0.30*l_r + 0.15*l_pair + 4e-4*c_pen`, wd=0.04, 0.50 Mixup,
exact `inf_idx = eval_indices | tri` for zero-bias align_n5_intercepts) to 3 powerhouse Qwen2.5-VL architectures:
  1) w5_qwen25vl_vit_336_w3        : 675M Qwen2.5-VL ViT @ High-Res 336x336 (144 post-merger tokens vs 100!), LoRA r=16, 15ep + 6-TTA
  2) w5_qwen25vl_vit_280_attnmlp   : 675M Qwen2.5-VL ViT @ 280x280, Deep Attn+SwiGLU-MLP LoRA r=24, 15ep + 6-TTA
  3) w5_qwen25vl_3b_vlm_w3         : FULL 3.79B Qwen2.5-VL-3B-Instruct VLM (675M ViT + 3.1B 36-Layer Multilingual LLM, Pure Image),
                                     EXACT Wave-3 zj + contrast + pairwise + 9-emo + LUPI loss (un-collapsed row_std!), bs=24, 10ep + 4-TTA

Saves permanently to `cache/e2e_wave5_qwen_champions_v1.npz` (zero val leakage, 5 folds + Full-1572 bagged).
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
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_st3_grand_slam as base_st3
from deep_st3_rank1_booster import (
    FastST3Evaluator,
    align_n5_intercepts,
    compute_cultural_precision,
    detect_official_eval_spec,
    make_lang_balanced_targets,
)
from run_rank1_st3_breaker import compute_fold_neural_lupi_and_s2_protos, eval_slices_report

warnings.filterwarnings("ignore")
LN2 = float(np.log(2.0))
ROOT, CACHE_DIR = base_st3.ROOT, base_st3.CACHE_DIR
OUT_WAVE5 = CACHE_DIR / "e2e_wave5_qwen_champions_v1.npz"

QWEN_MEAN = (0.48145466, 0.4578275, 0.40821073)
QWEN_STD = (0.26862954, 0.26130258, 0.27577711)


def build_fold_caption_targets_256(tri: np.ndarray, lp_npz) -> np.ndarray:
    n_tri = len(tri)
    g2loc = np.full(int(lp_npz["cell_img"].max()) + 1000, -1, dtype=np.int64)
    g2loc[tri] = np.arange(n_tri, dtype=np.int64)
    m = g2loc[lp_npz["cell_img"]] >= 0
    c_loc = g2loc[lp_npz["cell_img"][m]]
    c_n = np.maximum(lp_npz["cell_emo9"][m].sum(1), 1.0)
    E_cat = np.hstack([lp_npz["cell_siglip2"][m].astype(np.float32), lp_npz["cell_afroxlmr"][m].astype(np.float32)])
    T_p = np.zeros((n_tri, E_cat.shape[1]), dtype=np.float32)
    T_w = np.zeros((n_tri, 1), dtype=np.float32)
    wc = np.sqrt(c_n)[:, None]
    np.add.at(T_p, c_loc, E_cat * wc)
    np.add.at(T_w, c_loc, wc)
    T_p = base_st3.l2_norm(T_p / np.maximum(T_w, 1e-4))
    _, _, Vt = np.linalg.svd(T_p, full_matrices=False)
    return base_st3.l2_norm((T_p @ Vt[:256].T).astype(np.float32))


def preload_images_uint8_384(all_images: list[str], sz: int = 384) -> np.ndarray:
    img_root = ROOT / "images"
    buf = np.zeros((len(all_images), 3, sz, sz), dtype=np.uint8)
    for i, im in enumerate(all_images):
        p = img_root / im
        if p.exists():
            with Image.open(p) as pil:
                im_rgb = pil.convert("RGB").resize((sz, sz), Image.BICUBIC)
                buf[i] = np.transpose(np.asarray(im_rgb, dtype=np.uint8), (2, 0, 1))
    return buf


def gpu_augment_batch(imgs_u8: torch.Tensor, target_size: int, mean_t: torch.Tensor, std_t: torch.Tensor) -> torch.Tensor:
    x = imgs_u8.float().div_(255.0)
    B, _, H, W = x.shape
    scale = float(torch.empty(1).uniform_(0.78, 1.0).item())
    ch, cw = max(int(round(H * scale)), 64), max(int(round(W * scale)), 64)
    top = int(torch.randint(0, H - ch + 1, (1,)).item()) if H > ch else 0
    left = int(torch.randint(0, W - cw + 1, (1,)).item()) if W > cw else 0
    x = x[:, :, top : top + ch, left : left + cw]
    if ch != target_size or cw != target_size:
        x = F.interpolate(x, size=(target_size, target_size), mode="bilinear", align_corners=False, antialias=True)
    flip_m = torch.rand(B, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip_m, torch.flip(x, dims=[3]), x)
    bri = 1.0 + (torch.rand(B, 1, 1, 1, device=x.device) * 0.18 - 0.09)
    con = 1.0 + (torch.rand(B, 1, 1, 1, device=x.device) * 0.18 - 0.09)
    mu = x.mean(dim=(2, 3), keepdim=True)
    x = torch.clamp((x - mu) * con + mu * bri, 0.0, 1.0)
    return (x - mean_t) / std_t


def gpu_tta_view(imgs_u8: torch.Tensor, view_id: int, target_size: int, mean_t: torch.Tensor, std_t: torch.Tensor) -> torch.Tensor:
    x = imgs_u8.float().div_(255.0)
    _, _, H, W = x.shape
    if view_id in (0, 1):
        pass
    elif view_id in (2, 3):
        c = int(round(H * 0.90))
        off = (H - c) // 2
        x = x[:, :, off : off + c, off : off + c]
    elif view_id == 4:
        c = int(round(H * 0.88))
        x = x[:, :, :c, (W - c) // 2 : (W - c) // 2 + c]
    else:
        c = int(round(H * 0.88))
        x = x[:, :, H - c :, (W - c) // 2 : (W - c) // 2 + c]
    if x.shape[2] != target_size or x.shape[3] != target_size:
        x = F.interpolate(x, size=(target_size, target_size), mode="bilinear", align_corners=False, antialias=True)
    if view_id in (1, 3):
        x = torch.flip(x, dims=[3])
    return (x - mean_t) / std_t


def qwen_patchify_w3(px: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B, _, H, W = px.shape
    gh, gw = H // 14, W // 14
    xt = px.unsqueeze(2).expand(B, 3, 2, H, W)
    xp = xt.reshape(B, 3, 2, gh // 2, 2, 14, gw // 2, 2, 14).permute(0, 3, 6, 4, 7, 1, 2, 5, 8).reshape(B * gh * gw, 1176)
    grid_thw = torch.tensor([[1, gh, gw]] * B, dtype=torch.long, device=px.device)
    return xp, grid_thw


WAVE5_SPECS = {
    "w5_qwen25vl_vit_336_w3":      dict(kind="vit", size=336, bs=24, epochs=15, lr_lora=1.4e-4, lr_head=2.4e-3, lora_r=16, targets=["qkv", "proj"], mixup=0.50, tta=6),
    "w5_qwen25vl_vit_280_attnmlp": dict(kind="vit", size=280, bs=32, epochs=15, lr_lora=1.1e-4, lr_head=2.4e-3, lora_r=24, targets=["qkv", "proj", "gate_proj", "up_proj", "down_proj"], mixup=0.50, tta=6),
    "w5_qwen25vl_3b_vlm_w3":       dict(kind="vlm", size=280, bs=24, epochs=10, lr_lora=1.2e-4, lr_head=2.2e-3, lora_r=16, targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "qkv", "proj"], mixup=0.0, tta=4),
}


class QwenWave5ChampionNet(nn.Module):
    """Exact Wave-3 0.5094 Multi-Task Architecture (`zj = 0.72*zb + 0.28*logit(pc)`) for Qwen2.5-VL ViT & Full 3.79B VLM."""
    def __init__(self, spec_key: str, n_langs: int, n_grps: int, b0_bin: np.ndarray, b0_e9: np.ndarray):
        super().__init__()
        self.spec_key = spec_key
        sp = WAVE5_SPECS[spec_key]
        self.kind = sp["kind"]

        full = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        if self.kind == "vit":
            vis = full.model.visual
            del full.model.language_model, full.lm_head, full
            lcfg = LoraConfig(r=sp["lora_r"], lora_alpha=sp["lora_r"] * 2, lora_dropout=0.06, target_modules=sp["targets"], bias="none")
            self.backbone = get_peft_model(vis, lcfg)
        else:
            del full.lm_head
            full.lm_head = nn.Identity()
            full.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            full.enable_input_require_grads()
            lcfg = LoraConfig(r=sp["lora_r"], lora_alpha=sp["lora_r"] * 2, lora_dropout=0.05, target_modules=sp["targets"], bias="none")
            self.backbone = get_peft_model(full, lcfg)

        self.attn_pool = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 256), nn.Tanh(), nn.Linear(256, 1))
        self.neck = nn.Sequential(
            nn.LayerNorm(4096),
            nn.Dropout(0.30),
            nn.Linear(4096, 768),
            nn.GELU(),
            nn.LayerNorm(768),
        )
        self.drop_h = nn.Dropout(0.25)

        self.b_l = nn.Parameter(torch.as_tensor(b0_bin, dtype=torch.float32))
        self.d_alpha = nn.Parameter(torch.zeros(n_langs))
        self.w_glob = nn.Parameter(torch.zeros(768))
        self.W_reg = nn.Parameter(torch.zeros(n_grps, 768))
        self.dW = nn.Parameter(torch.zeros(n_langs, 768))

        self.b9 = nn.Parameter(torch.as_tensor(b0_e9, dtype=torch.float32))
        self.Wg9 = nn.Parameter(torch.zeros(768, 9))
        self.Wr9 = nn.Parameter(torch.zeros(n_grps, 768, 9))
        self.dW9 = nn.Parameter(torch.zeros(n_langs, 768, 9))
        self.cap_head = nn.Linear(768, 256)

    def forward(self, px: torch.Tensor, l2g: torch.Tensor, input_ids: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None):
        B = px.shape[0]
        xp, grid_thw = qwen_patchify_w3(px)
        if self.kind == "vit":
            out = self.backbone(xp.to(torch.bfloat16), grid_thw=grid_thw)
            t_out = out[0] if isinstance(out, tuple) else (out.pooler_output if hasattr(out, "pooler_output") else out)
            patches = t_out.float().view(B, -1, t_out.shape[-1])  # [B, 100 or 144, 2048]
            w_att = torch.softmax(self.attn_pool(patches), dim=1)
            h = self.neck(torch.cat([patches.mean(dim=1), (patches * w_att).sum(dim=1)], dim=-1))
        else:
            out = self.backbone.base_model.model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=xp.to(torch.bfloat16),
                image_grid_thw=grid_thw,
                use_cache=False,
                return_dict=True,
            )
            H = out.last_hidden_state.float()  # [B, L, 2048]
            last_idx = torch.clamp(attention_mask.sum(dim=1) - 1, min=0)
            h_last = H[torch.arange(B, device=H.device), last_idx]
            scores = self.attn_pool(H).squeeze(-1).masked_fill(attention_mask == 0, -1e4)
            w_att = torch.softmax(scores, dim=1)
            h_attn = torch.sum(H * w_att.unsqueeze(-1), dim=1)
            h = self.neck(torch.cat([h_last, h_attn], dim=-1))

        hd = self.drop_h(h)
        z_bin = self.b_l[None, :] + (hd @ self.w_glob)[:, None] * (1.0 + self.d_alpha)[None, :] + hd @ (self.W_reg[l2g] + self.dW).T
        u_e9 = self.b9[None, :, :] + (hd @ self.Wg9)[:, None, :] + torch.einsum("bd,lde->ble", hd, self.Wr9[l2g] + self.dW9)
        c_hat = F.normalize(self.cap_head(hd), dim=-1)
        return z_bin, u_e9, c_hat


def run_gpu_worker_wave5(gpu_id: int, jobs: list[dict], all_images: list[str], lang_to_grp: np.ndarray, ids_pure_1d: np.ndarray, mask_pure_1d: np.ndarray):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    dev = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(dev)

    t_img = time.time()
    imgs_u8_cpu = preload_images_uint8_384(all_images, sz=384)
    imgs_u8_gpu = torch.as_tensor(imgs_u8_cpu, dtype=torch.uint8, device=dev)
    del imgs_u8_cpu
    l2g_t = torch.as_tensor(lang_to_grp, dtype=torch.long, device=dev)
    ids_row = torch.as_tensor(ids_pure_1d, dtype=torch.long, device=dev).unsqueeze(0)
    msk_row = torch.as_tensor(mask_pure_1d, dtype=torch.long, device=dev).unsqueeze(0)
    print(f"[cuda:{gpu_id}] Preloaded 1,658x384x384 VRAM tensor in {time.time() - t_img:.1f}s ({len(jobs)} jobs queued)", flush=True)

    mean_t = torch.tensor(QWEN_MEAN, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    std_t = torch.tensor(QWEN_STD, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    outputs = []

    for jb in jobs:
        t0 = time.time()
        sk, tag = jb["spec_key"], jb["tag"]
        sp = WAVE5_SPECS[sk]
        seed = 5000 + (tag + 2) * 89 + abs(hash(sk)) % 193
        torch.manual_seed(seed)
        np.random.seed(seed)

        tri, eval_indices = jb["tri"], jb["eval_indices"]
        K_bal = torch.as_tensor(jb["K_bal"], dtype=torch.float32, device=dev)
        W_bal = torch.as_tensor(jb["W_bal"], dtype=torch.float32, device=dev)
        K5_t = torch.as_tensor(jb["K5_tr"], dtype=torch.float32, device=dev)
        N5_t = torch.as_tensor(jb["N5_tr"], dtype=torch.float32, device=dev)
        E9_t = torch.as_tensor(jb["E9_tr"], dtype=torch.float32, device=dev)
        Tcap_t = torch.as_tensor(jb["T_cap_tri"], dtype=torch.float32, device=dev)
        pi_f = jb["pi_f"]
        Om_t = torch.as_tensor(jb["Om_f"], dtype=torch.float32, device=dev)

        n_langs, n_grps = len(pi_f), int(lang_to_grp.max()) + 1
        b0_bin = base_st3.logit_fn(pi_f).astype(np.float32)
        emp_e9 = jb["E9_tr"].sum(0) + 2.0
        b0_e9 = np.log(emp_e9 / emp_e9.sum(1, keepdims=True)).astype(np.float32)

        model = QwenWave5ChampionNet(sk, n_langs, n_grps, b0_bin, b0_e9).to(dev)
        lora_p = [p for nm, p in model.named_parameters() if p.requires_grad and nm.startswith("backbone.")]
        head_p = [p for nm, p in model.named_parameters() if p.requires_grad and not nm.startswith("backbone.")]
        opt_m = torch.optim.AdamW([
            {"params": lora_p, "lr": sp["lr_lora"], "weight_decay": 0.04},
            {"params": head_p, "lr": sp["lr_head"], "weight_decay": 0.015},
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

        tri_t = torch.as_tensor(tri, dtype=torch.long, device=dev)
        pi_t = torch.as_tensor(pi_f, dtype=torch.float32, device=dev)[None, :]
        ema_start = 3 if sp["epochs"] <= 10 else 4

        for ep in range(sp["epochs"]):
            model.train()
            perm_all = torch.randperm(n_tr, device=dev)
            for bi in range(steps_per_ep):
                loc = perm_all[bi * bs : (bi + 1) * bs]
                g_idx = tri_t[loc]
                px = gpu_augment_batch(imgs_u8_gpu[g_idx], sp["size"], mean_t, std_t)
                kb, wb = K_bal[loc], W_bal[loc]
                k5, n5 = K5_t[loc], N5_t[loc]
                e9, tc = E9_t[loc], Tcap_t[loc]

                if sp["mixup"] > 0.0 and np.random.rand() < sp["mixup"]:
                    lm = float(np.random.beta(0.4, 0.4))
                    pm = torch.randperm(bs, device=dev)
                    px = lm * px + (1.0 - lm) * px[pm]
                    kb = lm * kb + (1.0 - lm) * kb[pm]
                    wb = lm * wb + (1.0 - lm) * wb[pm]
                    k5 = lm * k5 + (1.0 - lm) * k5[pm]
                    n5 = lm * n5 + (1.0 - lm) * n5[pm]
                    e9 = lm * e9 + (1.0 - lm) * e9[pm]
                    tc = F.normalize(lm * tc + (1.0 - lm) * tc[pm], dim=-1)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if sp["kind"] == "vlm":
                        zb, ue9, chat = model(px, l2g_t, ids_row.expand(bs, -1), msk_row.expand(bs, -1))
                    else:
                        zb, ue9, chat = model(px, l2g_t)

                zb_f, ue9_f, chat_f = zb.float(), ue9.float(), chat.float()
                l_bin = torch.sum(wb * F.softplus(zb_f) - kb * zb_f) / (torch.clamp(wb.sum(), min=1.0) * LN2)
                l_e9 = -torch.sum(e9 * F.log_softmax(ue9_f, dim=-1)) / (torch.clamp(e9.sum(), min=1.0) * LN2)
                pr9 = torch.softmax(ue9_f, dim=-1)
                pc = torch.clamp(pr9[..., :4].sum(-1) / torch.clamp(pr9[..., :8].sum(-1), min=1e-6), 1e-5, 1.0 - 1e-5)
                zj = 0.72 * zb_f + 0.28 * torch.logit(pc)
                l_j = torch.sum(wb * F.softplus(zj) - kb * zj) / (torch.clamp(wb.sum(), min=1.0) * LN2)
                l_cap = (1.0 - (chat_f * tc).sum(dim=-1)).mean()

                # EXACT Wave-3 Direct Contrast + Pairwise Cultural Margin Ranking Loss on `zj`!
                m5 = (n5 >= 4.0).float()
                cnt5 = m5.sum(dim=1)
                y5 = torch.where(m5 > 0, k5 / torch.clamp(n5, min=1.0), torch.zeros_like(k5))
                y5_sm = torch.where(m5 > 0, (k5 + 1.0 * pi_t) / (n5 + 1.0), torch.zeros_like(k5))
                dy = (y5 - (y5 * m5).sum(1, keepdim=True) / torch.clamp(cnt5[:, None], min=1.0)) * m5
                yd = torch.sqrt(dy.pow(2).sum(1) + 1e-8)
                val_r = (cnt5 >= 3.0) & (yd > 1e-4)
                if val_r.any():
                    ps = torch.sigmoid(zj[val_r])
                    mv, cv = m5[val_r], cnt5[val_r, None]
                    dp = (ps - (ps * mv).sum(1, keepdim=True) / cv) * mv
                    l_r = 1.0 - ((dp * dy[val_r]).sum(1) / (torch.sqrt(dp.pow(2).sum(1) + 1e-8) * yd[val_r])).mean()

                    ys_v = y5_sm[val_r]
                    dY_p = ys_v[:, :, None] - ys_v[:, None, :]
                    Wp = (mv[:, :, None] * mv[:, None, :]) * (dY_p > 0.12).float() * dY_p
                    dP_p = ps[:, :, None] - ps[:, None, :]
                    l_pair = torch.sum(Wp * F.relu(0.70 * dY_p - dP_p)) / torch.clamp(Wp.sum(), min=1.0)
                else:
                    l_r = torch.tensor(0.0, device=dev)
                    l_pair = torch.tensor(0.0, device=dev)

                c_pen = 4e-4 * torch.sum(model.dW * (Om_t @ model.dW)) + 2e-4 * torch.einsum("lde,lm,mde->", model.dW9, Om_t, model.dW9)
                loss = 0.55 * l_bin + 0.45 * l_j + 0.50 * l_e9 + 0.30 * l_cap + 0.30 * l_r + 0.15 * l_pair + c_pen

                opt_m.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt_m.step()
                sched.step()

                dec = 0.982 if ep >= ema_start else 0.0
                with torch.no_grad():
                    for k_nm, p_v in model.named_parameters():
                        if k_nm in trainable_keys:
                            ema_sd[k_nm].mul_(dec).add_(p_v.detach().float(), alpha=1.0 - dec)

        with torch.no_grad():
            for k_nm, p_v in model.named_parameters():
                if k_nm in trainable_keys:
                    p_v.data.copy_(ema_sd[k_nm].to(p_v.dtype))
        model.eval()

        # CRITICAL: Include `tri` inside `inf_idx` so align_n5_intercepts sees exact train logits (ZERO intercept shift!)
        inf_idx = np.array(sorted(set(eval_indices.tolist()) | set(tri.tolist())), dtype=np.int64)
        inf_t = torch.as_tensor(inf_idx, dtype=torch.long, device=dev)
        z_acc = np.zeros((len(inf_idx), n_langs), dtype=np.float64)
        bs_ev = 32 if sp["kind"] == "vit" else 24
        for vid in range(sp["tta"]):
            for s in range(0, len(inf_idx), bs_ev):
                e = min(len(inf_idx), s + bs_ev)
                cur_b = e - s
                px_v = gpu_tta_view(imgs_u8_gpu[inf_t[s:e]], vid, sp["size"], mean_t, std_t)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if sp["kind"] == "vlm":
                        zb, ue9, _ = model(px_v, l2g_t, ids_row.expand(cur_b, -1), msk_row.expand(cur_b, -1))
                    else:
                        zb, ue9, _ = model(px_v, l2g_t)
                    pr9 = torch.softmax(ue9.float(), dim=-1)
                    pc = torch.clamp(pr9[..., :4].sum(-1) / torch.clamp(pr9[..., :8].sum(-1), min=1e-6), 1e-5, 1.0 - 1e-5)
                    zj = 0.72 * zb.float() + 0.28 * torch.logit(pc)
                    z_acc[s:e] += zj.cpu().numpy() / float(sp["tta"])

        del model, opt_m, ema_sd
        torch.cuda.empty_cache()
        print(f"[cuda:{gpu_id}] Finished {sk} split={tag} ({sp['epochs']}ep + {sp['tta']}-TTA) in {time.time() - t0:.1f}s", flush=True)
        outputs.append((sk, tag, inf_idx, z_acc.astype(np.float32)))

    return outputs


def main():
    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    print(f"[Wave-5 Definitive Qwen2.5-VL Champions (Exact 0.5094 Wave-3 Recipe)] GPUs={n_gpus}", flush=True)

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

    # Pre-tokenize exact single pure-image prompt (100 <|image_pad|> tokens for 280x280, compact 130 seq_len!)
    proc = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct", local_files_only=True)
    dummy_img = Image.new("RGB", (280, 280), (128, 128, 128))
    pure_txt = (
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        "Analyze the visual content, mood, symbolism, and cross-cultural emotional sentiment across 28 global cultures.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    tok_p = proc(text=[pure_txt], images=[dummy_img], return_tensors="pt")
    ids_pure_1d = tok_p["input_ids"][0].numpy().astype(np.int64)
    mask_pure_1d = tok_p["attention_mask"][0].numpy().astype(np.int64)
    pad_tok_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    assert int((ids_pure_1d == pad_tok_id).sum()) == 100
    print(f"[Compact Pure-Image Prompt] seq_len={len(ids_pure_1d)}, exact image_pad tokens=100 (verified!)", flush=True)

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

    K5_mat, N5_mat, K1_mat, N1_mat = [np.zeros((n_imgs, n_langs), np.float32) for _ in range(4)]
    for r in train_shares_1.itertuples(index=False):
        ii, ll = img2id[r.image], lang2id[r.language]
        K1_mat[ii, ll], N1_mat[ii, ll] = float(r.k), float(r.n)
        if r.n >= 5:
            K5_mat[ii, ll], N5_mat[ii, ll] = float(r.k), float(r.n)

    r1 = np.load(CACHE_DIR / "rank1_multimodal_signals_v1.npz")
    lp_npz = np.load(CACHE_DIR / "pure_train_caption_lupi_v1.npz")
    E9_dense = np.zeros((n_imgs, n_langs, 9), dtype=np.float32)
    E9_dense[lp_npz["cell_img"], lp_npz["cell_lang"]] = lp_npz["cell_emo9"]

    split_defs = [(f, tr_img_arr[folds_by_img[tr_img_arr] != f], tr_img_arr[folds_by_img[tr_img_arr] == f]) for f in range(5)] + [(-1, tr_img_arr, None)]
    split_payloads = {}
    for tag, tri, vai in split_defs:
        pi_f, _, Om_f = compute_cultural_precision(K1_mat, N1_mat, tri, lang_to_grp)
        lupi_t, _ = compute_fold_neural_lupi_and_s2_protos(tri, r1["siglip2_img"], lp_npz, K1_mat, N1_mat, pi_f)
        Kb, Wb = make_lang_balanced_targets(K5_mat[tri], N5_mat[tri], K1_mat[tri], N1_mat[tri], lupi_t)
        T_cap_tri = build_fold_caption_targets_256(tri, lp_npz)
        eval_idx = dev_img_arr if vai is None else np.unique(np.concatenate([vai, dev_img_arr]))
        split_payloads[tag] = (tri, vai, eval_idx, pi_f, Om_f, Kb, Wb, T_cap_tri)

    spec_order = ["w5_qwen25vl_vit_336_w3", "w5_qwen25vl_vit_280_attnmlp", "w5_qwen25vl_3b_vlm_w3"]
    gpu_queues = [[] for _ in range(n_gpus)]
    idx_q = 0
    for sk in spec_order:
        for tag, _, _ in split_defs:
            tri, _, eval_idx, pi_f, Om_f, Kb, Wb, Tcap = split_payloads[tag]
            gpu_queues[idx_q % n_gpus].append({
                "spec_key": sk, "tag": tag, "tri": tri, "eval_indices": eval_idx,
                "K_bal": Kb, "W_bal": Wb, "K5_tr": K5_mat[tri], "N5_tr": N5_mat[tri],
                "E9_tr": E9_dense[tri], "T_cap_tri": Tcap, "pi_f": pi_f, "Om_f": Om_f,
            })
            idx_q += 1

    print(f"[Dispatch] Running {idx_q} Wave-5 Qwen2.5-VL Champion models across {n_gpus}x L40S GPUs...", flush=True)
    all_res = []
    with ProcessPoolExecutor(max_workers=n_gpus, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(run_gpu_worker_wave5, g, gpu_queues[g], all_images, lang_to_grp, ids_pure_1d, mask_pure_1d) for g in range(n_gpus)]
        for ft in futs:
            all_res.extend(ft.result())

    payload = {"images": np.array(all_images), "languages": np.array(languages)}
    print(f"\n{'Wave-5 Qwen2.5-VL Champions (Exact W3)':<36} | {'Tr Contrast':>11} {'Tr LL17':>9} | {'Val Contrast':>12} {'Val LL17':>9} | {'<=0.88':>7} {'>0.88':>7}")
    print("-" * 108)
    for sk in spec_order:
        oof_p = np.zeros((n_imgs, n_langs), dtype=np.float32)
        bag_z, full_z = np.zeros((n_imgs, n_langs), dtype=np.float64), np.zeros((n_imgs, n_langs), dtype=np.float64)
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

    w5_oof = base_st3.sigmoid_fn(sum(base_st3.logit_fn(payload[f"oof_{sk}"]) for sk in spec_order) / len(spec_order)).astype(np.float32)
    w5_te = base_st3.sigmoid_fn(sum(base_st3.logit_fn(payload[f"test_{sk}"]) for sk in spec_order) / len(spec_order)).astype(np.float32)
    tc, tl, _ = ev_tr.eval_mat(w5_oof)
    vc, vl, _ = ev_va.eval_mat(w5_te)
    rlo, rhi, _ = eval_slices_report(w5_te, eval_val, df, img2id, lang2id)
    print("-" * 108)
    print(f"{'Wave5_3Arch_QwenChampions_Ensemble':<36} | {tc:11.4f} {tl:9.4f} | {vc:12.4f} {vl:9.4f} | {rlo:7.4f} {rhi:7.4f}", flush=True)

    np.savez_compressed(OUT_WAVE5, **payload)
    print(f"\n[Saved] {OUT_WAVE5} ({OUT_WAVE5.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
