#!/usr/bin/env python3
"""End-to-End 5-Fold Fine-Tuning of High-Resolution Vision Transformers for ST3 across 4x NVIDIA L40S GPUs:
  1) E2E_SigLIP_Large_384_LoRA_MT (google/siglip-large-patch16-384 @ 384x384)
  2) E2E_CLIP_Large_14_LoRA_MT    (openai/clip-vit-large-patch14 @ 224x224)
  3) E2E_DINOv2_Large_336_LoRA_MT (facebook/dinov2-large @ 336x336 with pos-emb interpolation)

100% Strictly `split == 'train'` Trained (0.00% `val` leakage):
  - LoRA (r=16, alpha=32) across all 24 ViT blocks + Learnable Spatial Attention Pooling
  - 4-Head Multi-Task Cultural Supervision:
      (1) 28-Language Hierarchical Cultural Binomial CE (with Cultural Precision Graph Laplacian Omega_cult + Neural LUPI)
      (2) 28-Language x 9-Emotion Multinomial CE (ALL 165,013 train rows incl. 'something else'!)
      (3) Cross-Modal Human Caption LUPI Distillation (predicting fold-pure SigLIP2+AfroXLMR 256D human caption vector!)
      (4) Direct Differentiable Within-Painting Cultural Contrast Loss (1 - Pearson r)
  - Image-space Mixup (Beta 0.4) + RandomResizedCrop + HFlip + ColorJitter + Cosine Annealing + EMA + 4-View TTA!
  - Saves both direct E2E OOF/Test predictions AND fold-pure emotion-adapted 768D visual embeddings to disk!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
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

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
from peft import LoraConfig, get_peft_model
from sklearn.model_selection import GroupKFold
from transformers import AutoModel, CLIPVisionModel, SiglipVisionModel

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
OUT_CACHE = CACHE_DIR / "e2e_vision_ft_st3_v1.npz"

BACKBONE_SPECS = {
    "siglip_l_384": {
        "model_id": "google/siglip-large-patch16-384",
        "size": 384,
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "targets": ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        "bs": 24,
        "epochs": 15,
        "lr_lora": 1.6e-4,
        "lr_head": 1.2e-3,
    },
    "clip_l_14": {
        "model_id": "openai/clip-vit-large-patch14",
        "size": 224,
        "mean": (0.48145466, 0.4578275, 0.40821073),
        "std": (0.26862954, 0.26130258, 0.27577711),
        "targets": ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        "bs": 32,
        "epochs": 15,
        "lr_lora": 1.5e-4,
        "lr_head": 1.2e-3,
    },
    "dinov2_l_336": {
        "model_id": "facebook/dinov2-large",
        "size": 336,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "targets": ["query", "key", "value", "dense", "fc1", "fc2"],
        "bs": 28,
        "epochs": 15,
        "lr_lora": 1.4e-4,
        "lr_head": 1.2e-3,
    },
}


class PaintingDataset(Dataset):
    def __init__(self, img_paths: list[str], indices: np.ndarray, transform, preload_size: int = 416):
        self.indices = indices
        self.transform = transform
        self.imgs: list[Image.Image] = []
        for idx in indices:
            with Image.open(ROOT / "images" / img_paths[idx]) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((preload_size, preload_size), Image.BICUBIC)
                self.imgs.append(rgb.copy())

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.transform(self.imgs[i]), i


class MultiTaskCulturalViT(nn.Module):
    def __init__(self, spec_key: str, n_langs: int, n_grps: int, b0_bin: np.ndarray, b0_e9: np.ndarray):
        super().__init__()
        self.spec_key = spec_key
        sp = BACKBONE_SPECS[spec_key]
        if spec_key == "siglip_l_384":
            base = SiglipVisionModel.from_pretrained(sp["model_id"], local_files_only=True, dtype=torch.bfloat16)
        elif spec_key == "clip_l_14":
            base = CLIPVisionModel.from_pretrained(sp["model_id"], local_files_only=True, dtype=torch.bfloat16)
        else:
            base = AutoModel.from_pretrained(sp["model_id"], local_files_only=True, dtype=torch.bfloat16)

        lora_cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.10, bias="none", target_modules=sp["targets"],
        )
        self.backbone = get_peft_model(base, lora_cfg)
        # Keep final normalization layers trainable in fp32 for clean adaptation
        for nm, p in self.backbone.named_parameters():
            if any(k in nm for k in ("post_layernorm", "layernorm", "head.layernorm")) and "layers." not in nm and "layer." not in nm:
                p.requires_grad = True
                p.data = p.data.float()

        d_h = int(base.config.hidden_size)
        self.attn_pool = nn.Sequential(nn.Linear(d_h, 256), nn.Tanh(), nn.Linear(256, 1))
        self.neck = nn.Sequential(
            nn.LayerNorm(d_h * 3),
            nn.Dropout(0.35),
            nn.Linear(d_h * 3, 768),
            nn.SiLU(),
            nn.LayerNorm(768),
        )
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

    def encode_backbone(self, px: torch.Tensor) -> torch.Tensor:
        if self.spec_key == "dinov2_l_336":
            out = self.backbone(pixel_values=px, interpolate_pos_encoding=True)
            seq = out.last_hidden_state.float()
            cls_v = seq[:, 0]
            patches = seq[:, 1:]
        elif self.spec_key == "clip_l_14":
            out = self.backbone(pixel_values=px)
            seq = out.last_hidden_state.float()
            cls_v = out.pooler_output.float()
            patches = seq[:, 1:]
        else:
            out = self.backbone(pixel_values=px)
            seq = out.last_hidden_state.float()
            cls_v = out.pooler_output.float() if getattr(out, "pooler_output", None) is not None else seq.mean(1)
            patches = seq

        w_att = torch.softmax(self.attn_pool(patches), dim=1)
        att_v = (patches * w_att).sum(dim=1)
        mean_v = patches.mean(dim=1)
        cat_v = torch.cat([cls_v, mean_v, att_v], dim=-1)
        return self.neck(cat_v)

    def forward(self, px: torch.Tensor, l2g: torch.Tensor):
        h = self.encode_backbone(px)
        hd = self.drop_h(h)
        z_bin = self.b_l[None, :] + (hd @ self.w_glob)[:, None] * (1.0 + self.d_alpha)[None, :] + hd @ (self.W_reg[l2g] + self.dW).T
        u_e9 = self.b9[None, :, :] + (hd @ self.Wg9)[:, None, :] + torch.einsum("bd,lde->ble", hd, self.Wr9[l2g] + self.dW9)
        c_hat = F.normalize(self.cap_head(hd), dim=-1)
        return z_bin, u_e9, c_hat, F.normalize(h, dim=-1)


def build_fold_caption_targets_256(tri: np.ndarray, lp_npz) -> np.ndarray:
    """Strictly fold-pure (`tri` ONLY!) 256D L2-normalized painting human-caption target tensor [len(tri), 256]."""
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


def train_one_fold_worker(args: dict):
    t0 = time.time()
    spec_key = args["spec_key"]
    fold = args["fold"]
    device = args["device"]
    sp = BACKBONE_SPECS[spec_key]
    dev = torch.device(device)
    torch.manual_seed(1000 + fold * 37)
    np.random.seed(1000 + fold * 37)
    torch.backends.cudnn.benchmark = True

    all_images = args["all_images"]
    tri = args["tri"]
    eval_indices = args["eval_indices"]  # union of vai and dev_test images!
    K_bal = args["K_bal"]
    W_bal = args["W_bal"]
    K5_tr = args["K5_tr"]
    N5_tr = args["N5_tr"]
    E9_tr = args["E9_tr"]
    T_cap_tri = args["T_cap_tri"]
    pi_f = args["pi_f"]
    Om_f = args["Om_f"]
    lang_to_grp = args["lang_to_grp"]

    n_langs, n_grps = len(pi_f), int(lang_to_grp.max()) + 1
    sz = sp["size"]
    mean, std = sp["mean"], sp["std"]

    tf_train = T.Compose([
        T.RandomResizedCrop((sz, sz), scale=(0.74, 1.0), ratio=(0.85, 1.18), antialias=True),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.08, hue=0.015),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])
    # 4-View TTA transforms
    tta_tfs = [
        T.Compose([T.Resize((sz, sz), antialias=True), T.ToTensor(), T.Normalize(mean=mean, std=std)]),
        T.Compose([T.Resize((sz, sz), antialias=True), T.RandomHorizontalFlip(p=1.0), T.ToTensor(), T.Normalize(mean=mean, std=std)]),
        T.Compose([T.Resize((int(sz * 1.14), int(sz * 1.14)), antialias=True), T.CenterCrop((sz, sz)), T.ToTensor(), T.Normalize(mean=mean, std=std)]),
        T.Compose([T.Resize((int(sz * 1.14), int(sz * 1.14)), antialias=True), T.CenterCrop((sz, sz)), T.RandomHorizontalFlip(p=1.0), T.ToTensor(), T.Normalize(mean=mean, std=std)]),
    ]

    ds_tr = PaintingDataset(all_images, tri, tf_train, preload_size=max(sz + 48, 384))
    dl_tr = DataLoader(ds_tr, batch_size=sp["bs"], shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    b0_bin = base_st3.logit_fn(pi_f).astype(np.float32)
    emp_e9 = E9_tr.sum(0) + 2.0
    b0_e9 = np.log(emp_e9 / emp_e9.sum(1, keepdims=True)).astype(np.float32)

    model = MultiTaskCulturalViT(spec_key, n_langs, n_grps, b0_bin, b0_e9).to(dev)
    l2g_t = torch.as_tensor(lang_to_grp, dtype=torch.long, device=dev)
    Om_t = torch.as_tensor(Om_f, dtype=torch.float32, device=dev)

    K_bal_t = torch.as_tensor(K_bal, dtype=torch.float32, device=dev)
    W_bal_t = torch.as_tensor(W_bal, dtype=torch.float32, device=dev)
    K5_t = torch.as_tensor(K5_tr, dtype=torch.float32, device=dev)
    N5_t = torch.as_tensor(N5_tr, dtype=torch.float32, device=dev)
    E9_t = torch.as_tensor(E9_tr, dtype=torch.float32, device=dev)
    Tcap_t = torch.as_tensor(T_cap_tri, dtype=torch.float32, device=dev)

    lora_params, head_params = [], []
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if nm.startswith("backbone."):
            lora_params.append(p)
        else:
            head_params.append(p)

    opt_m = torch.optim.AdamW(
        [{"params": lora_params, "lr": sp["lr_lora"], "weight_decay": 0.04}, {"params": head_params, "lr": sp["lr_head"], "weight_decay": 0.015}],
    )
    total_steps = sp["epochs"] * len(dl_tr)
    warmup_steps = max(1, int(0.10 * total_steps))

    def lr_lambda(st):
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = float(st - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt_m, lr_lambda)
    trainable_keys = {nm for nm, p in model.named_parameters() if p.requires_grad}
    ema_sd = {nm: p.detach().float().clone() for nm, p in model.named_parameters() if p.requires_grad}

    step = 0
    for ep in range(sp["epochs"]):
        model.train()
        for px, loc_idx in dl_tr:
            px = px.to(dev, non_blocking=True)
            loc_idx = loc_idx.to(dev, non_blocking=True)
            kb, wb = K_bal_t[loc_idx], W_bal_t[loc_idx]
            k5, n5 = K5_t[loc_idx], N5_t[loc_idx]
            e9, tc = E9_t[loc_idx], Tcap_t[loc_idx]

            # Image-Space Mixup (50% of batches) on continuous cultural targets!
            if np.random.rand() < 0.50:
                lam_m = float(np.random.beta(0.4, 0.4))
                perm = torch.randperm(px.size(0), device=dev)
                px = lam_m * px + (1.0 - lam_m) * px[perm]
                kb = lam_m * kb + (1.0 - lam_m) * kb[perm]
                wb = lam_m * wb + (1.0 - lam_m) * wb[perm]
                k5 = lam_m * k5 + (1.0 - lam_m) * k5[perm]
                n5 = lam_m * n5 + (1.0 - lam_m) * n5[perm]
                e9 = lam_m * e9 + (1.0 - lam_m) * e9[perm]
                tc = F.normalize(lam_m * tc + (1.0 - lam_m) * tc[perm], dim=-1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_bin, u_e9, c_hat, _ = model(px, l2g_t)

            z_bin_f, u_e9_f, c_hat_f = z_bin.float(), u_e9.float(), c_hat.float()
            l_bin = torch.sum(wb * F.softplus(z_bin_f) - kb * z_bin_f) / (torch.clamp(wb.sum(), min=1.0) * LN2)
            l_e9 = -torch.sum(e9 * F.log_softmax(u_e9_f, dim=-1)) / (torch.clamp(e9.sum(), min=1.0) * LN2)
            pr9 = torch.softmax(u_e9_f, dim=-1)
            p_cond = torch.clamp(pr9[..., :4].sum(-1) / torch.clamp(pr9[..., :8].sum(-1), min=1e-6), 1e-5, 1.0 - 1e-5)
            z_joint = 0.72 * z_bin_f + 0.28 * torch.logit(p_cond)
            l_joint = torch.sum(wb * F.softplus(z_joint) - kb * z_joint) / (torch.clamp(wb.sum(), min=1.0) * LN2)
            l_cap = (1.0 - (c_hat_f * tc).sum(dim=-1)).mean()

            # Direct differentiable within-painting contrast loss
            m5 = (n5 >= 4.0).float()
            cnt5 = m5.sum(dim=1)
            y5 = torch.where(m5 > 0, k5 / torch.clamp(n5, min=1.0), torch.zeros_like(k5))
            dy = (y5 - (y5 * m5).sum(1, keepdim=True) / torch.clamp(cnt5[:, None], min=1.0)) * m5
            yd = torch.sqrt(dy.pow(2).sum(1) + 1e-8)
            valid = (cnt5 >= 3.0) & (yd > 1e-4)
            if valid.any():
                ps = torch.sigmoid(z_joint[valid])
                mv, cv = m5[valid], cnt5[valid, None]
                dp = (ps - (ps * mv).sum(1, keepdim=True) / cv) * mv
                l_r = 1.0 - ((dp * dy[valid]).sum(1) / (torch.sqrt(dp.pow(2).sum(1) + 1e-8) * yd[valid])).mean()
            else:
                l_r = torch.tensor(0.0, device=dev)

            cult_pen = 4e-4 * torch.sum(model.dW * (Om_t @ model.dW)) + 2e-4 * torch.einsum("lde,lm,mde->", model.dW9, Om_t, model.dW9)
            loss = 0.55 * l_bin + 0.45 * l_joint + 0.50 * l_e9 + 0.30 * l_cap + 0.14 * l_r + cult_pen

            opt_m.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt_m.step()
            sched.step()
            step += 1

            dec = 0.985 if ep >= 4 else 0.0
            with torch.no_grad():
                for k_nm, p_v in model.named_parameters():
                    if k_nm in trainable_keys:
                        ema_sd[k_nm].mul_(dec).add_(p_v.detach().float(), alpha=1.0 - dec)

    # Load EMA weights for 4-View TTA inference on eval_indices (vai + dev_test) AND tri (for n>=5 intercept align)!
    with torch.no_grad():
        for k_nm, p_v in model.named_parameters():
            if k_nm in trainable_keys:
                p_v.data.copy_(ema_sd[k_nm].to(p_v.dtype))
    model.eval()

    # Preload PIL images for all needed indices (eval_indices + tri)
    infer_indices = np.array(sorted(set(eval_indices.tolist()) | set(tri.tolist())), dtype=np.int64)
    pil_map: list[Image.Image] = []
    for g_idx in infer_indices:
        with Image.open(ROOT / "images" / all_images[g_idx]) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((max(sz + 48, 384), max(sz + 48, 384)), Image.BICUBIC)
            pil_map.append(rgb.copy())

    n_inf = len(infer_indices)
    z_acc = np.zeros((n_inf, n_langs), dtype=np.float64)
    emb_acc = np.zeros((n_inf, 768), dtype=np.float64)
    bs_eval = 48

    for tf_v in tta_tfs:
        for s in range(0, n_inf, bs_eval):
            e = min(n_inf, s + bs_eval)
            batch_px = torch.stack([tf_v(pil_map[i]) for i in range(s, e)], dim=0).to(dev)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zb, ue9, _, h_n = model(batch_px, l2g_t)
                pr9 = torch.softmax(ue9.float(), dim=-1)
                pc = torch.clamp(pr9[..., :4].sum(-1) / torch.clamp(pr9[..., :8].sum(-1), min=1e-6), 1e-5, 1.0 - 1e-5)
                zj = 0.72 * zb.float() + 0.28 * torch.logit(pc)
                z_acc[s:e] += zj.cpu().numpy() / len(tta_tfs)
                emb_acc[s:e] += h_n.float().cpu().numpy() / len(tta_tfs)

    del model
    torch.cuda.empty_cache()
    print(f"[{device}] Finished {spec_key} fold {fold} ({sp['epochs']} ep + 4-TTA) in {time.time() - t0:.1f}s", flush=True)
    return spec_key, fold, infer_indices, z_acc.astype(np.float32), base_st3.l2_norm(emb_acc.astype(np.float32))


def run_gpu_queue_worker(gpu_jobs: list[dict]):
    return [train_one_fold_worker(jb) for jb in gpu_jobs]


def main():
    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    print(f"[E2E High-Res Multi-Task Vision Fine-Tuning] GPUs={n_gpus}", flush=True)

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

    # Prepare fold payloads strictly from `tri` (0% vai/val leakage!)
    fold_data = {}
    for f in range(5):
        tri = tr_img_arr[folds_by_img[tr_img_arr] != f]
        vai = tr_img_arr[folds_by_img[tr_img_arr] == f]
        pi_f, _, Om_f = compute_cultural_precision(K1_mat, N1_mat, tri, lang_to_grp)
        lupi_t, _ = compute_fold_neural_lupi_and_s2_protos(tri, r1["siglip2_img"], lp_npz, K1_mat, N1_mat, pi_f)
        Kb, Wb = make_lang_balanced_targets(K5_mat[tri], N5_mat[tri], K1_mat[tri], N1_mat[tri], lupi_t)
        T_cap_tri = build_fold_caption_targets_256(tri, lp_npz)
        fold_data[f] = (tri, vai, pi_f, Om_f, Kb, Wb, T_cap_tri)

    jobs = []
    job_idx = 0
    for sk in ("siglip_l_384", "clip_l_14", "dinov2_l_336"):
        for f in range(5):
            tri, vai, pi_f, Om_f, Kb, Wb, T_cap_tri = fold_data[f]
            jobs.append({
                "spec_key": sk, "fold": f, "device": f"cuda:{job_idx % n_gpus}",
                "all_images": all_images, "tri": tri, "eval_indices": np.unique(np.concatenate([vai, dev_img_arr])),
                "K_bal": Kb, "W_bal": Wb, "K5_tr": K5_mat[tri], "N5_tr": N5_mat[tri],
                "E9_tr": E9_dense[tri], "T_cap_tri": T_cap_tri,
                "pi_f": pi_f, "Om_f": Om_f, "lang_to_grp": lang_to_grp,
            })
            job_idx += 1

    print(f"[Dispatch] Running {len(jobs)} E2E ViT-Large LoRA folds across {n_gpus}x L40S GPUs in dedicated per-GPU queues...", flush=True)
    gpu_queues = [[] for _ in range(n_gpus)]
    for i, jb in enumerate(jobs):
        g = i % n_gpus
        jb["device"] = f"cuda:{g}"
        gpu_queues[g].append(jb)

    results = []
    with ProcessPoolExecutor(max_workers=n_gpus, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(run_gpu_queue_worker, q) for q in gpu_queues if q]
        for ft in futs:
            results.extend(ft.result())

    payload = {"images": np.array(all_images), "languages": np.array(languages)}
    print(f"\n{'E2E Fine-Tuned ViT-Large Model (4-TTA)':<36} | {'Tr Contrast':>11} {'Tr LL17':>9} | {'Val Contrast':>12} {'Val LL17':>9} | {'<=0.88':>7} {'>0.88':>7}")
    print("-" * 108)
    for sk in ("siglip_l_384", "clip_l_14", "dinov2_l_336"):
        oof_p = np.zeros((n_imgs, n_langs), dtype=np.float32)
        bag_z = np.zeros((n_imgs, n_langs), dtype=np.float64)
        emb_oof_and_test = np.zeros((n_imgs, 768), dtype=np.float64)
        dev_cnt = np.zeros((n_imgs, 1), dtype=np.float64)

        for r_sk, f, inf_idx, z_inf, emb_inf in results:
            if r_sk != sk:
                continue
            tri, vai = fold_data[f][0], fold_data[f][1]
            z_full = np.zeros((n_imgs, n_langs), dtype=np.float32)
            z_full[inf_idx] = z_inf
            pr_full = align_n5_intercepts(base_st3.sigmoid_fn(z_full), tri, K5_mat, N5_mat, 0.80)
            oof_p[vai] = pr_full[vai]
            bag_z[dev_img_arr] += base_st3.logit_fn(pr_full[dev_img_arr]) / 5.0

            # Fold-pure adapted embeddings: `vai` gets strict OOF fold `f`; non-train (dev) gets 5-fold average!
            e_full = np.zeros((n_imgs, 768), dtype=np.float64)
            e_full[inf_idx] = emb_inf
            emb_oof_and_test[vai] = e_full[vai]
            emb_oof_and_test[dev_img_arr] += e_full[dev_img_arr]
            dev_cnt[dev_img_arr] += 1.0

        test_p = oof_p.copy()
        test_p[dev_img_arr] = base_st3.sigmoid_fn(bag_z[dev_img_arr]).astype(np.float32)
        emb_oof_and_test[dev_img_arr] /= np.maximum(dev_cnt[dev_img_arr], 1.0)
        emb_norm = base_st3.l2_norm(emb_oof_and_test.astype(np.float32))

        payload[f"oof_{sk}"] = oof_p
        payload[f"test_{sk}"] = test_p
        payload[f"emb_{sk}"] = emb_norm

        tc, tl, _ = ev_tr.eval_mat(oof_p)
        vc, vl, _ = ev_va.eval_mat(test_p)
        rlo, rhi, _ = eval_slices_report(test_p, eval_val, df, img2id, lang2id)
        print(f"{'E2E_' + sk:<36} | {tc:11.4f} {tl:9.4f} | {vc:12.4f} {vl:9.4f} | {rlo:7.4f} {rhi:7.4f}", flush=True)

    # Check 3-backbone E2E ensemble right away!
    e2e_oof_3 = base_st3.sigmoid_fn(sum(base_st3.logit_fn(payload[f"oof_{sk}"]) for sk in ("siglip_l_384", "clip_l_14", "dinov2_l_336")) / 3.0).astype(np.float32)
    e2e_te_3 = base_st3.sigmoid_fn(sum(base_st3.logit_fn(payload[f"test_{sk}"]) for sk in ("siglip_l_384", "clip_l_14", "dinov2_l_336")) / 3.0).astype(np.float32)
    tc, tl, _ = ev_tr.eval_mat(e2e_oof_3)
    vc, vl, _ = ev_va.eval_mat(e2e_te_3)
    rlo, rhi, _ = eval_slices_report(e2e_te_3, eval_val, df, img2id, lang2id)
    print("-" * 108)
    print(f"{'E2E_3Backbone_LoRA_Ensemble':<36} | {tc:11.4f} {tl:9.4f} | {vc:12.4f} {vl:9.4f} | {rlo:7.4f} {rhi:7.4f}", flush=True)

    np.savez_compressed(OUT_CACHE, **payload)
    print(f"\n[Saved] {OUT_CACHE} ({OUT_CACHE.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
