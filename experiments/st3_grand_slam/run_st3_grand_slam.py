#!/usr/bin/env python3
"""Subtask 3 Grand Slam: Multi-Backbone, Multi-Granularity Cultural Contrast Ensemble."""
import json
import os
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "experiments" / "st3_grand_slam"
CACHE_DIR = EXP_DIR / "cache"
RES_DIR = EXP_DIR / "results"

POSITIVE = ["amusement", "awe", "contentment", "excitement"]
NEGATIVE = ["anger", "disgust", "fear", "sadness"]
AMBIGUOUS = ["something else", "other"]
EMOTIONS_8 = POSITIVE + NEGATIVE
EMOTIONS_10 = EMOTIONS_8 + AMBIGUOUS
POS_SET, NEG_SET = set(POSITIVE), set(NEGATIVE)
LANG_FIX = {"arabic": "Arabic", "chinese": "Chinese", "english": "English"}

MACRO_GROUPS = {
    "Chinese": "EastAsia", "Japanese": "EastAsia", "Korean": "EastAsia",
    "Indonesian": "SEAsia", "Malay": "SEAsia", "Vietnamese": "SEAsia",
    "Tagalog": "SEAsia", "Filipino": "SEAsia", "Thai": "SEAsia", "Burmese": "SEAsia",
    "Hindi": "SouthAsia", "Tamil": "SouthAsia", "Bengali": "SouthAsia", "Urdu": "SouthAsia",
    "Amharic": "Africa", "Hausa": "Africa", "Igbo": "Africa", "Oromo": "Africa",
    "Somali": "Africa", "Swahili": "Africa", "Tigrinya": "Africa", "Twi": "Africa",
    "Yoruba": "Africa", "Zulu": "Africa", "Kinyarwanda": "Africa", "Shona": "Africa",
    "Arabic": "MENA", "Hebrew": "MENA", "Persian": "MENA", "Turkish": "MENA",
    "English": "West", "French": "West", "German": "West", "Spanish": "West",
    "Portuguese": "West", "Italian": "West", "Dutch": "West",
    "Russian": "EastEuro", "Polish": "EastEuro", "Ukrainian": "EastEuro",
    "Romanian": "EastEuro", "Greek": "EastEuro", "Czech": "EastEuro", "Hungarian": "EastEuro",
}

CLIP_PROMPTS = [
    "a joyful amusing funny lighthearted painting", "an awe inspiring majestic sublime painting",
    "a peaceful calm serene contented painting", "an exciting energetic vibrant dynamic painting",
    "an angry violent aggressive furious painting", "a disgusting grotesque repulsive disturbing painting",
    "a terrifying dark fearful creepy nightmare painting", "a sad melancholic lonely grieving tragic painting",
    "an ambiguous mysterious puzzling enigmatic artwork", "a warm bright sunny colorful landscape",
    "a gloomy dark stormy night scene", "a religious Christian Madonna crucifixion biblical painting",
    "a sensual nude human body figure painting", "an abstract geometric minimalist color field painting",
    "a classical royal aristocratic portrait painting", "war death skulls blood suffering battle",
    "flowers spring garden blooming nature beauty", "traditional Asian ink peaceful nature harmony",
    "chaotic distorted expressionist emotional brushwork", "domestic family children daily life warmth",
    "red crimson blood fire passion color", "yellow gold bright radiant light",
    "blue calm ocean sky tranquility", "black shadow void emptiness mourning",
]


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def l2_norm(x, eps=1e-8):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def logit_fn(p, eps=1e-6):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid_fn(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def evaluate_predictions(shares_df, preds, return_all=False):
    p = np.clip(np.asarray(preds, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    k = shares_df["k"].to_numpy(dtype=np.float64)
    n = shares_df["n"].to_numpy(dtype=np.float64)
    y = k / n

    ll_w_bits = -np.sum(k * np.log2(p) + (n - k) * np.log2(1.0 - p)) / np.sum(n)
    ll_u_bits = -np.mean(y * np.log2(p) + (1.0 - y) * np.log2(1.0 - p))

    pearsons, spearmans, weights_n = [], [], []
    y_dem, p_dem = [], []
    tmp = pd.DataFrame({"img": shares_df["image"].values, "y": y, "p": p, "n": n})
    for _, grp in tmp.groupby("img", sort=False):
        yi, pi, ni = grp["y"].values, grp["p"].values, grp["n"].values
        if len(yi) < 2:
            continue
        y_dem.append(yi - yi.mean())
        p_dem.append(pi - pi.mean())
        if np.std(yi) < 1e-12:
            continue
        if np.std(pi) < 1e-12:
            r_p, r_s = 0.0, 0.0
        else:
            r_p = float(np.corrcoef(yi, pi)[0, 1])
            r_s = float(stats.spearmanr(yi, pi).statistic)
            if np.isnan(r_p):
                r_p = 0.0
            if np.isnan(r_s):
                r_s = 0.0
        pearsons.append(r_p)
        spearmans.append(r_s)
        weights_n.append(len(yi))

    c_mean_r = float(np.mean(pearsons)) if pearsons else 0.0
    c_wt_r = float(np.average(pearsons, weights=weights_n)) if pearsons else 0.0
    y_dem_cat = np.concatenate(y_dem) if y_dem else np.zeros(2)
    p_dem_cat = np.concatenate(p_dem) if p_dem else np.zeros(2)
    c_pool_r = 0.0 if np.std(p_dem_cat) < 1e-12 else float(np.corrcoef(y_dem_cat, p_dem_cat)[0, 1])
    c_spear = float(np.mean(spearmans)) if spearmans else 0.0

    if return_all:
        return {
            "contrast_mean_r": c_mean_r, "contrast_wt_r": c_wt_r,
            "contrast_pool_r": c_pool_r, "contrast_spearman": c_spear,
            "ll_w_bits": float(ll_w_bits), "ll_u_bits": float(ll_u_bits),
        }
    return c_mean_r, float(ll_w_bits)


def load_image_index(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list):
        return {str(p).strip(): i for i, p in enumerate(obj)}
    if isinstance(obj, dict):
        first_v = next(iter(obj.values()))
        if isinstance(first_v, int):
            return {str(k).strip(): int(v) for k, v in obj.items()}
        if isinstance(first_v, str):
            return {str(v).strip(): int(k) for k, v in obj.items()}
        for key in ("image_to_idx", "img2idx", "images", "paths", "names", "index"):
            if key in obj:
                sub = obj[key]
                if isinstance(sub, list):
                    return {str(p).strip(): i for i, p in enumerate(sub)}
                if isinstance(sub, dict):
                    return {str(k).strip(): int(v) for k, v in sub.items()}
    raise ValueError(f"Unrecognized image_index format in {json_path}")


def pool_patch_mmap(npy_path, order_idx, chunk=256):
    arr = np.load(npy_path, mmap_mode="r")
    n_tot, _, dim = arr.shape
    means = np.empty((n_tot, dim), dtype=np.float32)
    stds = np.empty((n_tot, dim), dtype=np.float32)
    for s in range(0, n_tot, chunk):
        e = min(n_tot, s + chunk)
        blk = np.asarray(arr[s:e], dtype=np.float32)
        means[s:e] = blk.mean(axis=1)
        stds[s:e] = blk.std(axis=1)
    return l2_norm(means[order_idx]), l2_norm(stds[order_idx])


def extract_clip_features(all_images, device):
    cache_path = CACHE_DIR / "clip_vitb32_zs.npz"
    if cache_path.exists():
        dat = np.load(cache_path, allow_pickle=True)
        cached_map = {str(k): i for i, k in enumerate(dat["images"])}
        if all(im in cached_map for im in all_images):
            idx = [cached_map[im] for im in all_images]
            return dat["img_emb"][idx].astype(np.float32), dat["zs_scores"][idx].astype(np.float32)
    try:
        from transformers import CLIPModel, CLIPProcessor
        model_id = "openai/clip-vit-base-patch32"
        model = CLIPModel.from_pretrained(model_id).to(device).eval()
        proc = CLIPProcessor.from_pretrained(model_id)
        img_batches = []
        for s in range(0, len(all_images), 64):
            pil_imgs = [Image.open(ROOT / "images" / p).convert("RGB") for p in all_images[s:s + 64]]
            with torch.no_grad():
                inp = proc(images=pil_imgs, return_tensors="pt").to(device)
                out = model.get_image_features(**inp)
                if not isinstance(out, torch.Tensor):
                    out = out.pooler_output if hasattr(out, "pooler_output") else out[0]
                img_batches.append(F.normalize(out.float(), dim=-1).cpu().numpy())
        img_emb = np.concatenate(img_batches, axis=0).astype(np.float32)
        with torch.no_grad():
            tinp = proc(text=CLIP_PROMPTS, return_tensors="pt", padding=True, truncation=True).to(device)
            tout = model.get_text_features(**tinp)
            if not isinstance(tout, torch.Tensor):
                tout = tout.pooler_output if hasattr(tout, "pooler_output") else tout[0]
            txt_emb = F.normalize(tout.float(), dim=-1).cpu().numpy()
        zs_scores = (img_emb @ txt_emb.T) * 10.0
        np.savez_compressed(cache_path, images=np.array(all_images), img_emb=img_emb, zs_scores=zs_scores)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return img_emb, zs_scores
    except Exception as exc:
        print(f"[WARN] CLIP extraction fallback ({exc}); using zeros placeholder.")
        return np.zeros((len(all_images), 512), dtype=np.float32), np.zeros((len(all_images), len(CLIP_PROMPTS)), dtype=np.float32)


def load_all_visual_views(all_images, device):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    clip_emb, clip_zs = extract_clip_features(all_images, device)

    vcache = CACHE_DIR / "pooled_multibackbone_v1.npz"
    if vcache.exists():
        dat = np.load(vcache, allow_pickle=True)
        cmap = {str(k): i for i, k in enumerate(dat["images"])}
        if all(im in cmap for im in all_images):
            idx = [cmap[im] for im in all_images]
            views = {k: dat[k][idx].astype(np.float32) for k in dat.files if k != "images"}
            views["clip_b"] = clip_emb
            views["clip_zs"] = clip_zs
            return views

    print("[VisualCache] Pooling multi-backbone CLS + Patch Mean/Std + Qwen2.5-VL + Color...")
    afr_dir = ROOT / "experiments" / "st1_african_11" / "cache"
    bmk_dir = ROOT / "experiments" / "st1_benchmark" / "cache"
    idx_afr_map = load_image_index(afr_dir / "image_index.json")
    idx_bmk_map = load_image_index(bmk_dir / "image_index.json")
    ia = np.array([idx_afr_map[im] for im in all_images], dtype=np.int64)
    ib = np.array([idx_bmk_map[im] for im in all_images], dtype=np.int64)

    views = {
        "siglip_l_cls": l2_norm(np.load(afr_dir / "siglip_large_cls.npy")[ia]),
        "dinov2_l_cls": l2_norm(np.load(afr_dir / "dinov2_large_cls.npy")[ia]),
        "vit_l_cls": l2_norm(np.load(afr_dir / "vit_large_cls.npy")[ia]),
        "siglip_b_cls": l2_norm(np.load(bmk_dir / "siglip_cls.npy")[ib]),
        "dinov2_b_cls": l2_norm(np.load(bmk_dir / "dinov2_cls.npy")[ib]),
        "vit_b_cls": l2_norm(np.load(bmk_dir / "vit_cls.npy")[ib]),
        "color_32": np.asarray(np.load(afr_dir / "color_features_32d.npy")[ia], dtype=np.float32),
    }
    raw_c = bmk_dir / "color_features_32d_raw.npy"
    if raw_c.exists():
        views["color_raw"] = np.asarray(np.load(raw_c)[ib], dtype=np.float32)

    for tag, fname in [("siglip_l", "siglip_large_patches.npy"), ("dinov2_l", "dinov2_large_patches.npy"), ("vit_l", "vit_large_patches.npy")]:
        p_path = afr_dir / fname
        if p_path.exists():
            pm, ps = pool_patch_mmap(p_path, ia)
            views[f"{tag}_pmean"], views[f"{tag}_pstd"] = pm, ps

    q_path = bmk_dir / "qwen25vl_pre_merger_224.pt"
    if q_path.exists():
        try:
            q_obj = torch.load(q_path, map_location="cpu", weights_only=False)
        except TypeError:
            q_obj = torch.load(q_path, map_location="cpu")
        q_ten = None
        if isinstance(q_obj, torch.Tensor):
            q_ten = q_obj
        elif isinstance(q_obj, dict):
            for k in ("features", "embeddings", "patches", "x", "visual"):
                if k in q_obj and isinstance(q_obj[k], torch.Tensor):
                    q_ten = q_obj[k]
                    break
            if q_ten is None and len(q_obj) >= len(all_images):
                first_val = next(iter(q_obj.values()))
                if isinstance(first_val, torch.Tensor):
                    q_means, q_stds = [], []
                    for im in all_images:
                        t = q_obj[im].float()
                        if t.ndim == 2:
                            q_means.append(t.mean(0).numpy())
                            q_stds.append(t.std(0).numpy())
                        else:
                            q_means.append(t.reshape(-1).numpy())
                            q_stds.append(np.zeros_like(q_means[-1]))
                    views["qwen_mean"] = l2_norm(np.stack(q_means))
                    views["qwen_std"] = l2_norm(np.stack(q_stds))
        if q_ten is not None:
            n_q = q_ten.shape[0]
            if q_ten.ndim == 3:
                d_q = q_ten.shape[2]
                qm = np.empty((n_q, d_q), dtype=np.float32)
                qs = np.empty((n_q, d_q), dtype=np.float32)
                for s in range(0, n_q, 128):
                    e = min(n_q, s + 128)
                    b = q_ten[s:e].float().numpy()
                    qm[s:e], qs[s:e] = b.mean(axis=1), b.std(axis=1)
                views["qwen_mean"], views["qwen_std"] = l2_norm(qm[ib]), l2_norm(qs[ib])
            elif q_ten.ndim == 2:
                views["qwen_mean"] = l2_norm(q_ten.float().numpy()[ib])
        del q_obj
    np.savez_compressed(vcache, images=np.array(all_images), **views)
    views["clip_b"] = clip_emb
    views["clip_zs"] = clip_zs
    return views


def verify_official_baseline(train_shares_5, val_shares, all_images, img2id, languages, clip_emb):
    print("\n=== STEP 1: Official README Baseline & Metric Verification on Dev/Val ===")
    lang2id = {l: i for i, l in enumerate(languages)}
    n_lang = len(languages)

    def mk_feat(df_part, use_img=True, use_inter=True):
        im_idx = [img2id[im] for im in df_part["image"]]
        img = clip_emb[im_idx]
        oh = np.zeros((len(df_part), n_lang), dtype=np.float32)
        for r, l in enumerate(df_part["language"]):
            if l in lang2id:
                oh[r, lang2id[l]] = 1.0
        blocks = []
        if use_img:
            blocks.append(img)
        blocks.append(oh)
        if use_img and use_inter:
            blocks.append((oh[:, :, None] * img[:, None, :]).reshape(len(df_part), -1))
        return np.hstack(blocks)

    y_bin = np.r_[np.ones(len(train_shares_5)), np.zeros(len(train_shares_5))]
    sw = np.r_[train_shares_5["k"].values, (train_shares_5["n"] - train_shares_5["k"]).values]

    p_const = np.full(len(val_shares), 0.5)
    prior_map = train_shares_5.groupby("language").apply(lambda g: g["k"].sum() / g["n"].sum()).to_dict()
    global_p = train_shares_5["k"].sum() / train_shares_5["n"].sum()
    p_prior = np.array([prior_map.get(l, global_p) for l in val_shares["language"]])

    X_tr_no = mk_feat(train_shares_5, use_img=True, use_inter=False)
    lr_no = LogisticRegression(C=0.3, max_iter=3000).fit(np.vstack([X_tr_no, X_tr_no]), y_bin, sample_weight=sw)
    p_no_inter = lr_no.predict_proba(mk_feat(val_shares, use_img=True, use_inter=False))[:, 1]

    X_tr_full = mk_feat(train_shares_5, use_img=True, use_inter=True)
    lr_full = LogisticRegression(C=0.3, max_iter=3000).fit(np.vstack([X_tr_full, X_tr_full]), y_bin, sample_weight=sw)
    p_full = lr_full.predict_proba(mk_feat(val_shares, use_img=True, use_inter=True))[:, 1]

    systems = [
        ("Predict 0.5 everywhere", p_const, 0.000, 1.000),
        ("Target-language prior alone", p_prior, 0.364, 0.868),
        ("CLIP same weights per language", p_no_inter, 0.370, 0.766),
        ("CLIP language-specific (Baseline)", p_full, 0.448, 0.750),
    ]
    for name, pr, ref_c, ref_ll in systems:
        m = evaluate_predictions(val_shares, pr, return_all=True)
        print(
            f"  {name:<34} | mean_r={m['contrast_mean_r']:.4f} wt_r={m['contrast_wt_r']:.4f} "
            f"pool_r={m['contrast_pool_r']:.4f} (ref {ref_c:.3f}) | "
            f"LL_w={m['ll_w_bits']:.4f} LL_u={m['ll_u_bits']:.4f} (ref {ref_ll:.3f})"
        )
    return p_full


def build_oof_painting_semantics(train_df, all_images, img2id, X_vis_full, styles_oh, folds_by_img):
    """Strictly leak-free 5-fold OOF 10-emotion & genre visual predictors on train paintings."""
    n_imgs = len(all_images)
    emo_col_map = {e: i for i, e in enumerate(EMOTIONS_10)}
    emo_counts = np.zeros((n_imgs, 10), dtype=np.float32)
    for im, emo, cnt in train_df.groupby(["image_name", "emotion"]).size().reset_index(name="c").values:
        if im in img2id and emo in emo_col_map:
            emo_counts[img2id[im], emo_col_map[emo]] += float(cnt)

    genres = sorted(train_df["genre"].dropna().astype(str).unique())
    g2id = {g: i for i, g in enumerate(genres)}
    img_genre = np.full(n_imgs, -1, dtype=np.int64)
    for im, g in train_df.groupby("image_name")["genre"].first().items():
        if im in img2id and str(g) in g2id:
            img_genre[img2id[im]] = g2id[str(g)]

    X_base = np.hstack([X_vis_full, styles_oh * 0.5]).astype(np.float32)
    oof_emo10 = np.zeros((n_imgs, 10), dtype=np.float32)
    test_emo10 = np.zeros((n_imgs, 10), dtype=np.float32)
    oof_genre = np.zeros((n_imgs, len(genres)), dtype=np.float32)
    test_genre = np.zeros((n_imgs, len(genres)), dtype=np.float32)

    train_img_ids = np.where(emo_counts.sum(axis=1) > 0)[0]
    n_splits = int(folds_by_img[train_img_ids].max()) + 1

    for f in range(n_splits):
        tr_i = train_img_ids[folds_by_img[train_img_ids] != f]
        va_i = train_img_ids[folds_by_img[train_img_ids] == f]

        tot_tr = emo_counts[tr_i].sum(axis=1, keepdims=True)
        y_emo_tr = (emo_counts[tr_i] + 0.5) / (tot_tr + 5.0)
        log_y_tr = np.log(y_emo_tr) - np.log(y_emo_tr).mean(axis=1, keepdims=True)

        reg_e = Ridge(alpha=25.0).fit(X_base[tr_i], log_y_tr, sample_weight=np.sqrt(tot_tr.ravel()))
        pred_va = reg_e.predict(X_base[va_i])
        pred_va = np.exp(pred_va - pred_va.max(axis=1, keepdims=True))
        oof_emo10[va_i] = pred_va / pred_va.sum(axis=1, keepdims=True)

        pred_all = reg_e.predict(X_base)
        pred_all = np.exp(pred_all - pred_all.max(axis=1, keepdims=True))
        test_emo10 += (pred_all / pred_all.sum(axis=1, keepdims=True)) / n_splits

        tr_g = tr_i[img_genre[tr_i] >= 0]
        y_g_oh = np.eye(len(genres), dtype=np.float32)[img_genre[tr_g]]
        reg_g = Ridge(alpha=20.0).fit(X_base[tr_g], y_g_oh)
        pg_va = np.clip(reg_g.predict(X_base[va_i]), 1e-4, None)
        oof_genre[va_i] = pg_va / pg_va.sum(axis=1, keepdims=True)
        pg_all = np.clip(reg_g.predict(X_base), 1e-4, None)
        test_genre += (pg_all / pg_all.sum(axis=1, keepdims=True)) / n_splits

    emo_final = test_emo10.copy()
    emo_final[train_img_ids] = oof_emo10[train_img_ids]
    genre_final = test_genre.copy()
    genre_final[train_img_ids] = oof_genre[train_img_ids]
    return emo_final, genre_final


def fit_convex_cultural_lbfgs(
    img_idx, lang_idx, grp_idx, k_vec, n_vec,
    X_univ, X_grp, X_sem, X_vis, n_langs, n_grps,
    reg_univ=12.0, reg_grp=18.0, reg_sem=10.0, reg_vis=35.0, reg_b=0.05, device="cpu"
):
    """Exact float64 convex Binomial BCE solver with decoupled hierarchical L2 regularization."""
    t_img = torch.as_tensor(img_idx, dtype=torch.long, device=device)
    t_lng = torch.as_tensor(lang_idx, dtype=torch.long, device=device)
    t_grp = torch.as_tensor(grp_idx, dtype=torch.long, device=device)
    t_k = torch.as_tensor(k_vec, dtype=torch.float64, device=device)
    t_n = torch.as_tensor(n_vec, dtype=torch.float64, device=device)

    U = torch.as_tensor(X_univ, dtype=torch.float64, device=device)
    G = torch.as_tensor(X_grp, dtype=torch.float64, device=device)
    S = torch.as_tensor(X_sem, dtype=torch.float64, device=device)
    V = torch.as_tensor(X_vis, dtype=torch.float64, device=device)

    w_u = nn.Parameter(torch.zeros(U.shape[1], dtype=torch.float64, device=device))
    W_g = nn.Parameter(torch.zeros(n_grps, G.shape[1], dtype=torch.float64, device=device))
    W_s = nn.Parameter(torch.zeros(n_langs, S.shape[1], dtype=torch.float64, device=device))
    W_v = nn.Parameter(torch.zeros(n_langs, V.shape[1], dtype=torch.float64, device=device))
    b_l = nn.Parameter(torch.zeros(n_langs, dtype=torch.float64, device=device))
    b_0 = nn.Parameter(torch.zeros(1, dtype=torch.float64, device=device))

    U_i, G_i, S_i, V_i = U[t_img], G[t_img], S[t_img], V[t_img]
    params = [w_u, W_g, W_s, W_v, b_l, b_0]
    optimizer = torch.optim.LBFGS(params, lr=1.0, max_iter=90, line_search_fn="strong_wolfe", tolerance_grad=1e-7)

    def closure():
        optimizer.zero_grad()
        eta = (
            b_0 + b_l[t_lng] + (U_i @ w_u)
            + (W_g[t_grp] * G_i).sum(dim=1)
            + (W_s[t_lng] * S_i).sum(dim=1)
            + (W_v[t_lng] * V_i).sum(dim=1)
        )
        nll = torch.sum(t_n * F.softplus(eta) - t_k * eta)
        pen = 0.5 * (
            reg_univ * w_u.pow(2).sum() + reg_grp * W_g.pow(2).sum()
            + reg_sem * W_s.pow(2).sum() + reg_vis * W_v.pow(2).sum()
            + reg_b * b_l.pow(2).sum()
        )
        loss = (nll + pen) / t_n.sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        univ_all = (b_0 + U @ w_u)[:, None]
        grp_all = G @ W_g.T
        grp_of_lang = torch.zeros(n_langs, dtype=torch.long, device=device)
        for l_id, g_id in zip(lang_idx, grp_idx):
            grp_of_lang[l_id] = g_id
        eta_mat = univ_all + b_l[None, :] + grp_all[:, grp_of_lang] + (S @ W_s.T) + (V @ W_v.T)
        prob_mat = torch.sigmoid(eta_mat).cpu().numpy().astype(np.float32)
    return prob_mat


def fit_multinomial_8emo_lbfgs(
    img_idx, lang_idx, grp_idx, counts_8, lang_to_grp_arr,
    X_univ, X_grp, X_inter, n_langs, n_grps,
    reg_univ=14.0, reg_grp=20.0, reg_lang=32.0, device="cpu"
):
    """8-way Fine-Grained Emotion Softmax Interaction Model marginalizing P(Positive)."""
    t_img = torch.as_tensor(img_idx, dtype=torch.long, device=device)
    t_lng = torch.as_tensor(lang_idx, dtype=torch.long, device=device)
    t_grp = torch.as_tensor(grp_idx, dtype=torch.long, device=device)
    t_cnt = torch.as_tensor(counts_8, dtype=torch.float64, device=device)
    tot = t_cnt.sum()

    U = torch.as_tensor(X_univ, dtype=torch.float64, device=device)
    G = torch.as_tensor(X_grp, dtype=torch.float64, device=device)
    Z = torch.as_tensor(X_inter, dtype=torch.float64, device=device)

    W_u = nn.Parameter(torch.zeros(U.shape[1], 8, dtype=torch.float64, device=device))
    W_g = nn.Parameter(torch.zeros(n_grps, G.shape[1], 8, dtype=torch.float64, device=device))
    W_l = nn.Parameter(torch.zeros(n_langs, Z.shape[1], 8, dtype=torch.float64, device=device))
    b_l = nn.Parameter(torch.zeros(n_langs, 8, dtype=torch.float64, device=device))

    U_i, G_i, Z_i = U[t_img], G[t_img], Z[t_img]
    params = [W_u, W_g, W_l, b_l]
    optimizer = torch.optim.LBFGS(params, lr=1.0, max_iter=85, line_search_fn="strong_wolfe", tolerance_grad=1e-7)

    def closure():
        optimizer.zero_grad()
        logits = (
            b_l[t_lng] + (U_i @ W_u)
            + torch.einsum("nd,nde->ne", G_i, W_g[t_grp])
            + torch.einsum("nd,nde->ne", Z_i, W_l[t_lng])
        )
        log_p = F.log_softmax(logits, dim=-1)
        nll = -torch.sum(t_cnt * log_p)
        pen = 0.5 * (
            reg_univ * W_u.pow(2).sum() + reg_grp * W_g.pow(2).sum()
            + reg_lang * W_l.pow(2).sum() + 0.05 * b_l.pow(2).sum()
        )
        loss = (nll + pen) / tot
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        u_part = (U @ W_u)[:, None, :]
        g_map = torch.as_tensor(lang_to_grp_arr, dtype=torch.long, device=device)
        g_part = torch.einsum("id,lde->ile", G, W_g[g_map])
        l_part = torch.einsum("id,lde->ile", Z, W_l)
        logits_all = u_part + g_part + l_part + b_l[None, :, :]
        probs_8 = torch.softmax(logits_all, dim=-1)
        p_pos = probs_8[:, :, :4].sum(dim=-1).cpu().numpy().astype(np.float32)
    return p_pos


class ContrastFiLMNet(nn.Module):
    def __init__(self, d_vis, d_sem, n_langs, n_grps, lang_to_grp, rank=96):
        super().__init__()
        self.register_buffer("lang_to_grp", torch.as_tensor(lang_to_grp, dtype=torch.long))
        self.univ_net = nn.Sequential(
            nn.LayerNorm(d_vis), nn.Dropout(0.30), nn.Linear(d_vis, 256),
            nn.SiLU(), nn.Dropout(0.25), nn.Linear(256, 9),
        )
        self.cult_proj = nn.Sequential(
            nn.LayerNorm(d_vis), nn.Dropout(0.35), nn.Linear(d_vis, 256),
            nn.SiLU(), nn.Dropout(0.25), nn.Linear(256, rank), nn.LayerNorm(rank),
        )
        self.sem_norm = nn.LayerNorm(d_sem)
        self.lang_emb = nn.Embedding(n_langs, rank)
        self.grp_emb = nn.Embedding(n_grps, rank)
        self.lang_film = nn.Embedding(n_langs, rank)
        self.sem_w = nn.Embedding(n_langs, d_sem)
        self.grp_sem_w = nn.Embedding(n_grps, d_sem)
        self.lang_b = nn.Parameter(torch.zeros(n_langs))
        nn.init.normal_(self.lang_emb.weight, std=0.03)
        nn.init.normal_(self.grp_emb.weight, std=0.03)
        nn.init.zeros_(self.lang_film.weight)
        nn.init.normal_(self.sem_w.weight, std=0.02)
        nn.init.normal_(self.grp_sem_w.weight, std=0.02)

    def forward_all_langs(self, x_vis, x_sem):
        u_out = self.univ_net(x_vis)
        u_bin, u_emo8 = u_out[:, :1], u_out[:, 1:]
        v = self.cult_proj(x_vis)
        s = self.sem_norm(x_sem)
        e_l = self.lang_emb.weight + self.grp_emb.weight[self.lang_to_grp]
        gate = 1.0 + 0.3 * torch.tanh(self.lang_film.weight)
        bilin = (v @ (e_l * gate).T) / np.sqrt(v.shape[1])
        sem_term = s @ (self.sem_w.weight + self.grp_sem_w.weight[self.lang_to_grp]).T
        eta = u_bin + self.lang_b[None, :] + bilin + sem_term
        return eta, u_emo8


def train_contrast_film_net(
    train_img_ids, K_mat, N_mat, E8_img, X_vis, X_sem, lang_to_grp, device, seeds=(42, 102, 202)
):
    n_langs = len(lang_to_grp)
    n_grps = int(max(lang_to_grp)) + 1
    X_v_t = torch.as_tensor(X_vis, dtype=torch.float32, device=device)
    X_s_t = torch.as_tensor(X_sem, dtype=torch.float32, device=device)
    K_t = torch.as_tensor(K_mat[train_img_ids], dtype=torch.float32, device=device)
    N_t = torch.as_tensor(N_mat[train_img_ids], dtype=torch.float32, device=device)
    E8_t = torch.as_tensor(E8_img[train_img_ids], dtype=torch.float32, device=device)
    Y_t = K_t / torch.clamp(N_t, min=1.0)
    M_c = (N_t >= 4.0).float()

    preds_acc = np.zeros((len(X_vis), n_langs), dtype=np.float32)
    n_tr = len(train_img_ids)
    tr_idx_ten = torch.as_tensor(train_img_ids, dtype=torch.long, device=device)

    for sd in seeds:
        set_seed(sd)
        net = ContrastFiLMNet(X_vis.shape[1], X_sem.shape[1], n_langs, n_grps, lang_to_grp, rank=96).to(device)
        opt_nn = torch.optim.AdamW(net.parameters(), lr=1.8e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_nn, T_max=28, eta_min=5e-5)

        for _ in range(28):
            net.train()
            perm = torch.randperm(n_tr, device=device)
            for s in range(0, n_tr, 64):
                b = perm[s:s + 64]
                im_b = tr_idx_ten[b]
                eta, u_emo8 = net.forward_all_langs(X_v_t[im_b], X_s_t[im_b])
                nb, kb, yb, mb = N_t[b], K_t[b], Y_t[b], M_c[b]
                bce = torch.sum(nb * F.softplus(eta) - kb * eta) / torch.clamp(nb.sum(), min=1.0)

                eb = E8_t[b]
                emo_loss = -torch.sum(eb * F.log_softmax(u_emo8, dim=-1)) / torch.clamp(eb.sum(), min=1.0)

                prob = torch.sigmoid(eta)
                cnt_l = mb.sum(dim=1, keepdim=True)
                valid_row = cnt_l.squeeze(1) >= 3.0
                if valid_row.any():
                    m_sub = mb[valid_row]
                    c_sub = cnt_l[valid_row]
                    p_sub, y_sub = prob[valid_row], yb[valid_row]
                    pm = (p_sub * m_sub).sum(1, keepdim=True) / c_sub
                    ym = (y_sub * m_sub).sum(1, keepdim=True) / c_sub
                    dp, dy = (p_sub - pm) * m_sub, (y_sub - ym) * m_sub
                    cov = (dp * dy).sum(1)
                    denom = torch.sqrt((dp.pow(2).sum(1) + 1e-6) * (dy.pow(2).sum(1) + 1e-6))
                    c_loss = (1.0 - cov / denom).mean()
                else:
                    c_loss = 0.0

                loss = bce + 0.12 * emo_loss + 0.15 * c_loss
                opt_nn.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt_nn.step()
            sched.step()

        net.eval()
        with torch.no_grad():
            eta_all, _ = net.forward_all_langs(X_v_t, X_s_t)
            preds_acc += torch.sigmoid(eta_all).cpu().numpy() / len(seeds)
    return preds_acc


def fit_predict_cultural_gbdt(
    tr_img_ids, K_mat, N_mat, views_list, X_tab_img, style_ids, artist_ids, lang_to_grp
):
    """GBDT (LightGBM + HistGBR) on multi-backbone cultural prototypes, color, emotion & EB priors."""
    n_imgs, n_langs = X_tab_img.shape[0], len(lang_to_grp)
    tot_k_i = K_mat[tr_img_ids].sum(axis=1)
    tot_n_i = N_mat[tr_img_ids].sum(axis=1)
    g_mean = float(tot_k_i.sum() / np.maximum(tot_n_i.sum(), 1.0))

    lang_k = K_mat[tr_img_ids].sum(axis=0)
    lang_n = N_mat[tr_img_ids].sum(axis=0)
    lang_prior = (lang_k + 20.0 * g_mean) / (lang_n + 20.0)

    # Artist & Style Empirical Bayes priors strictly from tr_img_ids
    n_styles = int(style_ids.max()) + 1
    n_artists = int(artist_ids.max()) + 1
    st_k = np.zeros((n_styles, n_langs), dtype=np.float32)
    st_n = np.zeros((n_styles, n_langs), dtype=np.float32)
    ar_k = np.zeros(n_artists, dtype=np.float32)
    ar_n = np.zeros(n_artists, dtype=np.float32)
    for ii in tr_img_ids:
        st_k[style_ids[ii]] += K_mat[ii]
        st_n[style_ids[ii]] += N_mat[ii]
        ar_k[artist_ids[ii]] += K_mat[ii].sum()
        ar_n[artist_ids[ii]] += N_mat[ii].sum()
    style_lang_eb = (st_k + 25.0 * lang_prior[None, :]) / (st_n + 25.0)
    artist_univ_eb = (ar_k + 30.0 * g_mean) / (ar_n + 30.0)

    # Per-backbone language prototype directions & pure cultural contrast directions
    proto_full, proto_diff = [], []
    p_base_tr = (tot_k_i + 10.0 * g_mean) / (tot_n_i + 10.0)
    for V in views_list:
        V_tr = V[tr_img_ids]
        D_l = np.zeros((n_langs, V.shape[1]), dtype=np.float32)
        for l in range(n_langs):
            w_l = N_mat[tr_img_ids, l]
            mask = w_l > 0
            if mask.sum() > 5:
                res = (K_mat[tr_img_ids[mask], l] / w_l[mask]) - (0.5 * p_base_tr[mask] + 0.5 * lang_prior[l])
                wt = np.sqrt(w_l[mask])
                D_l[l] = (wt * res) @ V_tr[mask] / (np.sum(wt) + 20.0)
        D_mean = D_l.mean(axis=0, keepdims=True)
        D_tilde = l2_norm(D_l - D_mean)
        D_norm = l2_norm(D_l)
        proto_full.append(V @ D_norm.T)
        proto_diff.append(V @ D_tilde.T)

    # Assemble training rows where N_mat[i, l] >= 1
    tr_ii, tr_ll = np.where(N_mat[tr_img_ids] >= 1.0)
    tr_global_i = tr_img_ids[tr_ii]

    def build_pair_features(g_i, l_i):
        cols = [
            l_i.astype(np.float32)[:, None],
            lang_to_grp[l_i].astype(np.float32)[:, None],
            style_ids[g_i].astype(np.float32)[:, None],
            logit_fn(lang_prior[l_i])[:, None],
            logit_fn(style_lang_eb[style_ids[g_i], l_i])[:, None],
            logit_fn(artist_univ_eb[artist_ids[g_i]])[:, None],
            X_tab_img[g_i],
        ]
        for pf, pd_m in zip(proto_full, proto_diff):
            cols.append(pf[g_i, l_i][:, None])
            cols.append(pd_m[g_i, l_i][:, None])
        return np.hstack(cols).astype(np.float32)

    X_tr = build_pair_features(tr_global_i, tr_ll)
    k_tr = K_mat[tr_global_i, tr_ll]
    n_tr = N_mat[tr_global_i, tr_ll]
    # Smoothed empirical logit target for stable GBDT regression with sample_weight=n_tr
    p_prior_pair = 0.5 * style_lang_eb[style_ids[tr_global_i], tr_ll] + 0.5 * artist_univ_eb[artist_ids[tr_global_i]]
    y_smooth = (k_tr + 1.5 * p_prior_pair) / (n_tr + 1.5)
    y_logit = logit_fn(y_smooth, eps=1e-3)

    grid_i = np.repeat(np.arange(n_imgs), n_langs)
    grid_l = np.tile(np.arange(n_langs), n_imgs)
    X_all = build_pair_features(grid_i, grid_l)

    preds_logit = np.zeros(len(X_all), dtype=np.float64)
    n_models = 0

    hgb = HistGradientBoostingRegressor(
        max_iter=260, learning_rate=0.035, max_leaf_nodes=31, min_samples_leaf=35,
        l2_regularization=8.0, categorical_features=[0, 1, 2], random_state=42
    )
    hgb.fit(X_tr, y_logit, sample_weight=n_tr)
    preds_logit += hgb.predict(X_all)
    n_models += 1

    try:
        import lightgbm as lgb
        lgbm = lgb.LGBMRegressor(
            n_estimators=320, learning_rate=0.03, num_leaves=31, min_child_samples=35,
            subsample_for_bin=50000, colsample_bytree=0.75, subsample=0.85, subsample_freq=1,
            reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1, n_jobs=-1
        )
        lgbm.fit(X_tr, y_logit, sample_weight=n_tr, categorical_feature=[0, 1, 2])
        preds_logit += lgbm.predict(X_all)
        n_models += 1
    except ImportError:
        pass

    return sigmoid_fn((preds_logit / n_models).reshape(n_imgs, n_langs)).astype(np.float32)


def fit_predict_kernel_cf(tr_img_ids, K_mat, N_mat, X_sim_fused, base_prob_mat):
    """Multi-scale Cosine Kernel + 28x28 Cross-Language Covariance Residual Transfer."""
    n_langs = K_mat.shape[1]
    base_tr = np.clip(base_prob_mat[tr_img_ids], 1e-4, 1.0 - 1e-4)
    base_logit_all = logit_fn(base_prob_mat, eps=1e-4)
    base_logit_tr = base_logit_all[tr_img_ids]

    n_tr = N_mat[tr_img_ids]
    k_tr = K_mat[tr_img_ids]
    # First-order Fisher score step on logit residuals shrunk by reliability n / (n + 10)
    p_obs = np.where(n_tr > 0, k_tr / np.maximum(n_tr, 1.0), base_tr)
    res_logit = ((p_obs - base_tr) / np.maximum(base_tr * (1.0 - base_tr), 0.08)) * (n_tr / (n_tr + 12.0))

    # Estimate cross-language residual correlation matrix (28 x 28) on train
    res_centered = res_logit - res_logit.mean(axis=0, keepdims=True)
    cov = res_centered.T @ res_centered
    diag = np.sqrt(np.maximum(np.diag(cov), 1e-8))
    corr_L = cov / (diag[:, None] * diag[None, :])
    W_L = 0.70 * np.eye(n_langs) + 0.30 * np.clip(corr_L, 0.0, 1.0) / np.sum(np.clip(corr_L, 0.0, 1.0), axis=1, keepdims=True)
    res_smoothed = res_logit @ W_L.T

    Z = l2_norm(X_sim_fused)
    sim = Z @ Z[tr_img_ids].T  # (N_all, N_tr)
    # Mask self-similarity if needed (only matters if evaluated in-sample; OOF uses va_img_ids != tr_img_ids)
    w1 = np.exp(12.0 * (sim - sim.max(axis=1, keepdims=True)))
    w1 /= w1.sum(axis=1, keepdims=True)
    w2 = np.exp(24.0 * (sim - sim.max(axis=1, keepdims=True)))
    w2 /= w2.sum(axis=1, keepdims=True)
    knn_delta = 0.5 * (w1 @ res_smoothed) + 0.5 * (w2 @ res_smoothed)
    return sigmoid_fn(base_logit_all + 0.45 * knn_delta).astype(np.float32)


def fit_orthogonal_meta_ensemble(oof_mats, eval_shares, img2id, lang2id):
    """Decoupled Orthogonal Mean + Within-Painting Cultural Contrast Logit Meta-Learner."""
    m_names = list(oof_mats.keys())
    M = len(m_names)
    p_idx = np.array([img2id[im] for im in eval_shares["image"]], dtype=np.int64)
    l_idx = np.array([lang2id[l] for l in eval_shares["language"]], dtype=np.int64)
    k_ev = eval_shares["k"].to_numpy(dtype=np.float64)
    n_ev = eval_shares["n"].to_numpy(dtype=np.float64)

    means_ev, diffs_ev = [], []
    for name in m_names:
        eta = logit_fn(oof_mats[name], eps=1e-5).astype(np.float64)
        mu = eta.mean(axis=1, keepdims=True)
        df = eta - mu
        means_ev.append(mu[p_idx, 0])
        diffs_ev.append(df[p_idx, l_idx])
    M_mean = np.stack(means_ev, axis=1)
    M_diff = np.stack(diffs_ev, axis=1)

    # Optimize weights w_mean, w_diff, intercept c0 via Binomial Log-Loss + small L2 towards uniform
    x0 = np.r_[np.full(M, 1.0 / M), np.full(M, 1.0 / M), 0.0]
    bounds = [(0.0, 1.5)] * M + [(0.0, 1.8)] * M + [(-0.5, 0.5)]

    def obj(theta):
        wm, wd, c0 = theta[:M], theta[M:2 * M], theta[2 * M]
        eta = c0 + M_mean @ wm + M_diff @ wd
        # Numerically stable softplus
        sp = np.logaddexp(0.0, eta)
        nll = np.sum(n_ev * sp - k_ev * eta) / np.sum(n_ev)
        reg = 0.002 * (np.sum((wm - 1.0 / M) ** 2) + np.sum((wd - 1.0 / M) ** 2))
        return nll + reg

    res = opt.minimize(obj, x0, method="L-BFGS-B", bounds=bounds)
    wm, wd, c0 = res.x[:M], res.x[M:2 * M], float(res.x[2 * M])

    # Fine-tune contrast scale alpha_c on OOF to check Pareto improvement on Contrast & LogLoss
    base_mean = M_mean @ wm + c0
    base_diff = M_diff @ wd
    best_alpha, best_score = 1.0, -1e9
    base_c, base_ll = evaluate_predictions(eval_shares, sigmoid_fn(base_mean + base_diff))
    for alpha in np.linspace(0.92, 1.18, 27):
        pr = sigmoid_fn(base_mean + alpha * base_diff)
        c_val, ll_val = evaluate_predictions(eval_shares, pr)
        # Accept alpha if it improves Contrast while keeping LogLoss <= base_ll + 0.0008
        score = c_val - 0.5 * max(0.0, ll_val - base_ll)
        if ll_val <= base_ll + 0.0008 and score > best_score:
            best_score, best_alpha = score, float(alpha)

    return wm, wd * best_alpha, c0


def apply_orthogonal_ensemble(mats_dict, wm, wd, c0):
    eta_tot = np.full_like(next(iter(mats_dict.values())), c0, dtype=np.float64)
    for idx, name in enumerate(mats_dict.keys()):
        eta = logit_fn(mats_dict[name], eps=1e-5).astype(np.float64)
        mu = eta.mean(axis=1, keepdims=True)
        eta_tot += wm[idx] * mu + wd[idx] * (eta - mu)
    return sigmoid_fn(eta_tot).astype(np.float32)


def main():
    t0 = time.time()
    set_seed(42)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Init] Device={device} | Root={ROOT}")

    readme_p = ROOT / "phase_inputs" / "README.md"
    if readme_p.exists():
        print("--- phase_inputs/README.md ---")
        print(readme_p.read_text(encoding="utf-8").strip())
        print("------------------------------")

    df = pd.read_csv(ROOT / "annotations" / "artelingo28_train_val.csv")
    df["language"] = df["language"].astype(str).str.strip().replace(LANG_FIX)
    df["image_name"] = df["image_name"].astype(str).str.strip()
    df["painting"] = df["painting"].astype(str).str.strip()
    df["emotion"] = df["emotion"].astype(str).str.strip().str.lower()
    df["split"] = df["split"].astype(str).str.strip()

    dev_test = pd.read_csv(ROOT / "phase_inputs" / "dev" / "st3_test.csv")
    dev_test["language"] = dev_test["language"].astype(str).str.strip().replace(LANG_FIX)
    dev_test["image"] = dev_test["image"].astype(str).str.strip()
    dev_test["painting"] = dev_test["painting"].astype(str).str.strip()

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    assert set(train_df["painting"]).isdisjoint(set(val_df["painting"])), "Train/Val painting leak!"
    assert set(train_df["painting"]).isdisjoint(set(dev_test["painting"])), "Train/DevTest painting leak!"

    all_images = sorted(set(df["image_name"]) | set(dev_test["image"]))
    img2id = {im: i for i, im in enumerate(all_images)}
    n_imgs = len(all_images)

    languages = sorted(set(train_df["language"]) | set(dev_test["language"]))
    lang2id = {l: i for i, l in enumerate(languages)}
    n_langs = len(languages)
    grp_names = sorted(set(MACRO_GROUPS.get(l, "Other") for l in languages))
    grp2id = {g: i for i, g in enumerate(grp_names)}
    lang_to_grp = np.array([grp2id[MACRO_GROUPS.get(l, "Other")] for l in languages], dtype=np.int64)
    n_grps = len(grp_names)

    def make_shares(sub_df, min_n=5):
        b = sub_df[sub_df["emotion"].isin(POS_SET | NEG_SET)].copy()
        b["pos"] = b["emotion"].isin(POS_SET).astype(int)
        sh = b.groupby(["painting", "image_name", "language"], as_index=False)["pos"].agg(k="sum", n="size")
        sh = sh.rename(columns={"image_name": "image"})
        return sh[sh["n"] >= min_n].reset_index(drop=True)

    train_shares_5 = make_shares(train_df, min_n=5)
    train_shares_1 = make_shares(train_df, min_n=1)
    val_shares_all = make_shares(val_df, min_n=5)
    val_dev_matched = dev_test[["painting", "language", "image"]].merge(
        val_shares_all[["painting", "language", "k", "n"]], on=["painting", "language"], how="inner"
    )
    eval_val = val_dev_matched if len(val_dev_matched) == len(dev_test) else val_shares_all
    print(
        f"[Data] Images={n_imgs} | Langs={n_langs} | Train(n>=5)={len(train_shares_5):,} | "
        f"Train(n>=1)={len(train_shares_1):,} | DevTest={len(dev_test):,} | MatchedVal={len(val_dev_matched):,}"
    )

    views = load_all_visual_views(all_images, device)
    verify_official_baseline(train_shares_5, eval_val, all_images, img2id, languages, views["clip_b"])

    # Build style & artist features from image/painting path (100% available at test time)
    img_to_painting = {}
    for p, im in zip(df["painting"], df["image_name"]):
        img_to_painting[im] = p
    for p, im in zip(dev_test["painting"], dev_test["image"]):
        img_to_painting[im] = p

    styles_raw = [im.split("/")[0] if "/" in im else "Unknown" for im in all_images]
    uniq_styles = sorted(set(styles_raw))
    st2id = {s: i for i, s in enumerate(uniq_styles)}
    style_ids = np.array([st2id[s] for s in styles_raw], dtype=np.int64)
    styles_oh = np.eye(len(uniq_styles), dtype=np.float32)[style_ids]

    artists_raw = [img_to_painting.get(im, im).split("_")[0] for im in all_images]
    train_artists = set(p.split("_")[0] for p in train_df["painting"].unique())
    uniq_artists = ["<UNK>"] + sorted(train_artists)
    ar2id = {a: i for i, a in enumerate(uniq_artists)}
    artist_ids = np.array([ar2id.get(a, 0) for a in artists_raw], dtype=np.int64)

    # Full dense multi-backbone visual matrix for universal + SVD subspace
    vis_keys = [
        "siglip_l_cls", "siglip_l_pmean", "siglip_l_pstd",
        "dinov2_l_cls", "dinov2_l_pmean", "dinov2_l_pstd",
        "vit_l_cls", "vit_l_pmean", "vit_l_pstd",
        "qwen_mean", "qwen_std",
        "siglip_b_cls", "dinov2_b_cls", "vit_b_cls", "clip_b",
    ]
    X_vis_blocks = [views[k] for k in vis_keys if k in views]
    X_vis_concat = np.hstack(X_vis_blocks).astype(np.float32)

    color_feat = views["color_32"].copy()
    train_img_ids_all = sorted({img2id[im] for im in train_df["image_name"].unique()})
    c_mu = color_feat[train_img_ids_all].mean(axis=0, keepdims=True)
    c_sd = np.maximum(color_feat[train_img_ids_all].std(axis=0, keepdims=True), 1e-5)
    color_std = np.clip((color_feat - c_mu) / c_sd, -4.0, 4.0) * 0.25

    zs_feat = views["clip_zs"].copy()
    z_mu = zs_feat[train_img_ids_all].mean(axis=0, keepdims=True)
    z_sd = np.maximum(zs_feat[train_img_ids_all].std(axis=0, keepdims=True), 1e-5)
    zs_std = np.clip((zs_feat - z_mu) / z_sd, -4.0, 4.0) * 0.20

    # Painting-level 5-fold CV strictly inside train
    folds_by_img = np.full(n_imgs, -1, dtype=np.int64)
    gkf = GroupKFold(n_splits=5)
    tr_img_arr = np.array(train_img_ids_all, dtype=np.int64)
    for f, (_, va_pos) in enumerate(gkf.split(tr_img_arr, groups=tr_img_arr)):
        folds_by_img[tr_img_arr[va_pos]] = f

    # Fit SVD strictly on train paintings for compact cultural interaction subspaces
    svd_256 = TruncatedSVD(n_components=256, random_state=42).fit(X_vis_concat[tr_img_arr])
    Z_svd256 = l2_norm(svd_256.transform(X_vis_concat))
    Z_svd64 = l2_norm(Z_svd256[:, :64])

    emo10_oof, genre_oof = build_oof_painting_semantics(
        train_df, all_images, img2id, X_vis_concat, styles_oh, folds_by_img
    )
    emo10_logits = np.log(np.clip(emo10_oof, 1e-4, 1.0)) * 0.25
    ambig_rate = emo10_oof[:, 8:10].sum(axis=1, keepdims=True)

    X_sem = np.hstack([emo10_oof * 1.5, emo10_logits, ambig_rate * 1.5, genre_oof * 1.2, styles_oh * 0.8, color_std, zs_std]).astype(np.float32)
    X_univ = np.hstack([X_vis_concat, X_sem]).astype(np.float32)
    X_grp_sub = np.hstack([Z_svd256[:, :128], X_sem]).astype(np.float32)
    X_vis_inter = np.hstack([
        views["siglip_l_cls"], views["dinov2_l_cls"],
        views.get("qwen_mean", views["vit_l_cls"]), views["clip_b"], Z_svd256
    ]).astype(np.float32)

    # Dense matrices of K, N, and 8-emotion counts on ALL paintings x 28 languages (strictly filled for train)
    K_mat = np.zeros((n_imgs, n_langs), dtype=np.float32)
    N_mat = np.zeros((n_imgs, n_langs), dtype=np.float32)
    for r in train_shares_1.itertuples(index=False):
        ii, ll = img2id[r.image], lang2id[r.language]
        # Discount very low-n (<5) pairs slightly (0.75) while unlocking all human judgments
        w_mult = 1.0 if r.n >= 5 else 0.75
        K_mat[ii, ll] = r.k * w_mult
        N_mat[ii, ll] = r.n * w_mult

    E8_counts_pair = {}
    E8_img = np.zeros((n_imgs, 8), dtype=np.float32)
    emo8_map = {e: i for i, e in enumerate(EMOTIONS_8)}
    tr_bin8 = train_df[train_df["emotion"].isin(POS_SET | NEG_SET)]
    for (im, lg, em), cnt in tr_bin8.groupby(["image_name", "language", "emotion"]).size().items():
        ii, ll, ee = img2id[im], lang2id[lg], emo8_map[em]
        E8_img[ii, ee] += float(cnt)
        if (ii, ll) not in E8_counts_pair:
            E8_counts_pair[(ii, ll)] = np.zeros(8, dtype=np.float32)
        E8_counts_pair[(ii, ll)][ee] += float(cnt)

    pair_keys = sorted(E8_counts_pair.keys())
    e8_i = np.array([k[0] for k in pair_keys], dtype=np.int64)
    e8_l = np.array([k[1] for k in pair_keys], dtype=np.int64)
    e8_g = lang_to_grp[e8_l]
    e8_c = np.stack([E8_counts_pair[k] for k in pair_keys], axis=0)
    # Apply matching 0.75 weight for n<5 pairs in 8-emotion counts
    e8_tot = e8_c.sum(axis=1, keepdims=True)
    e8_c = np.where(e8_tot >= 5.0, e8_c, e8_c * 0.75)

    # View-specific matrices for M2 Specialist Ensemble
    view_specs = [
        ("siglip", np.hstack([views["siglip_l_cls"], views.get("siglip_l_pmean", views["siglip_b_cls"]), views["siglip_b_cls"]])),
        ("dinov2", np.hstack([views["dinov2_l_cls"], views.get("dinov2_l_pmean", views["dinov2_b_cls"]), views["dinov2_b_cls"]])),
        ("qwen_vit", np.hstack([views.get("qwen_mean", views["vit_l_cls"]), views["vit_l_cls"], views["vit_b_cls"], views["clip_b"]])),
    ]

    gbdt_views = [
        views["siglip_l_cls"], views["dinov2_l_cls"], views["vit_l_cls"],
        views.get("qwen_mean", views["siglip_b_cls"]), views["clip_b"],
    ]
    X_tab_img = np.hstack([emo10_oof, ambig_rate, genre_oof, color_std * 4.0, Z_svd64[:, :24]]).astype(np.float32)
    X_nn_vis = np.hstack([
        views["siglip_l_cls"], views["dinov2_l_cls"], views["vit_l_cls"],
        views.get("qwen_mean", views["siglip_b_cls"]), views["siglip_b_cls"], views["dinov2_b_cls"], views["clip_b"]
    ]).astype(np.float32)
    X_sim_fused = np.hstack([
        views["siglip_l_cls"] * 1.2, views["dinov2_l_cls"] * 1.0,
        views.get("qwen_mean", views["vit_l_cls"]) * 0.9, styles_oh * 0.6, color_std * 1.5, emo10_oof * 1.2
    ]).astype(np.float32)

    model_names = ["M1_ConvexMultiBackbone", "M2_ViewSpecialists", "M3_Multinomial8Emo", "M4_ContrastFiLMNet", "M5_CulturalGBDT", "M6_KernelCulturalCF"]
    oof_mats = {m: np.zeros((n_imgs, n_langs), dtype=np.float32) for m in model_names}
    bag_mats = {m: np.zeros((n_imgs, n_langs), dtype=np.float32) for m in model_names}

    print("\n=== STEP 2: 5-Fold Painting-Grouped Cross-Validation (Strictly on Train) ===")
    for fold in range(5):
        f_t0 = time.time()
        tr_imgs = tr_img_arr[folds_by_img[tr_img_arr] != fold]
        va_imgs = tr_img_arr[folds_by_img[tr_img_arr] == fold]
        tr_img_set = set(tr_imgs.tolist())

        # Extract active binary pairs in tr_imgs
        f_ii, f_ll = np.where(N_mat[tr_imgs] > 0)
        p_img = tr_imgs[f_ii]
        p_lng = f_ll
        p_grp = lang_to_grp[p_lng]
        p_k = K_mat[p_img, p_lng]
        p_n = N_mat[p_img, p_lng]

        # M1: Decoupled Convex Multi-Backbone L-BFGS
        m1_p = fit_convex_cultural_lbfgs(
            p_img, p_lng, p_grp, p_k, p_n, X_univ, X_grp_sub, X_sem, X_vis_inter,
            n_langs, n_grps, reg_univ=14.0, reg_grp=18.0, reg_sem=9.0, reg_vis=38.0, device=device
        )

        # M2: Multi-View Specialists (SigLIP, DINOv2, Qwen+ViT+CLIP)
        m2_p = np.zeros_like(m1_p)
        for _, V_sp in view_specs:
            U_sp = np.hstack([V_sp, X_sem])
            m2_p += fit_convex_cultural_lbfgs(
                p_img, p_lng, p_grp, p_k, p_n, U_sp, X_grp_sub, X_sem, V_sp,
                n_langs, n_grps, reg_univ=10.0, reg_grp=18.0, reg_sem=9.0, reg_vis=26.0, device=device
            ) / len(view_specs)

        # M3: 8-Emotion Multinomial Cultural Interaction Model
        mask_e8 = np.array([i in tr_img_set for i in e8_i], dtype=bool)
        m3_p = fit_multinomial_8emo_lbfgs(
            e8_i[mask_e8], e8_l[mask_e8], e8_g[mask_e8], e8_c[mask_e8], lang_to_grp,
            X_univ, X_grp_sub, np.hstack([X_sem, Z_svd256]), n_langs, n_grps,
            reg_univ=16.0, reg_grp=22.0, reg_lang=34.0, device=device
        )

        # M4: Nonlinear Bilinear + FiLM Contrast Neural Network
        m4_p = train_contrast_film_net(
            tr_imgs, K_mat, N_mat, E8_img, X_nn_vis, X_sem, lang_to_grp, device, seeds=(42 + fold, 142 + fold, 242 + fold)
        )

        # M5: Cultural GBDT (LightGBM + HistGBR)
        m5_p = fit_predict_cultural_gbdt(
            tr_imgs, K_mat, N_mat, gbdt_views, X_tab_img, style_ids, artist_ids, lang_to_grp
        )

        # M6: Cross-Cultural Kernel & Language-Covariance Collaborative Transfer
        base_for_cf = 0.5 * m1_p + 0.5 * m3_p
        m6_p = fit_predict_kernel_cf(tr_imgs, K_mat, N_mat, X_sim_fused, base_for_cf)

        fold_preds = {
            "M1_ConvexMultiBackbone": m1_p, "M2_ViewSpecialists": m2_p,
            "M3_Multinomial8Emo": m3_p, "M4_ContrastFiLMNet": m4_p,
            "M5_CulturalGBDT": m5_p, "M6_KernelCulturalCF": m6_p,
        }
        for m_name, mat in fold_preds.items():
            oof_mats[m_name][va_imgs] = mat[va_imgs]
            bag_mats[m_name] += mat / 5.0

        sh_va = train_shares_5[train_shares_5["image"].map(img2id).isin(set(va_imgs.tolist()))]
        va_pi = [img2id[im] for im in sh_va["image"]]
        va_li = [lang2id[l] for l in sh_va["language"]]
        c1, l1 = evaluate_predictions(sh_va, m1_p[va_pi, va_li])
        c4, l4 = evaluate_predictions(sh_va, m4_p[va_pi, va_li])
        print(f"  Fold {fold + 1}/5 ({time.time() - f_t0:.1f}s) | M1 Contrast={c1:.4f} LL={l1:.4f} | M4_NN Contrast={c4:.4f} LL={l4:.4f}")

    # Full-train refit for convex & non-parametric models + blend with 5-fold bagged predictions
    print("\n=== STEP 3: Full-Train Refit + OOF Meta-Ensembling & Validation Benchmark ===")
    all_ii, all_ll = np.where(N_mat[tr_img_arr] > 0)
    fp_img = tr_img_arr[all_ii]
    fp_lng = all_ll
    fp_grp = lang_to_grp[fp_lng]
    fp_k, fp_n = K_mat[fp_img, fp_lng], N_mat[fp_img, fp_lng]

    full_m1 = fit_convex_cultural_lbfgs(
        fp_img, fp_lng, fp_grp, fp_k, fp_n, X_univ, X_grp_sub, X_sem, X_vis_inter,
        n_langs, n_grps, reg_univ=14.0, reg_grp=18.0, reg_sem=9.0, reg_vis=38.0, device=device
    )
    full_m2 = np.zeros_like(full_m1)
    for _, V_sp in view_specs:
        U_sp = np.hstack([V_sp, X_sem])
        full_m2 += fit_convex_cultural_lbfgs(
            fp_img, fp_lng, fp_grp, fp_k, fp_n, U_sp, X_grp_sub, X_sem, V_sp,
            n_langs, n_grps, reg_univ=10.0, reg_grp=18.0, reg_sem=9.0, reg_vis=26.0, device=device
        ) / len(view_specs)
    full_m3 = fit_multinomial_8emo_lbfgs(
        e8_i, e8_l, e8_g, e8_c, lang_to_grp,
        X_univ, X_grp_sub, np.hstack([X_sem, Z_svd256]), n_langs, n_grps,
        reg_univ=16.0, reg_grp=22.0, reg_lang=34.0, device=device
    )
    full_m4 = train_contrast_film_net(
        tr_img_arr, K_mat, N_mat, E8_img, X_nn_vis, X_sem, lang_to_grp, device, seeds=(777, 888, 999)
    )
    full_m6 = fit_predict_kernel_cf(tr_img_arr, K_mat, N_mat, X_sim_fused, 0.5 * full_m1 + 0.5 * full_m3)

    test_mats = {
        "M1_ConvexMultiBackbone": sigmoid_fn(0.5 * logit_fn(bag_mats["M1_ConvexMultiBackbone"]) + 0.5 * logit_fn(full_m1)),
        "M2_ViewSpecialists": sigmoid_fn(0.5 * logit_fn(bag_mats["M2_ViewSpecialists"]) + 0.5 * logit_fn(full_m2)),
        "M3_Multinomial8Emo": sigmoid_fn(0.5 * logit_fn(bag_mats["M3_Multinomial8Emo"]) + 0.5 * logit_fn(full_m3)),
        "M4_ContrastFiLMNet": sigmoid_fn(0.5 * logit_fn(bag_mats["M4_ContrastFiLMNet"]) + 0.5 * logit_fn(full_m4)),
        "M5_CulturalGBDT": bag_mats["M5_CulturalGBDT"],
        "M6_KernelCulturalCF": sigmoid_fn(0.5 * logit_fn(bag_mats["M6_KernelCulturalCF"]) + 0.5 * logit_fn(full_m6)),
    }

    # Evaluate individual families on OOF (train n>=5) and Held-Out Val
    tr5_pi = [img2id[im] for im in train_shares_5["image"]]
    tr5_li = [lang2id[l] for l in train_shares_5["language"]]
    val_pi = [img2id[im] for im in eval_val["image"]]
    val_li = [lang2id[l] for l in eval_val["language"]]

    print(f"{'Model Family':<26} | {'OOF Contrast':>12} {'OOF LogLoss':>11} | {'Val Contrast':>12} {'Val LogLoss':>11}")
    print("-" * 80)
    for m_name in model_names:
        oc, oll = evaluate_predictions(train_shares_5, oof_mats[m_name][tr5_pi, tr5_li])
        vc, vll = evaluate_predictions(eval_val, test_mats[m_name][val_pi, val_li])
        print(f"{m_name:<26} | {oc:12.4f} {oll:11.4f} | {vc:12.4f} {vll:11.4f}")

    wm, wd, c0 = fit_orthogonal_meta_ensemble(oof_mats, train_shares_5, img2id, lang2id)
    oof_ens_mat = apply_orthogonal_ensemble(oof_mats, wm, wd, c0)
    test_ens_mat = apply_orthogonal_ensemble(test_mats, wm, wd, c0)

    oc_e, oll_e = evaluate_predictions(train_shares_5, oof_ens_mat[tr5_pi, tr5_li])
    vc_e, vll_e = evaluate_predictions(eval_val, test_ens_mat[val_pi, val_li])
    print("-" * 80)
    print(f"{'GRAND SLAM ENSEMBLE':<26} | {oc_e:12.4f} {oll_e:11.4f} | {vc_e:12.4f} {vll_e:11.4f}")
    print("  Learned Mean Weights    :", {m: round(float(w), 3) for m, w in zip(model_names, wm)})
    print("  Learned Contrast Weights:", {m: round(float(w), 3) for m, w in zip(model_names, wd)})

    # Generate & verify submission files for dev (and test if available cleanly)
    dev_pi = [img2id[im] for im in dev_test["image"]]
    dev_li = [lang2id[l] for l in dev_test["language"]]
    dev_preds = np.clip(test_ens_mat[dev_pi, dev_li], 1e-6, 1.0 - 1e-6)
    assert len(dev_preds) == len(dev_test) and not np.isnan(dev_preds).any(), "Invalid predictions!"

    sub_df = pd.DataFrame({
        "painting": dev_test["painting"],
        "language": dev_test["language"],
        "p_positive": np.round(dev_preds.astype(np.float64), 6),
    })

    dev_out_dir = RES_DIR / "dev"
    dev_out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dev_out_dir / "predictions.csv"
    sub_df.to_csv(csv_path, index=False)

    zip_targets = [
        RES_DIR / "st3_dev_submission.zip",
        ROOT / "baselines" / "st3" / "results" / "st3_dev_submission.zip",
    ]
    for zp in zip_targets:
        zp.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(csv_path, arcname="predictions.csv")

    print(f"\n[Submission] Saved {csv_path} ({len(sub_df):,} rows)")
    print(f"[Submission] Zip ready: {zip_targets[0]} | pred range=[{sub_df['p_positive'].min():.4f}, {sub_df['p_positive'].max():.4f}], mean={sub_df['p_positive'].mean():.4f}")
    print(f"[Done] Total runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
