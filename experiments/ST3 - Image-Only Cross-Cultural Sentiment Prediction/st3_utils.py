#!/usr/bin/env python3
"""Shared Zero-Leakage Utilities for the Subtask 3 Winning 5-Wave Pipeline."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
LN2 = float(np.log(2.0))

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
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


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def l2_norm(x, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def logit_fn(p, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid_fn(x) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def load_image_index(json_path) -> dict[str, int]:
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


def pool_patch_mmap(npy_path, order_idx, chunk: int = 256):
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
            pil_imgs = [Image.open(ROOT / "images" / p).convert("RGB") for p in all_images[s : s + 64]]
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

    _st1_new = ROOT / "experiments" / "ST1 - Cross-Cultural Emotion Prediction" / "cache"
    afr_dir = _st1_new if _st1_new.is_dir() else (ROOT / "experiments" / "st1_african_11" / "cache")
    bmk_dir = ROOT / "experiments" / "st1_benchmark" / "cache"
    idx_afr_map = load_image_index(afr_dir / "image_index.json")
    ia = np.array([idx_afr_map[im] for im in all_images], dtype=np.int64)
    views = {
        "siglip_l_cls": l2_norm(np.load(afr_dir / "siglip_large_cls.npy")[ia]),
        "dinov2_l_cls": l2_norm(np.load(afr_dir / "dinov2_large_cls.npy")[ia]),
        "vit_l_cls": l2_norm(np.load(afr_dir / "vit_large_cls.npy")[ia]),
        "color_32": np.asarray(np.load(afr_dir / "color_features_32d.npy")[ia], dtype=np.float32),
    }
    if (bmk_dir / "image_index.json").exists():
        idx_bmk_map = load_image_index(bmk_dir / "image_index.json")
        ib = np.array([idx_bmk_map[im] for im in all_images], dtype=np.int64)
        for k, fn in (("siglip_b_cls", "siglip_cls.npy"), ("dinov2_b_cls", "dinov2_cls.npy"), ("vit_b_cls", "vit_cls.npy")):
            if (bmk_dir / fn).exists():
                views[k] = l2_norm(np.load(bmk_dir / fn)[ib])
    for tag, fname in [("siglip_l", "siglip_large_patches.npy"), ("dinov2_l", "dinov2_large_patches.npy"), ("vit_l", "vit_large_patches.npy")]:
        p_path = afr_dir / fname
        if p_path.exists():
            pm, ps = pool_patch_mmap(p_path, ia)
            views[f"{tag}_pmean"], views[f"{tag}_pstd"] = pm, ps
    np.savez_compressed(vcache, images=np.array(all_images), **views)
    views["clip_b"] = clip_emb
    views["clip_zs"] = clip_zs
    return views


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
    oof_emo10, test_emo10 = np.zeros((n_imgs, 10), dtype=np.float32), np.zeros((n_imgs, 10), dtype=np.float32)
    oof_genre, test_genre = np.zeros((n_imgs, len(genres)), dtype=np.float32), np.zeros((n_imgs, len(genres)), dtype=np.float32)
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
        reg_g = Ridge(alpha=20.0).fit(X_base[tr_g], np.eye(len(genres), dtype=np.float32)[img_genre[tr_g]])
        pg_va = np.clip(reg_g.predict(X_base[va_i]), 1e-4, None)
        oof_genre[va_i] = pg_va / pg_va.sum(axis=1, keepdims=True)
        pg_all = np.clip(reg_g.predict(X_base), 1e-4, None)
        test_genre += (pg_all / pg_all.sum(axis=1, keepdims=True)) / n_splits

    emo_final, genre_final = test_emo10.copy(), test_genre.copy()
    emo_final[train_img_ids], genre_final[train_img_ids] = oof_emo10[train_img_ids], oof_genre[train_img_ids]
    return emo_final, genre_final


class FastST3Evaluator:
    def __init__(self, shares_df, img2id, lang2id, n_langs, min_p_langs, langs_17, ll_mode):
        self.ci = np.array([img2id[im] for im in shares_df["image"]], np.int64)
        self.cl = np.array([lang2id[l] for l in shares_df["language"]], np.int64)
        self.k, self.n = shares_df["k"].to_numpy(np.float64), shares_df["n"].to_numpy(np.float64)
        self.y, self.n_sum, self.ll_mode, self.n_langs = self.k / self.n, float(self.n.sum()), ll_mode, n_langs
        l17 = {lang2id[l] for l in langs_17 if l in lang2id}
        self.m17 = np.array([l in l17 for l in self.cl], bool)
        self.cl17, self.k17, self.n17, self.y17 = self.cl[self.m17], self.k[self.m17], self.n[self.m17], self.y[self.m17]
        tm, ty = np.zeros((max(img2id.values()) + 1, n_langs)), np.zeros((max(img2id.values()) + 1, n_langs))
        tm[self.ci, self.cl], ty[self.ci, self.cl] = 1.0, self.y
        cnt = tm.sum(1)
        dy = (ty - np.sum(ty * tm, 1, keepdims=True) / np.maximum(cnt[:, None], 1.0)) * tm
        yden = np.sqrt(np.sum(dy * dy, 1))
        q = np.where((cnt >= min_p_langs) & (yden > 1e-11))[0]
        self.q_imgs, self.M_q, self.C_q, self.Y_q = q, tm[q], cnt[q, None], dy[q] / np.maximum(yden[q, None], 1e-12)

    def eval_mat(self, prob_mat):
        P = np.clip(np.asarray(prob_mat, np.float64), 1e-6, 1.0 - 1e-6)
        p = P[self.ci, self.cl]
        ll_w = float(-np.sum(self.k * np.log2(p) + (self.n - self.k) * np.log2(1.0 - p)) / self.n_sum)
        p17 = p[self.m17]
        ce_u = -(self.y17 * np.log2(p17) + (1.0 - self.y17) * np.log2(1.0 - p17))
        ce_w = -(self.k17 * np.log2(p17) + (self.n17 - self.k17) * np.log2(1.0 - p17))
        if self.ll_mode in ("macro_w", "macro_u"):
            den = np.bincount(self.cl17, weights=self.n17 if self.ll_mode == "macro_w" else None, minlength=self.n_langs)
            num = np.bincount(self.cl17, weights=ce_w if self.ll_mode == "macro_w" else ce_u, minlength=self.n_langs)
            ll17 = float(np.mean(num[den > 0] / den[den > 0]))
        else:
            ll17 = float(np.mean(ce_u)) if self.ll_mode == "micro_u" else float(np.sum(ce_w) / np.sum(self.n17))
        if len(self.q_imgs) == 0:
            return 0.0, ll17, ll_w
        ps = P[self.q_imgs] * self.M_q
        dp = (ps - ps.sum(1, keepdims=True) / self.C_q) * self.M_q
        den = np.sqrt(np.sum(dp * dp, 1))
        return float(np.mean(np.where(den > 1e-12, np.sum(dp * self.Y_q, 1) / np.maximum(den, 1e-12), 0.0))), ll17, ll_w


def detect_official_eval_spec(eval_val, train_shares_5, run1_mat, img2id, lang2id, n_langs):
    best_p = min(range(2, 12), key=lambda th: abs(len(FastST3Evaluator(eval_val, img2id, lang2id, n_langs, th, list(lang2id), "macro_w").q_imgs) - 82))
    cands = [
        eval_val["language"].value_counts().index[:17].tolist(),
        eval_val.groupby("language")["n"].sum().sort_values(ascending=False).index[:17].tolist(),
        train_shares_5["language"].value_counts().index[:17].tolist(),
    ]
    best_langs, best_mode, best_err = cands[0], "macro_w", 999.0
    for ls in (cands if run1_mat is not None else []):
        for md in ("macro_w", "macro_u", "micro_w", "micro_u"):
            c, l17, _ = FastST3Evaluator(eval_val, img2id, lang2id, n_langs, best_p, ls, md).eval_mat(run1_mat)
            if abs(l17 - 0.7441) + 0.5 * abs(c - 0.4525) < best_err:
                best_langs, best_mode, best_err = ls, md, abs(l17 - 0.7441) + 0.5 * abs(c - 0.4525)
    return best_p, sorted(best_langs), best_mode


def compute_cultural_precision(K_mat, N_mat, tr_imgs, lang_to_grp):
    Kt, Nt = K_mat[tr_imgs].astype(np.float64), N_mat[tr_imgs].astype(np.float64)
    pi_l = (Kt.sum(0) + 15.0 * float(Kt.sum() / np.maximum(Nt.sum(), 1.0))) / (Nt.sum(0) + 15.0)
    M = (Nt > 0).astype(np.float64)
    W, Y = np.sqrt(Nt) * M, (logit_fn((Kt + 2.0 * pi_l[None, :]) / (Nt + 2.0)) - logit_fn(pi_l)[None, :]) * M
    C_num, W2, Co = (W * Y).T @ (W * Y), W.T @ W, M.T @ M
    sd = np.sqrt(np.maximum(np.diag(C_num) / np.maximum(np.diag(W2), 1.0), 1e-4))
    R = (Co / (Co + 25.0)) * np.clip((C_num / np.maximum(W2, 1.0)) / (sd[:, None] * sd[None, :]), -0.85, 0.95) + (1.0 - Co / (Co + 25.0)) * ((lang_to_grp[:, None] == lang_to_grp[None, :]) * 0.35)
    np.fill_diagonal(R, 1.0)
    ev, eu = np.linalg.eigh(0.75 * 0.5 * (R + R.T) + 0.25 * np.eye(len(pi_l)))
    ev = np.maximum(ev, 0.18)
    Om = (eu * (1.0 / ev)) @ eu.T
    return pi_l.astype(np.float32), ((eu * ev) @ eu.T).astype(np.float32), (Om / np.mean(np.diag(Om))).astype(np.float32)


def align_n5_intercepts(prob_mat, tr_imgs, K5_mat, N5_mat, strength: float = 0.75):
    Z, K5, N5 = logit_fn(prob_mat, 1e-6).astype(np.float64), K5_mat[tr_imgs].astype(np.float64), N5_mat[tr_imgs].astype(np.float64)
    db = np.zeros(Z.shape[1], np.float64)
    for _ in range(5):
        p = sigmoid_fn(Z[tr_imgs] + db[None, :])
        db += ((K5 - N5 * p).sum(0) - 6.0 * db) / ((N5 * p * (1.0 - p)).sum(0) + 6.0)
    return sigmoid_fn(Z + strength * db[None, :]).astype(np.float32)


def make_lang_balanced_targets(K5t, N5t, K1t, N1t, p_lupi=None):
    W_raw = np.where(N5t >= 5, N5t, 0.35 * N1t).astype(np.float64)
    K_raw = np.where(N5t >= 5, K5t, 0.35 * K1t).astype(np.float64)
    if p_lupi is not None:
        K_raw = np.where(N1t > 0, W_raw * (0.76 * (K1t / np.maximum(N1t, 1.0)) + 0.24 * p_lupi), 0.0)
    ltot = W_raw.sum(0)
    l_mult = (ltot.mean() / (ltot + 0.25 * ltot.mean())) ** 0.55
    sc = W_raw.sum() / np.maximum((W_raw * l_mult[None, :]).sum(), 1.0)
    return (K_raw * l_mult[None, :] * sc).astype(np.float32), (W_raw * l_mult[None, :] * sc).astype(np.float32)


def fit_simplex_obj(mats_list, ev_obj, mode: str = "comb", space: str = "prob", reg_div: float = 0.006, n_iter: int = 180):
    M = len(mats_list)
    arrs = [np.clip(m.astype(np.float64), 1e-6, 1.0 - 1e-6) if space == "prob" else logit_fn(m, 1e-6).astype(np.float64) for m in mats_list]
    w0 = np.full(M, 1.0 / M)
    w = w0.copy()
    cur = sum(w[i] * arrs[i] for i in range(M))

    def score_fn(comb, wv):
        c, l17, _ = ev_obj.eval_mat(comb if space == "prob" else sigmoid_fn(comb))
        return (c if mode == "contrast" else (-l17 if mode == "ll17" else c - 0.5 * l17)) - reg_div * float(np.sum((wv - w0) ** 2))

    best_s = score_fn(cur, w)
    for m in range(M):
        ew = np.zeros(M)
        ew[m] = 1.0
        if score_fn(arrs[m], ew) > best_s:
            best_s, cur, w = score_fn(arrs[m], ew), arrs[m].copy(), ew
    for step in range(n_iter):
        al = 0.25 * (1.0 - step / (n_iter + 10.0)) + 0.01
        for m in range(M):
            cc, cw = (1.0 - al) * cur + al * arrs[m], (1.0 - al) * w
            cw[m] += al
            sc = score_fn(cc, cw)
            if sc > best_s + 1e-7:
                best_s, cur, w = sc, cc, cw
    return w, (cur if space == "prob" else sigmoid_fn(cur)).astype(np.float32)


def recombine_orthogonal(P_con, P_ll, w_l17, target_paintings=None):
    P_c = np.clip(P_con.astype(np.float64), 1e-5, 1.0 - 1e-5)
    P_l = np.clip(P_ll.astype(np.float64), 0.022, 0.978)
    P_out, u_offs, g_fracs = P_l.copy(), np.linspace(-0.07, 0.07, 29), np.linspace(0.12, 1.0, 31)
    for i in (range(len(P_c)) if target_paintings is None else target_paintings):
        d = P_c[i] - P_c[i].mean()
        d_pos, d_neg = float(np.max(d)), float(-np.min(d))
        if max(d_pos, d_neg) < 1e-8:
            P_out[i] = float(np.sum(w_l17 * P_l[i]))
            continue
        q = P_l[i]
        mus = np.clip(float(np.clip(np.sum(w_l17 * q), 0.04, 0.96)) + u_offs, 0.025, 0.975)[:, None]
        gams = np.minimum(np.minimum((0.9795 - mus) / max(d_pos, 1e-8), (mus - 0.0205) / max(d_neg, 1e-8)) * g_fracs[None, :], 1.85)
        cand = mus[:, :, None] + gams[:, :, None] * d[None, None, :]
        P_out[i] = cand[np.unravel_index(int(np.argmin(-(q[None, None, :] * np.log2(cand) + (1.0 - q[None, None, :]) * np.log2(1.0 - cand)) @ w_l17)), (len(u_offs), len(g_fracs)))]
    return P_out.astype(np.float32)
