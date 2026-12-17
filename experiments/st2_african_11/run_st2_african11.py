from __future__ import annotations

import copy
import fractions
import json
import os
import random
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.optimize as opt
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SEED = 42
MIN_ANNOTATORS = 5
POSITIVE_SET = {"amusement", "awe", "contentment", "excitement"}
NEGATIVE_SET = {"anger", "disgust", "fear", "sadness"}
EMOTIONS_8 = ["amusement", "awe", "contentment", "excitement", "anger", "disgust", "fear", "sadness"]
POS_EMO_IDX = [0, 1, 2, 3]

REGIONS = {
    "North Africa": ["Darija"],
    "West Africa": ["Hausa", "Igbo", "Yoruba"],
    "East Africa": ["Swahili", "Kinyarwanda", "Emakhuwa"],
    "South Africa": ["IsiZulu", "IsiXhosa", "Setswana", "IsiNdebele"],
}
AFRICAN_11 = [lang for langs in REGIONS.values() for lang in langs]
AFRICAN_SET = set(AFRICAN_11)
LANG_TO_REGION = {lang: reg for reg, langs in REGIONS.items() for lang in langs}
REGION_NAMES_5 = ["North Africa", "West Africa", "East Africa", "South Africa", "Other"]
REGION_TO_ID = {r: i for i, r in enumerate(REGION_NAMES_5)}

OUT_DIR = Path("experiments/st2_african_11")
SUB_DIR = OUT_DIR / "submissions"

MODEL_ORDER: list[tuple[str, str]] = [
    ("st2_01_uniform_baseline", "F1: Priors & Pairwise Shrinkage"),
    ("st2_02_pan_african_prior", "F1: Priors & Pairwise Shrinkage"),
    ("st2_03_target_lang_prior", "F1: Priors & Pairwise Shrinkage"),
    ("st2_04_laplace_add_one_source", "F1: Priors & Pairwise Shrinkage"),
    ("st2_05_official_pairwise_linear_blend", "F1: Priors & Pairwise Shrinkage"),
    ("st2_06_beta_binomial_shrinkage_pairwise", "F1: Priors & Pairwise Shrinkage"),
    ("st2_07_logodds_pairwise_transfer", "F1: Priors & Pairwise Shrinkage"),
    ("st2_08_multisource_equal_shift", "F2: Multi-Source & Matrix/GP"),
    ("st2_09_multisource_annotator_n_weighted", "F2: Multi-Source & Matrix/GP"),
    ("st2_10_multisource_pearson_affinity_matrix", "F2: Multi-Source & Matrix/GP"),
    ("st2_11_gaussian_process_ledoit_wolf_mvn", "F2: Multi-Source & Matrix/GP"),
    ("st2_12_svd_low_rank_matrix_completion", "F2: Multi-Source & Matrix/GP"),
    ("st2_13_collaborative_painting_knn", "F2: Multi-Source & Matrix/GP"),
    ("st2_14_vision_only_color32d_ridge", "F3: Vision & Cultural Bridges"),
    ("st2_15_vision_only_3large_svd_ridge", "F3: Vision & Cultural Bridges"),
    ("st2_16_visual_knn_painting_retriever", "F3: Vision & Cultural Bridges"),
    ("st2_17_multimodal_ridge_logodds", "F4: Multimodal Tabular"),
    ("st2_18_hist_gbdt_multimodal", "F4: Multimodal Tabular"),
    ("st2_19_random_forest_extratrees_multimodal", "F4: Multimodal Tabular"),
    ("st2_20_hierarchical_8emotions_kl_bridge", "F3: Vision & Cultural Bridges"),
    ("st2_21_stilts_art_style_genre_bridge", "F3: Vision & Cultural Bridges"),
    ("st2_22_neural_residual_mlp_rdrop", "F5: Deep Multimodal Neural"),
    ("st2_23_neural_gated_multimodal_gmu", "F5: Deep Multimodal Neural"),
    ("st2_24_neural_film_cultural_color_net", "F5: Deep Multimodal Neural"),
    ("st2_25_neural_set_transformer_cross_attn", "F5: Deep Multimodal Neural"),
    ("st2_26_regional_african_specialists_4regions", "F6: Regional African Specialists"),
    ("st2_27_diverse_family_simplex_ensemble", "F7: Super-Ensemble & Calibration"),
    ("st2_28_champion_super_ensemble_african11", "F7: Super-Ensemble & Calibration"),
]


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def logit(p: np.ndarray | float, eps: float = 1e-5) -> np.ndarray:
    p_c = np.clip(p, eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def sigmoid(z: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def logloss_bits(q: np.ndarray, k: np.ndarray, n: np.ndarray) -> float:
    q_c = np.clip(np.asarray(q, dtype=np.float64), 0.01, 0.99)
    k_a = np.asarray(k, dtype=np.float64)
    n_a = np.asarray(n, dtype=np.float64)
    return float(np.mean(-(k_a * np.log2(q_c) + (n_a - k_a) * np.log2(1.0 - q_c)) / n_a))


def jsd_bits(q: np.ndarray, p: np.ndarray) -> float:
    q_c = np.clip(np.asarray(q, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    p_c = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    m = 0.5 * (p_c + q_c)
    kl_p = np.where(p_c > 0.0, p_c * np.log2(np.maximum(p_c, 1e-12) / m), 0.0) + np.where(
        p_c < 1.0, (1.0 - p_c) * np.log2(np.maximum(1.0 - p_c, 1e-12) / (1.0 - m)), 0.0
    )
    kl_q = q_c * np.log2(q_c / m) + (1.0 - q_c) * np.log2((1.0 - q_c) / (1.0 - m))
    return float(np.mean(0.5 * (kl_p + kl_q)))


def pearson_r(q: np.ndarray, p: np.ndarray) -> float:
    q_a = np.asarray(q, dtype=np.float64)
    p_a = np.asarray(p, dtype=np.float64)
    if len(q_a) < 2 or np.std(q_a) < 1e-12 or np.std(p_a) < 1e-12:
        return 0.0
    r = float(np.corrcoef(q_a, p_a)[0, 1])
    return 0.0 if np.isnan(r) else r


def compute_metrics(q: np.ndarray, k: np.ndarray, n: np.ndarray) -> dict[str, float]:
    if len(q) == 0:
        return {"log_loss_bits": 0.0, "jsd": 0.0, "pearson_r": 0.0, "n_pairs": 0}
    p = np.asarray(k, dtype=np.float64) / np.asarray(n, dtype=np.float64)
    return {
        "log_loss_bits": logloss_bits(q, k, n),
        "jsd": jsd_bits(q, p),
        "pearson_r": pearson_r(q, p),
        "n_pairs": int(len(q)),
    }


@torch.no_grad()
def impute_unseen_embeddings(
    model: nn.Module,
    seen_lang_mask: np.ndarray,
    all_langs: list[str],
    seen_reg_mask: np.ndarray | None = None,
) -> None:
    """For any zero-shot / unseen language in train, transfer the mean embedding of seen regional siblings."""
    n_langs = len(all_langs)
    seen_idx = np.flatnonzero(seen_lang_mask)
    unseen_idx = np.flatnonzero(~seen_lang_mask)
    afr_seen_idx = np.array([i for i in seen_idx if all_langs[i] in AFRICAN_SET], dtype=np.int64)

    for mod in model.modules():
        if isinstance(mod, nn.Embedding):
            w = mod.weight.data
            dev = w.device
            if mod.num_embeddings == n_langs and len(unseen_idx) > 0 and len(seen_idx) > 0:
                t_seen = torch.as_tensor(seen_idx, dtype=torch.long, device=dev)
                glob_mean = w[t_seen].mean(dim=0)
                if len(afr_seen_idx) > 0:
                    t_afr = torch.as_tensor(afr_seen_idx, dtype=torch.long, device=dev)
                    afr_mean = w[t_afr].mean(dim=0)
                else:
                    afr_mean = glob_mean

                for j in unseen_idx:
                    reg_j = LANG_TO_REGION.get(all_langs[j], "Other")
                    reg_seen = [i for i in seen_idx if LANG_TO_REGION.get(all_langs[i], "Other") == reg_j]
                    if len(reg_seen) > 0:
                        t_reg = torch.as_tensor(reg_seen, dtype=torch.long, device=dev)
                        w[int(j)] = w[t_reg].mean(dim=0)
                    elif all_langs[j] in AFRICAN_SET:
                        w[int(j)] = afr_mean
                    else:
                        w[int(j)] = glob_mean
            elif mod.num_embeddings == 5 and seen_reg_mask is not None:
                r_seen = np.flatnonzero(seen_reg_mask)
                r_unseen = np.flatnonzero(~seen_reg_mask)
                if len(r_unseen) > 0 and len(r_seen) > 0:
                    t_r_seen = torch.as_tensor(r_seen, dtype=torch.long, device=dev)
                    afr_r_seen = [r for r in r_seen if r < 4]
                    if len(afr_r_seen) > 0:
                        t_afr_r = torch.as_tensor(afr_r_seen, dtype=torch.long, device=dev)
                        r_fallback = w[t_afr_r].mean(dim=0)
                    else:
                        r_fallback = w[t_r_seen].mean(dim=0)
                    for r in r_unseen:
                        w[int(r)] = r_fallback if r < 4 else w[t_r_seen].mean(dim=0)


def load_annotations() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str], list[str]
]:
    df = pd.read_csv("annotations/artelingo28_train_val.csv")
    df["painting"] = df["painting"].astype(str).str.strip()
    df["image_name"] = df["image_name"].astype(str).str.strip()
    df["split"] = df["split"].astype(str).str.strip()
    df["language"] = (
        df["language"]
        .astype(str)
        .str.strip()
        .replace({"arabic": "Arabic", "chinese": "Chinese", "english": "English"})
    )
    df["emotion"] = df["emotion"].astype(str).str.strip().str.lower()

    painting_to_img = dict(zip(df["painting"], df["image_name"]))
    tr_paintings = set(df.loc[df["split"] == "train", "painting"].unique())
    va_paintings = set(df.loc[df["split"] == "val", "painting"].unique())
    assert len(tr_paintings & va_paintings) == 0, "Painting overlap detected between train and val!"

    tr_meta = (
        df[df["split"] == "train"][["painting", "art_style", "genre"]]
        .drop_duplicates("painting")
        .fillna("unknown")
        .reset_index(drop=True)
    )

    bin_df = df[df["emotion"].isin(POSITIVE_SET | NEGATIVE_SET)].copy()
    bin_df["positive"] = bin_df["emotion"].isin(POSITIVE_SET).astype(int)
    all_langs = sorted(set(bin_df["language"].unique().tolist()) | AFRICAN_SET)

    shares_all = (
        bin_df.groupby(["split", "painting", "language"], as_index=False)["positive"]
        .agg(k="sum", n="size")
    )
    shares_all["p"] = shares_all["k"] / shares_all["n"]

    train_shares_all = shares_all[shares_all["split"] == "train"].reset_index(drop=True)
    shares_5 = shares_all[shares_all["n"] >= MIN_ANNOTATORS].copy()
    train_shares = shares_5[shares_5["split"] == "train"].reset_index(drop=True)
    val_shares = shares_5[shares_5["split"] == "val"].reset_index(drop=True)

    tr_langs_5 = set(train_shares["language"].unique())
    tr_langs_1 = set(train_shares_all["language"].unique())
    missing_in_tr5 = sorted(set(all_langs) - tr_langs_5)
    missing_in_tr1 = sorted(set(all_langs) - tr_langs_1)

    tr_bin = bin_df[bin_df["split"] == "train"].copy()
    emo_ct = tr_bin.pivot_table(
        index=["painting", "language"], columns="emotion", values="positive", aggfunc="size", fill_value=0
    )
    for e in EMOTIONS_8:
        if e not in emo_ct.columns:
            emo_ct[e] = 0
    emo_ct = emo_ct[EMOTIONS_8].reset_index()
    train_emo8 = (
        train_shares_all[train_shares_all["n"] >= 2][["painting", "language", "n"]]
        .merge(emo_ct, on=["painting", "language"], how="left")
        .fillna(0)
    )

    print(
        f"[Data] Train paintings={len(tr_paintings)}, Val paintings={len(va_paintings)}, "
        f"Languages={len(all_langs)} (in train n>=5: {len(tr_langs_5)}, n>=1: {len(tr_langs_1)}), "
        f"Train(P,L n>=5)={len(train_shares)}, Val(P,L n>=5)={len(val_shares)}"
    )
    if missing_in_tr5:
        print(f"[Data] Zero-shot / low-n languages in train(n>=5): {missing_in_tr5} | missing in train(n>=1): {missing_in_tr1}")
    return train_shares, train_shares_all, val_shares, train_emo8, tr_meta, painting_to_img, all_langs


def resolve_index_mapping(raw_idx_obj: object, painting_to_img: dict[str, str]) -> dict[str, int]:
    img_to_painting = {v: k for k, v in painting_to_img.items()}
    stem_to_painting = {os.path.splitext(os.path.basename(v))[0]: k for k, v in painting_to_img.items()}
    p_map: dict[str, int] = {}

    def match_key(key_str: str, idx_val: int) -> None:
        s = str(key_str).strip()
        if s in painting_to_img:
            p_map[s] = int(idx_val)
        elif s in img_to_painting:
            p_map[img_to_painting[s]] = int(idx_val)
        else:
            stem = os.path.splitext(os.path.basename(s))[0]
            if stem in stem_to_painting:
                p_map[stem_to_painting[stem]] = int(idx_val)

    if isinstance(raw_idx_obj, list):
        for i, item in enumerate(raw_idx_obj):
            if isinstance(item, str):
                match_key(item, i)
            elif isinstance(item, dict):
                idx_v = item.get("idx", item.get("index", i))
                for k_name in ("painting", "image_name", "path", "file"):
                    if k_name in item:
                        match_key(item[k_name], idx_v)
    elif isinstance(raw_idx_obj, dict):
        for k, v in raw_idx_obj.items():
            if isinstance(v, int) and not isinstance(v, bool):
                match_key(k, v)
            elif isinstance(v, str) and str(k).isdigit():
                match_key(v, int(k))
        for sub_v in raw_idx_obj.values():
            if isinstance(sub_v, (dict, list)):
                sub_map = resolve_index_mapping(sub_v, painting_to_img)
                if len(sub_map) > len(p_map):
                    p_map = sub_map
    return p_map


def load_visual_caches(painting_to_img: dict[str, str], train_paintings: set[str]) -> dict[str, object]:
    c_dir1 = Path("experiments/st1_african_11/cache")
    c_dir2 = Path("experiments/st1_benchmark/cache")
    use_dir = c_dir1 if (c_dir1 / "image_index.json").exists() else c_dir2

    with open(use_dir / "image_index.json", "r", encoding="utf-8") as f:
        idx_json = json.load(f)
    top_info = list(idx_json.keys())[:6] if isinstance(idx_json, dict) else f"list[{len(idx_json)}]"
    p_to_idx = resolve_index_mapping(idx_json, painting_to_img)
    assert len(p_to_idx) == len(painting_to_img), f"Mapped {len(p_to_idx)}/{len(painting_to_img)} paintings!"

    def load_l2(candidates: list[Path]) -> np.ndarray:
        for p in candidates:
            if p.exists():
                arr = np.nan_to_num(np.load(p).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                norms = np.linalg.norm(arr, axis=-1, keepdims=True)
                print(f"[Cache] Loaded {p} shape={arr.shape} dtype={arr.dtype}")
                return arr / np.maximum(norms, 1e-8)
        raise FileNotFoundError(f"None found: {candidates}")

    siglip = load_l2([c_dir1 / "siglip_large_cls.npy", c_dir2 / "siglip_cls.npy"])
    dino = load_l2([c_dir1 / "dinov2_large_cls.npy", c_dir2 / "dinov2_cls.npy"])
    vit = load_l2([c_dir1 / "vit_large_cls.npy", c_dir2 / "vit_cls.npy"])
    vis_3large = np.concatenate([siglip, dino, vit], axis=1)
    vis_3large = vis_3large / np.maximum(np.linalg.norm(vis_3large, axis=1, keepdims=True), 1e-8)

    color_path = c_dir1 / "color_features_32d.npy"
    if not color_path.exists():
        color_path = c_dir2 / "color_features_32d.npy"
    color_raw = np.nan_to_num(np.load(color_path).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    tr_indices = np.array([p_to_idx[p] for p in sorted(train_paintings)], dtype=np.int64)
    c_scaler = StandardScaler().fit(color_raw[tr_indices])
    color_32d = c_scaler.transform(color_raw).astype(np.float32)
    print(f"[Cache] index_meta={top_info}, vis_3large={vis_3large.shape}, color_32d={color_32d.shape}")
    return {"p_to_idx": p_to_idx, "vis_3large": vis_3large, "color_32d": color_32d}


def estimate_source_n(p_arr: np.ndarray, s_langs: np.ndarray, median_n_map: dict[str, float]) -> np.ndarray:
    out = np.empty(len(p_arr), dtype=np.float32)
    cache_denom: dict[float, int] = {}
    for i, (pv, sl) in enumerate(zip(p_arr, s_langs)):
        key = round(float(pv), 6)
        if key not in cache_denom:
            cache_denom[key] = fractions.Fraction(key).limit_denominator(40).denominator
        d = cache_denom[key]
        med = median_n_map.get(sl, 5.0)
        m_min = max(1, int(np.ceil(MIN_ANNOTATORS / d)))
        m_best = max(m_min, int(round(med / d)))
        out[i] = float(m_best * d)
    return out


def build_train_episodes(
    train_shares: pd.DataFrame, src_counts_empirical: np.ndarray, n_repeats: int = 4, seed: int = SEED
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    ep_id = 0
    for painting, grp in train_shares.groupby("painting"):
        langs = grp["language"].to_numpy()
        ps = grp["p"].to_numpy()
        ks = grp["k"].to_numpy()
        ns = grp["n"].to_numpy()
        m_tot = len(langs)
        if m_tot < 2:
            continue
        for _ in range(n_repeats):
            s_cnt = int(rng.choice(src_counts_empirical))
            s_cnt = max(1, min(m_tot - 1, s_cnt))
            perm = rng.permutation(m_tot)
            s_idx, t_idx = perm[:s_cnt], perm[s_cnt:]
            ep_key = f"{painting}__ep{ep_id}"
            ep_id += 1
            for si in s_idx:
                for ti in t_idx:
                    rows.append(
                        (
                            ep_key,
                            painting,
                            langs[si],
                            langs[ti],
                            float(ps[si]),
                            float(ks[ti]),
                            float(ns[ti]),
                            float(ps[ti]),
                        )
                    )
    return pd.DataFrame(
        rows,
        columns=[
            "ep_key",
            "painting",
            "source_language",
            "target_language",
            "source_p_positive",
            "k_target",
            "n_target",
            "p_target",
        ],
    )


class EightEmotionBridgeNet(nn.Module):
    def __init__(self, d_in: int, n_langs: int):
        super().__init__()
        self.lang_emb = nn.Embedding(n_langs, 24)
        self.reg_emb = nn.Embedding(5, 8)
        nn.init.normal_(self.lang_emb.weight, std=0.05)
        nn.init.normal_(self.reg_emb.weight, std=0.05)
        self.net = nn.Sequential(
            nn.Linear(d_in + 32, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(160, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, 8),
        )

    def forward(self, x_vis: torch.Tensor, l_idx: torch.Tensor, r_idx: torch.Tensor) -> torch.Tensor:
        h = torch.cat([x_vis, self.lang_emb(l_idx), self.reg_emb(r_idx)], dim=-1)
        return self.net(h)


class BaseST2Engine:
    def __init__(self, all_langs: list[str], vis_cache: dict[str, object], device: torch.device):
        self.all_langs = all_langs
        self.lang_to_id = {l: i for i, l in enumerate(all_langs)}
        self.n_langs = len(all_langs)
        self.lang_reg_ids = np.array(
            [REGION_TO_ID[LANG_TO_REGION.get(l, "Other")] for l in all_langs], dtype=np.int64
        )
        self.p_to_idx: dict[str, int] = vis_cache["p_to_idx"]
        self.vis_3large: np.ndarray = vis_cache["vis_3large"]
        self.color_32d: np.ndarray = vis_cache["color_32d"]
        self.device = device

    def fit(
        self,
        tr_shares: pd.DataFrame,
        tr_shares_all: pd.DataFrame,
        tr_emo8: pd.DataFrame,
        tr_meta: pd.DataFrame,
        seed: int = SEED,
    ) -> "BaseST2Engine":
        L = self.n_langs
        k_sum5 = tr_shares.groupby("language")["k"].sum()
        n_sum5 = tr_shares.groupby("language")["n"].sum()
        self.pi_global = float(tr_shares["k"].sum() / tr_shares["n"].sum())

        afr_sub = tr_shares[tr_shares["language"].isin(AFRICAN_SET)]
        self.pi_afr = float(afr_sub["k"].sum() / afr_sub["n"].sum()) if len(afr_sub) > 0 else self.pi_global

        # Exact official baseline language prior (with fallback to overall prior for unseen languages, matching blend.py)
        self.pi_official_vec = np.array(
            [
                float(k_sum5[l] / n_sum5[l]) if n_sum5.get(l, 0) > 0 else self.pi_global
                for l in self.all_langs
            ],
            dtype=np.float64,
        )

        # Supplement low-count languages from tr_shares_all (strictly train paintings, n>=2)
        cnt_by_lang5 = tr_shares.groupby("language").size()
        low_res_langs = {l for l in self.all_langs if cnt_by_lang5.get(l, 0) < 25}
        if low_res_langs:
            extra_rows = tr_shares_all[
                (tr_shares_all["language"].isin(low_res_langs))
                & (tr_shares_all["n"] >= 2)
                & (tr_shares_all["n"] < MIN_ANNOTATORS)
            ]
            tr_work = pd.concat([tr_shares, extra_rows], ignore_index=True)
        else:
            tr_work = tr_shares

        k_sum_w = tr_work.groupby("language")["k"].sum()
        n_sum_w = tr_work.groupby("language")["n"].sum()

        # Hierarchical Empirical-Bayes prior: Global -> Region -> Language
        reg_priors: dict[str, float] = {}
        for r_name in REGION_NAMES_5:
            r_langs = [l for l in self.all_langs if LANG_TO_REGION.get(l, "Other") == r_name]
            k_r = sum(float(k_sum_w.get(l, 0.0)) for l in r_langs)
            n_r = sum(float(n_sum_w.get(l, 0.0)) for l in r_langs)
            backoff = self.pi_afr if r_name != "Other" else self.pi_global
            reg_priors[r_name] = (k_r + 25.0 * backoff) / (n_r + 25.0)

        self.pi_vec = np.array(
            [
                (float(k_sum_w.get(l, 0.0)) + 8.0 * reg_priors[LANG_TO_REGION.get(l, "Other")])
                / (float(n_sum_w.get(l, 0.0)) + 8.0)
                for l in self.all_langs
            ],
            dtype=np.float64,
        )
        self.pi_vec = np.clip(self.pi_vec, 0.05, 0.95)
        self.mu_vec = logit(self.pi_vec)
        med_s = tr_shares.groupby("language")["n"].median().to_dict()
        glob_med_n = float(tr_shares["n"].median()) if len(tr_shares) > 0 else 6.0
        self.median_n = {l: float(med_s.get(l, glob_med_n)) for l in self.all_langs}

        pairs = tr_shares.merge(tr_shares, on="painting", suffixes=("_s", "_t"))
        pairs = pairs[pairs["language_s"] != pairs["language_t"]].reset_index(drop=True)
        if len(pairs) > 120000:
            pairs = pairs.sample(120000, random_state=seed).reset_index(drop=True)
        s_id = pairs["language_s"].map(self.lang_to_id).to_numpy()
        t_id = pairs["language_t"].map(self.lang_to_id).to_numpy()
        p_s = pairs["p_s"].to_numpy()
        n_s = pairs["n_s"].to_numpy(dtype=np.float64)
        k_t = pairs["k_t"].to_numpy(dtype=np.float64)
        n_t = pairs["n_t"].to_numpy(dtype=np.float64)
        pi_s_p = self.pi_vec[s_id]
        pi_t_p = self.pi_vec[t_id]
        pi_t_off = self.pi_official_vec[t_id]

        ws = np.linspace(0.0, 1.0, 41)
        w_losses = [logloss_bits(w * p_s + (1.0 - w) * pi_t_off, k_t, n_t) for w in ws]
        self.w_official = float(ws[int(np.argmin(w_losses))])

        def loss_bb(params: np.ndarray) -> float:
            a, b = float(np.exp(params[0])), float(params[1])
            tp = (n_s * p_s + a * pi_s_p) / (n_s + a)
            return logloss_bits(np.clip(pi_t_p + b * (tp - pi_s_p), 0.015, 0.985), k_t, n_t)

        res_bb = opt.minimize(loss_bb, x0=np.array([np.log(2.5), 0.55]), method="Nelder-Mead")
        self.alpha_bb = float(np.clip(np.exp(res_bb.x[0]), 0.3, 20.0))
        self.beta_bb = float(np.clip(res_bb.x[1], 0.05, 1.2))

        tp_s = (n_s * p_s + self.alpha_bb * pi_s_p) / (n_s + self.alpha_bb)
        z_s = logit(tp_s) - self.mu_vec[s_id]
        mu_t_p = self.mu_vec[t_id]
        res_lo = opt.minimize_scalar(
            lambda g: logloss_bits(sigmoid(mu_t_p + g * z_s), k_t, n_t), bounds=(0.0, 1.2), method="bounded"
        )
        self.gamma_glob = float(res_lo.x)

        p_t_emp = (k_t + 1.5 * pi_t_p) / (n_t + 1.5)
        z_t = logit(p_t_emp) - mu_t_p
        num_g = np.zeros((L, L), dtype=np.float64)
        den_g = np.zeros((L, L), dtype=np.float64)
        cnt_g = np.zeros((L, L), dtype=np.float64)
        np.add.at(num_g, (s_id, t_id), z_s * z_t)
        np.add.at(den_g, (s_id, t_id), z_s * z_s)
        np.add.at(cnt_g, (s_id, t_id), 1.0)
        emp_g = np.divide(num_g, np.maximum(den_g, 1e-6))
        self.gamma_mat = np.clip((cnt_g * emp_g + 40.0 * self.gamma_glob) / (cnt_g + 40.0), 0.05, 0.95)

        tr_p_list = sorted(tr_work["painting"].unique().tolist())
        self.tr_paintings = tr_p_list
        p_row_map = {p: i for i, p in enumerate(tr_p_list)}
        P_cnt = len(tr_p_list)

        self.M_obs = np.zeros((P_cnt, L), dtype=bool)
        self.M_p = np.zeros((P_cnt, L), dtype=np.float64)
        self.M_n = np.zeros((P_cnt, L), dtype=np.float64)
        self.M_shift = np.zeros((P_cnt, L), dtype=np.float64)
        self.M_z = np.zeros((P_cnt, L), dtype=np.float64)

        r_idx = tr_work["painting"].map(p_row_map).to_numpy()
        c_idx = tr_work["language"].map(self.lang_to_id).to_numpy()
        p_vals = tr_work["p"].to_numpy(dtype=np.float64)
        n_vals = tr_work["n"].to_numpy(dtype=np.float64)
        tp_vals = (n_vals * p_vals + 1.5 * self.pi_vec[c_idx]) / (n_vals + 1.5)

        self.M_obs[r_idx, c_idx] = True
        self.M_p[r_idx, c_idx] = p_vals
        self.M_n[r_idx, c_idx] = n_vals
        self.M_shift[r_idx, c_idx] = tp_vals - self.pi_vec[c_idx]
        self.M_z[r_idx, c_idx] = logit(tp_vals) - self.mu_vec[c_idx]

        co_cnt = self.M_obs.astype(np.float64).T @ self.M_obs.astype(np.float64)
        s_prod = self.M_shift.T @ self.M_shift
        sq_mat = (self.M_shift ** 2).T @ self.M_obs.astype(np.float64)
        denom_c = np.sqrt(np.maximum(sq_mat * sq_mat.T, 1e-8))
        raw_corr = np.clip(s_prod / denom_c, -0.5, 1.0)
        triu_i, triu_j = np.triu_indices(L, k=1)
        valid_pairs = co_cnt[triu_i, triu_j] > 5.0
        mean_r = float(np.mean(raw_corr[triu_i[valid_pairs], triu_j[valid_pairs]])) if np.any(valid_pairs) else 0.35

        same_reg_mat = (self.lang_reg_ids[:, None] == self.lang_reg_ids[None, :]) & (self.lang_reg_ids[:, None] < 4)
        prior_corr = np.where(same_reg_mat, min(0.85, mean_r * 1.15), mean_r)
        self.corr_mat = np.clip((co_cnt * raw_corr + 25.0 * prior_corr) / (co_cnt + 25.0), 0.05, 0.99)
        np.fill_diagonal(self.corr_mat, 1.0)

        Z_imp = self.M_z.copy()
        row_mean = np.sum(self.M_z, axis=1) / np.maximum(np.sum(self.M_obs, axis=1), 1.0)
        for j in range(L):
            miss = ~self.M_obs[:, j]
            if np.any(miss):
                reg_j = LANG_TO_REGION.get(self.all_langs[j], "Other")
                sib_cols = [
                    c for c in range(L) if c != j and LANG_TO_REGION.get(self.all_langs[c], "Other") == reg_j
                ]
                if len(sib_cols) > 0:
                    sib_obs = self.M_obs[:, sib_cols]
                    sib_cnt = np.sum(sib_obs, axis=1)
                    sib_mean = np.sum(self.M_z[:, sib_cols], axis=1) / np.maximum(sib_cnt, 1.0)
                    blend_z = np.where(sib_cnt > 0, 0.50 * sib_mean + 0.25 * row_mean, 0.65 * row_mean)
                    Z_imp[miss, j] = blend_z[miss]
                else:
                    Z_imp[miss, j] = 0.65 * row_mean[miss]

        for _ in range(5):
            u, s_val, vt = np.linalg.svd(Z_imp, full_matrices=False)
            s_shrunk = np.maximum(s_val - s_val[min(6, L - 1)], 0.0)
            Z_hat = (u[:, :6] * s_shrunk[:6]) @ vt[:6, :]
            Z_imp = np.where(self.M_obs, self.M_z, Z_hat)

        lw = LedoitWolf().fit(Z_imp)
        obs_noise_diag = np.zeros(L, dtype=np.float64)
        for j in range(L):
            mask_j = self.M_obs[:, j]
            if np.any(mask_j):
                pj = np.clip(self.pi_vec[j] + self.M_shift[mask_j, j], 0.05, 0.95)
                obs_noise_diag[j] = float(np.mean(1.0 / (self.M_n[mask_j, j] * pj * (1.0 - pj))))
            else:
                obs_noise_diag[j] = 0.0
        eigvals, eigvecs = np.linalg.eigh(lw.covariance_ - np.diag(0.35 * obs_noise_diag))
        self.Sigma_mvn = (eigvecs * np.maximum(eigvals, 0.08)) @ eigvecs.T

        u_f, s_f, vt_f = np.linalg.svd(Z_imp, full_matrices=False)
        r_svd = 6
        self.V_svd_lang = (vt_f[:r_svd, :].T * (s_f[:r_svd] / np.sqrt(P_cnt))).astype(np.float64)

        tr_vis_idx = np.array([self.p_to_idx[p] for p in tr_p_list], dtype=np.int64)
        self.tr_vis_3large = self.vis_3large[tr_vis_idx]
        tr_color = self.color_32d[tr_vis_idx]

        self.vis_svd64 = TruncatedSVD(n_components=64, random_state=seed).fit(self.tr_vis_3large)
        tr_v64 = self.vis_svd64.transform(self.tr_vis_3large)
        self.v64_scaler = StandardScaler().fit(tr_v64)
        tr_v64_s = self.v64_scaler.transform(tr_v64)

        obs_counts = np.sum(self.M_obs, axis=1)
        p_global_shift = np.sum(self.M_z * self.M_n, axis=1) / (np.sum(self.M_n, axis=1) + 4.0)

        self.color_glob_ridge = RidgeCV(alphas=np.logspace(0.5, 4.0, 12)).fit(
            tr_color, p_global_shift, sample_weight=np.maximum(obs_counts, 1)
        )
        c_glob_pred = self.color_glob_ridge.predict(tr_color)
        self.color_lang_ridges: list[Ridge | None] = []
        for j in range(L):
            mj = self.M_obs[:, j]
            if int(np.sum(mj)) >= 5:
                rj = Ridge(alpha=180.0).fit(
                    tr_color[mj], self.M_z[mj, j] - c_glob_pred[mj], sample_weight=self.M_n[mj, j]
                )
                self.color_lang_ridges.append(rj)
            else:
                self.color_lang_ridges.append(None)

        self.vis_glob_ridge = RidgeCV(alphas=np.logspace(0.5, 4.0, 12)).fit(
            self.tr_vis_3large, p_global_shift, sample_weight=np.maximum(obs_counts, 1)
        )
        v_glob_pred = self.vis_glob_ridge.predict(self.tr_vis_3large)
        self.vis_lang_ridges: list[Ridge | None] = []
        for j in range(L):
            mj = self.M_obs[:, j]
            if int(np.sum(mj)) >= 5:
                rj = Ridge(alpha=220.0).fit(
                    tr_v64_s[mj], self.M_z[mj, j] - v_glob_pred[mj], sample_weight=self.M_n[mj, j]
                )
                self.vis_lang_ridges.append(rj)
            else:
                self.vis_lang_ridges.append(None)

        self.tr_global_p_shift = np.sum(self.M_shift * self.M_n, axis=1) / (np.sum(self.M_n, axis=1) + 3.0)

        self._fit_emo8_bridge(tr_emo8, p_row_map, tr_v64_s, tr_color, seed)
        self._fit_stilts_bridge(tr_meta, p_row_map, tr_v64_s, tr_color, seed)
        return self

    def _fit_emo8_bridge(
        self,
        tr_emo8: pd.DataFrame,
        p_row_map: dict[str, int],
        tr_v64_s: np.ndarray,
        tr_color: np.ndarray,
        seed: int,
    ) -> None:
        torch.manual_seed(seed)
        vis_in = np.concatenate([tr_v64_s, tr_color], axis=1).astype(np.float32)
        valid = tr_emo8[tr_emo8["painting"].isin(p_row_map)].reset_index(drop=True)
        p_i = valid["painting"].map(p_row_map).to_numpy()
        l_i = valid["language"].map(self.lang_to_id).to_numpy()
        r_i = self.lang_reg_ids[l_i]
        counts_8 = valid[EMOTIONS_8].to_numpy(dtype=np.float32)
        tot_n = np.maximum(counts_8.sum(axis=1, keepdims=True), 1.0)
        probs_8 = counts_8 / tot_n

        seen_l_mask = np.bincount(l_i, minlength=self.n_langs) >= 5
        seen_r_mask = np.bincount(r_i, minlength=5) >= 5

        x_t = torch.tensor(vis_in[p_i], dtype=torch.float32, device=self.device)
        l_t = torch.tensor(l_i, dtype=torch.long, device=self.device)
        r_t = torch.tensor(r_i, dtype=torch.long, device=self.device)
        y_t = torch.tensor(probs_8, dtype=torch.float32, device=self.device)
        w_t = torch.tensor(np.log2(1.0 + tot_n[:, 0]), dtype=torch.float32, device=self.device)

        model = EightEmotionBridgeNet(vis_in.shape[1], self.n_langs).to(self.device)
        opt_e = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
        bs = 1024
        N = len(x_t)
        model.train()
        for _ in range(14):
            perm = torch.randperm(N, device=self.device)
            for b0 in range(0, N, bs):
                idx = perm[b0 : b0 + bs]
                log_p = F.log_softmax(model(x_t[idx], l_t[idx], r_t[idx]), dim=-1)
                loss = -(y_t[idx] * log_p).sum(dim=-1)
                loss = (loss * w_t[idx]).sum() / w_t[idx].sum()
                opt_e.zero_grad()
                loss.backward()
                opt_e.step()
        impute_unseen_embeddings(model, seen_l_mask, self.all_langs, seen_r_mask)
        model.eval()
        self.emo8_model = model

    def _fit_stilts_bridge(
        self,
        tr_meta: pd.DataFrame,
        p_row_map: dict[str, int],
        tr_v64_s: np.ndarray,
        tr_color: np.ndarray,
        seed: int,
    ) -> None:
        meta_sub = tr_meta[tr_meta["painting"].isin(p_row_map)].copy()
        meta_sub["r_id"] = meta_sub["painting"].map(p_row_map)
        meta_sub = meta_sub.sort_values("r_id").reset_index(drop=True)
        X_st = np.concatenate([tr_v64_s[meta_sub["r_id"]], tr_color[meta_sub["r_id"]]], axis=1)

        def fit_aux_task(col: str) -> tuple[LogisticRegression, np.ndarray]:
            vc = meta_sub[col].value_counts()
            keep = set(vc[vc >= 5].index)
            y_lbl = meta_sub[col].where(meta_sub[col].isin(keep), "other_rare").to_numpy()
            clf = LogisticRegression(C=0.4, max_iter=300, random_state=seed).fit(X_st, y_lbl)
            c_map = {c: i for i, c in enumerate(clf.classes_)}
            mat = np.zeros((len(clf.classes_), self.n_langs), dtype=np.float64)
            for c_name, ci in c_map.items():
                r_ids = meta_sub.loc[y_lbl == c_name, "r_id"].to_numpy()
                k_c = np.sum(self.M_p[r_ids] * self.M_n[r_ids], axis=0)
                n_c = np.sum(self.M_n[r_ids], axis=0)
                p_ci_glob = (float(np.sum(k_c)) + 5.0 * self.pi_global) / (float(np.sum(n_c)) + 5.0)
                prior_ci = sigmoid(self.mu_vec + 0.7 * (logit(p_ci_glob) - logit(self.pi_global)))
                mat[ci] = (k_c + 12.0 * prior_ci) / (n_c + 12.0)
            return clf, mat

        self.style_clf, self.style_lang_mat = fit_aux_task("art_style")
        self.genre_clf, self.genre_lang_mat = fit_aux_task("genre")

    def predict_all_and_extract(
        self, df_pairs: pd.DataFrame, group_col: str = "painting"
    ) -> tuple[dict[str, np.ndarray], pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
        L = self.n_langs
        s_lang_arr = df_pairs["source_language"].to_numpy()
        s_id_arr = df_pairs["source_language"].map(self.lang_to_id).to_numpy()
        t_id_arr = df_pairs["target_language"].map(self.lang_to_id).to_numpy()
        p_s_arr = df_pairs["source_p_positive"].to_numpy(dtype=np.float64)
        n_s_arr = estimate_source_n(p_s_arr, s_lang_arr, self.median_n).astype(np.float64)

        pi_s = self.pi_vec[s_id_arr]
        pi_t = self.pi_vec[t_id_arr]
        pi_t_off = self.pi_official_vec[t_id_arr]
        mu_s = self.mu_vec[s_id_arr]
        mu_t = self.mu_vec[t_id_arr]

        preds: dict[str, np.ndarray] = {}
        preds["st2_01_uniform_baseline"] = np.full(len(df_pairs), 0.50, dtype=np.float64)
        preds["st2_02_pan_african_prior"] = np.where(
            df_pairs["target_language"].isin(AFRICAN_SET), self.pi_afr, self.pi_global
        )
        preds["st2_03_target_lang_prior"] = pi_t.copy()
        preds["st2_04_laplace_add_one_source"] = (n_s_arr * p_s_arr + 1.0) / (n_s_arr + 2.0)
        preds["st2_05_official_pairwise_linear_blend"] = (
            self.w_official * p_s_arr + (1.0 - self.w_official) * pi_t_off
        )

        tp_s_bb = (n_s_arr * p_s_arr + self.alpha_bb * pi_s) / (n_s_arr + self.alpha_bb)
        preds["st2_06_beta_binomial_shrinkage_pairwise"] = np.clip(
            pi_t + self.beta_bb * (tp_s_bb - pi_s), 0.015, 0.985
        )
        z_s_bb = logit(tp_s_bb) - mu_s
        preds["st2_07_logodds_pairwise_transfer"] = np.clip(
            sigmoid(mu_t + self.gamma_mat[s_id_arr, t_id_arr] * z_s_bb), 0.015, 0.985
        )

        grp_keys = df_pairs[group_col].to_numpy()
        uniq_grps, grp_inv = np.unique(grp_keys, return_inverse=True)
        G = len(uniq_grps)
        grp_to_painting = dict(zip(df_pairs[group_col], df_pairs["painting"]))
        grp_paintings = [grp_to_painting[g] for g in uniq_grps]
        grp_vis_idx = np.array([self.p_to_idx[p] for p in grp_paintings], dtype=np.int64)

        S_obs = np.zeros((G, L), dtype=bool)
        S_p = np.zeros((G, L), dtype=np.float64)
        S_n = np.zeros((G, L), dtype=np.float64)
        S_tp = np.zeros((G, L), dtype=np.float64)
        S_shift = np.zeros((G, L), dtype=np.float64)
        S_z = np.zeros((G, L), dtype=np.float64)
        S_tau2 = np.zeros((G, L), dtype=np.float64)

        tp_s_ms = np.clip((n_s_arr * p_s_arr + 1.5 * pi_s) / (n_s_arr + 1.5), 1e-4, 1.0 - 1e-4)
        S_obs[grp_inv, s_id_arr] = True
        S_p[grp_inv, s_id_arr] = p_s_arr
        S_n[grp_inv, s_id_arr] = n_s_arr
        S_tp[grp_inv, s_id_arr] = tp_s_ms
        S_shift[grp_inv, s_id_arr] = tp_s_ms - pi_s
        S_z[grp_inv, s_id_arr] = logit(tp_s_ms) - mu_s
        S_tau2[grp_inv, s_id_arr] = 1.0 / (n_s_arr * tp_s_ms * (1.0 - tp_s_ms))

        Q_08 = np.zeros((G, L), dtype=np.float64)
        Q_09 = np.zeros((G, L), dtype=np.float64)
        Q_10 = np.zeros((G, L), dtype=np.float64)
        Q_11 = np.zeros((G, L), dtype=np.float64)
        MVN_mean_z = np.zeros((G, L), dtype=np.float64)
        MVN_var_z = np.zeros((G, L), dtype=np.float64)
        Q_12 = np.zeros((G, L), dtype=np.float64)

        r_svd = self.V_svd_lang.shape[1]
        eye_r = np.eye(r_svd, dtype=np.float64) * 1.6

        max_src = int(max(1, np.max(np.sum(S_obs, axis=1))))
        g_src_lang = np.zeros((G, max_src), dtype=np.int64)
        g_src_pad = np.ones((G, max_src), dtype=bool)
        g_src_feat7 = np.zeros((G, max_src, 7), dtype=np.float32)
        g_ms_stats13 = np.zeros((G, 13), dtype=np.float32)

        for g in range(G):
            idx_s = np.flatnonzero(S_obs[g])
            m_s = len(idx_s)
            ps = S_p[g, idx_s]
            tps = np.clip(S_tp[g, idx_s], 1e-5, 1.0 - 1e-5)
            pis = self.pi_vec[idx_s]
            sh_s = S_shift[g, idx_s]
            ns_s = S_n[g, idx_s]
            zs_s = S_z[g, idx_s]
            t2_s = S_tau2[g, idx_s]
            h2s = -(tps * np.log2(tps) + (1.0 - tps) * np.log2(1.0 - tps))

            g_src_lang[g, :m_s] = idx_s
            g_src_pad[g, :m_s] = False
            g_src_feat7[g, :m_s, 0] = ps
            g_src_feat7[g, :m_s, 1] = tps
            g_src_feat7[g, :m_s, 2] = pis
            g_src_feat7[g, :m_s, 3] = sh_s
            g_src_feat7[g, :m_s, 4] = zs_s
            g_src_feat7[g, :m_s, 5] = np.log1p(ns_s)
            g_src_feat7[g, :m_s, 6] = h2s
            g_ms_stats13[g] = [
                m_s,
                np.log1p(m_s),
                np.log1p(np.sum(ns_s)),
                np.mean(ps),
                np.std(ps),
                np.min(ps),
                np.max(ps),
                np.mean(sh_s),
                np.std(sh_s),
                np.min(sh_s),
                np.max(sh_s),
                np.mean(zs_s),
                np.mean(h2s),
            ]

            lam_eq = m_s / (m_s + 1.4)
            Q_08[g] = np.clip(self.pi_vec + lam_eq * np.mean(sh_s), 0.015, 0.985)
            Q_09[g] = np.clip(self.pi_vec + np.sum(ns_s * sh_s) / (np.sum(ns_s) + 6.5), 0.015, 0.985)

            aff_w = (self.corr_mat[idx_s, :] ** 1.5) * np.sqrt(ns_s)[:, None]
            Q_10[g] = np.clip(
                self.pi_vec + np.sum(aff_w * sh_s[:, None], axis=0) / (np.sum(aff_w, axis=0) + 2.8), 0.015, 0.985
            )

            Sig_SS = self.Sigma_mvn[np.ix_(idx_s, idx_s)] + np.diag(t2_s + 1e-4)
            Sig_S_all = self.Sigma_mvn[idx_s, :]
            sol = np.linalg.solve(Sig_SS, Sig_S_all)
            cond_mean = zs_s @ sol
            cond_var = np.maximum(np.diag(self.Sigma_mvn) - np.sum(Sig_S_all * sol, axis=0), 0.02)
            MVN_mean_z[g] = self.mu_vec + cond_mean
            MVN_var_z[g] = cond_var
            Q_11[g] = np.clip(sigmoid(MVN_mean_z[g] / np.sqrt(1.0 + (np.pi / 8.0) * cond_var)), 0.015, 0.985)

            Vs = self.V_svd_lang[idx_s]
            ws_prec = 1.0 / (t2_s + 0.25)
            A_svd = Vs.T @ (ws_prec[:, None] * Vs) + eye_r
            u_g = np.linalg.solve(A_svd, Vs.T @ (ws_prec * zs_s))
            z_svd = self.mu_vec + self.V_svd_lang @ u_g
            Q_12[g] = np.clip(sigmoid(z_svd / 1.08), 0.015, 0.985)

        tr_map_self = {p: i for i, p in enumerate(self.tr_paintings)}

        ov_cnt = S_obs.astype(np.float64) @ self.M_obs.astype(np.float64).T
        dot_z = S_z @ self.M_z.T
        sq_s = (S_z ** 2) @ self.M_obs.astype(np.float64).T
        sq_tr = S_obs.astype(np.float64) @ (self.M_z ** 2).T
        mse_ov = (sq_s + sq_tr - 2.0 * dot_z) / np.maximum(ov_cnt, 1.0)
        sim_mat = np.where(ov_cnt >= 1.0, (ov_cnt / (ov_cnt + 2.5)) * np.exp(-0.9 * mse_ov), 0.0)
        for g, p_name in enumerate(grp_paintings):
            if p_name in tr_map_self:
                sim_mat[g, tr_map_self[p_name]] = 0.0

        k_collab = min(30, sim_mat.shape[1])
        top_c_idx = np.argpartition(-sim_mat, kth=k_collab - 1, axis=1)[:, :k_collab]
        Q_13 = np.zeros((G, L), dtype=np.float64)
        for g in range(G):
            nb = top_c_idx[g]
            w_nb = sim_mat[g, nb]
            w_obs = w_nb[:, None] * self.M_obs[nb].astype(np.float64)
            num_nb = np.sum(w_obs * self.M_shift[nb], axis=0)
            den_nb = np.sum(w_obs, axis=0)
            glob_nb = np.sum(w_nb * self.tr_global_p_shift[nb]) / (np.sum(w_nb) + 1.5)
            sh_13 = (num_nb + 1.8 * glob_nb) / (den_nb + 2.8)
            Q_13[g] = np.clip(self.pi_vec + sh_13, 0.015, 0.985)

        g_vis3 = self.vis_3large[grp_vis_idx]
        g_col = self.color_32d[grp_vis_idx]
        g_v64 = self.v64_scaler.transform(self.vis_svd64.transform(g_vis3))

        c_glob = self.color_glob_ridge.predict(g_col)
        c_lang = np.column_stack(
            [rj.predict(g_col) if rj is not None else np.zeros(G, dtype=np.float64) for rj in self.color_lang_ridges]
        )
        Q_14 = np.clip(sigmoid(self.mu_vec[None, :] + 0.85 * (c_glob[:, None] + 0.45 * c_lang)), 0.015, 0.985)

        v_glob = self.vis_glob_ridge.predict(g_vis3)
        v_lang = np.column_stack(
            [rj.predict(g_v64) if rj is not None else np.zeros(G, dtype=np.float64) for rj in self.vis_lang_ridges]
        )
        Q_15 = np.clip(sigmoid(self.mu_vec[None, :] + 0.88 * (v_glob[:, None] + 0.50 * v_lang)), 0.015, 0.985)

        cos_sim = g_vis3 @ self.tr_vis_3large.T
        for g, p_name in enumerate(grp_paintings):
            if p_name in tr_map_self:
                cos_sim[g, tr_map_self[p_name]] = -1.0
        k_vis = min(25, cos_sim.shape[1])
        top_v_idx = np.argpartition(-cos_sim, kth=k_vis - 1, axis=1)[:, :k_vis]
        Q_16 = np.zeros((G, L), dtype=np.float64)
        for g in range(G):
            nb = top_v_idx[g]
            w_v = np.exp(12.0 * (cos_sim[g, nb] - np.max(cos_sim[g, nb])))
            w_obs = w_v[:, None] * self.M_obs[nb].astype(np.float64)
            num_v = np.sum(w_obs * self.M_shift[nb], axis=0)
            den_v = np.sum(w_obs, axis=0)
            glob_v = np.sum(w_v * self.tr_global_p_shift[nb]) / (np.sum(w_v) + 1e-8)
            Q_16[g] = np.clip(self.pi_vec + (num_v + 2.5 * glob_v) / (den_v + 3.5), 0.015, 0.985)

        vis_in_g = np.concatenate([g_v64, g_col], axis=1).astype(np.float32)
        with torch.no_grad():
            xg_t = torch.tensor(vis_in_g, dtype=torch.float32, device=self.device)
            xg_rep = xg_t.unsqueeze(1).expand(G, L, vis_in_g.shape[1]).reshape(G * L, -1)
            lg_rep = torch.arange(L, device=self.device).unsqueeze(0).expand(G, L).reshape(G * L)
            rg_rep = torch.tensor(self.lang_reg_ids, dtype=torch.long, device=self.device).unsqueeze(0).expand(G, L).reshape(G * L)
            emo8_probs = F.softmax(self.emo8_model(xg_rep, lg_rep, rg_rep), dim=-1).cpu().numpy().reshape(G, L, 8)
        vis_pos_emo8 = np.clip(np.sum(emo8_probs[:, :, POS_EMO_IDX], axis=-1), 0.03, 0.97)
        emo8_ent = -np.sum(emo8_probs * np.log2(np.maximum(emo8_probs, 1e-8)), axis=-1) / 3.0

        Q_20 = np.zeros((G, L), dtype=np.float64)
        for g in range(G):
            idx_s = np.flatnonzero(S_obs[g])
            surp_s = logit(S_tp[g, idx_s]) - logit(vis_pos_emo8[g, idx_s])
            e_norm = emo8_probs[g] / np.maximum(np.linalg.norm(emo8_probs[g], axis=-1, keepdims=True), 1e-8)
            e_sim = np.maximum(e_norm[idx_s] @ e_norm.T, 0.1) * np.sqrt(S_n[g, idx_s])[:, None]
            trans_surp = np.sum(e_sim * surp_s[:, None], axis=0) / (np.sum(e_sim, axis=0) + 2.2)
            Q_20[g] = np.clip(sigmoid(logit(vis_pos_emo8[g]) + 0.82 * trans_surp), 0.015, 0.985)

        p_style = self.style_clf.predict_proba(vis_in_g) @ self.style_lang_mat
        p_genre = self.genre_clf.predict_proba(vis_in_g) @ self.genre_lang_mat
        z_stilts_vis = 0.55 * logit(p_style) + 0.45 * logit(p_genre)
        Q_21 = np.zeros((G, L), dtype=np.float64)
        for g in range(G):
            idx_s = np.flatnonzero(S_obs[g])
            surp_st = logit(S_tp[g, idx_s]) - z_stilts_vis[g, idx_s]
            w_st = (self.corr_mat[idx_s, :] ** 1.2) * np.sqrt(S_n[g, idx_s])[:, None]
            Q_21[g] = np.clip(
                sigmoid(z_stilts_vis[g] + np.sum(w_st * surp_st[:, None], axis=0) / (np.sum(w_st, axis=0) + 2.6)),
                0.015,
                0.985,
            )

        preds["st2_08_multisource_equal_shift"] = Q_08[grp_inv, t_id_arr]
        preds["st2_09_multisource_annotator_n_weighted"] = Q_09[grp_inv, t_id_arr]
        preds["st2_10_multisource_pearson_affinity_matrix"] = Q_10[grp_inv, t_id_arr]
        preds["st2_11_gaussian_process_ledoit_wolf_mvn"] = Q_11[grp_inv, t_id_arr]
        preds["st2_12_svd_low_rank_matrix_completion"] = Q_12[grp_inv, t_id_arr]
        preds["st2_13_collaborative_painting_knn"] = Q_13[grp_inv, t_id_arr]
        preds["st2_14_vision_only_color32d_ridge"] = Q_14[grp_inv, t_id_arr]
        preds["st2_15_vision_only_3large_svd_ridge"] = Q_15[grp_inv, t_id_arr]
        preds["st2_16_visual_knn_painting_retriever"] = Q_16[grp_inv, t_id_arr]
        preds["st2_20_hierarchical_8emotions_kl_bridge"] = Q_20[grp_inv, t_id_arr]
        preds["st2_21_stilts_art_style_genre_bridge"] = Q_21[grp_inv, t_id_arr]

        pt_code = grp_inv * L + t_id_arr
        uniq_pt, pt_first_idx, pt_inv = np.unique(pt_code, return_index=True, return_inverse=True)
        pt_mult = np.bincount(pt_inv).astype(np.float32)
        U = len(uniq_pt)
        u_g_id = uniq_pt // L
        u_t_id = uniq_pt % L

        pt_df = pd.DataFrame(
            {
                "grp_key": uniq_grps[u_g_id],
                "painting": [grp_paintings[g] for g in u_g_id],
                "target_language": [self.all_langs[t] for t in u_t_id],
                "t_id": u_t_id,
                "mult": pt_mult,
            }
        )
        if "k_target" in df_pairs.columns:
            pt_df["k_target"] = df_pairs["k_target"].to_numpy()[pt_first_idx]
            pt_df["n_target"] = df_pairs["n_target"].to_numpy()[pt_first_idx]
            pt_df["p_target"] = df_pairs["p_target"].to_numpy()[pt_first_idx]

        src_lang_tok = g_src_lang[u_g_id]
        src_pad_mask = g_src_pad[u_g_id]
        src_feat_tok = np.zeros((U, max_src, 8), dtype=np.float32)
        src_feat_tok[:, :, :7] = g_src_feat7[u_g_id]
        corrs_ut = self.corr_mat[src_lang_tok, u_t_id[:, None]].astype(np.float32)
        src_feat_tok[:, :, 7] = np.where(src_pad_mask, 0.0, corrs_ut)

        max_corrs = np.max(np.where(src_pad_mask, -np.inf, corrs_ut), axis=1)
        max_corrs = np.where(np.isfinite(max_corrs), max_corrs, 0.35)
        valid_cnt = np.maximum(np.sum(~src_pad_mask, axis=1), 1)
        mean_corrs = np.sum(np.where(src_pad_mask, 0.0, corrs_ut), axis=1) / valid_cnt
        ms_stats = np.column_stack([g_ms_stats13[u_g_id], max_corrs, mean_corrs]).astype(np.float32)

        est_logits = np.column_stack(
            [
                self.mu_vec[u_t_id],
                self.pi_vec[u_t_id],
                logit(Q_08[u_g_id, u_t_id]),
                logit(Q_09[u_g_id, u_t_id]),
                logit(Q_10[u_g_id, u_t_id]),
                logit(Q_11[u_g_id, u_t_id]),
                MVN_mean_z[u_g_id, u_t_id],
                MVN_var_z[u_g_id, u_t_id],
                logit(Q_12[u_g_id, u_t_id]),
                logit(Q_13[u_g_id, u_t_id]),
                logit(Q_14[u_g_id, u_t_id]),
                logit(Q_15[u_g_id, u_t_id]),
                logit(Q_16[u_g_id, u_t_id]),
                logit(Q_20[u_g_id, u_t_id]),
                logit(Q_21[u_g_id, u_t_id]),
                logit(vis_pos_emo8[u_g_id, u_t_id]),
                emo8_ent[u_g_id, u_t_id],
                z_stilts_vis[u_g_id, u_t_id],
                np.abs(logit(Q_15[u_g_id, u_t_id]) - logit(Q_11[u_g_id, u_t_id])),
            ]
        ).astype(np.float32)

        reg_ids = self.lang_reg_ids[u_t_id]
        lang_oh = np.eye(L, dtype=np.float32)[u_t_id]
        reg_oh = np.eye(5, dtype=np.float32)[reg_ids]

        pack = {
            "est_logits": est_logits,
            "ms_stats": ms_stats,
            "v64": g_v64[u_g_id].astype(np.float32),
            "color": g_col[u_g_id].astype(np.float32),
            "emo8_p": emo8_probs[u_g_id, u_t_id].astype(np.float32),
            "lang_oh": lang_oh,
            "reg_oh": reg_oh,
            "t_id": u_t_id.astype(np.int64),
            "reg_id": reg_ids.astype(np.int64),
            "anchor_logit": logit(Q_11[u_g_id, u_t_id]).astype(np.float32),
            "mu_t": self.mu_vec[u_t_id].astype(np.float32),
            "src_lang_tok": src_lang_tok,
            "src_feat_tok": src_feat_tok,
            "src_pad_mask": src_pad_mask,
        }
        return preds, pt_df, pt_inv, pack


def calibrate_platt_oof(
    raw_q: np.ndarray, k: np.ndarray, n: np.ndarray, w: np.ndarray, l2_ab: float = 0.04
) -> tuple[float, float]:
    if len(raw_q) < 10:
        return 1.0, 0.0
    z = logit(np.clip(raw_q, 0.005, 0.995))
    p = k / n

    def obj(ab: np.ndarray) -> float:
        a, b = float(ab[0]), float(ab[1])
        qc = np.clip(sigmoid(a * z + b), 0.01, 0.99)
        ll = -(p * np.log2(qc) + (1.0 - p) * np.log2(1.0 - qc))
        return float(np.sum(w * ll) / np.sum(w)) + l2_ab * ((a - 1.0) ** 2) + l2_ab * (b ** 2)

    res = opt.minimize(obj, x0=np.array([1.0, 0.0]), bounds=[(0.5, 1.8), (-0.6, 0.6)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def combined_neural_loss(logits: torch.Tensor, p_true: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    q = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
    w_sum = weights.sum().clamp_min(1e-8)
    ll_bits = -(p_true * torch.log2(q) + (1.0 - p_true) * torch.log2(1.0 - q))
    loss_ll = (weights * ll_bits).sum() / w_sum

    q_mean = (weights * q).sum() / w_sum
    p_mean = (weights * p_true).sum() / w_sum
    dq = q - q_mean
    dp = p_true - p_mean
    cov = (weights * dq * dp).sum()
    denom = torch.sqrt(((weights * dq * dq).sum() + 1e-8) * ((weights * dp * dp).sum() + 1e-8))
    pearson = cov / denom

    m = 0.5 * (p_true + q)
    p_safe = p_true.clamp(1e-6, 1.0 - 1e-6)
    kl_p = torch.where(p_true > 1e-6, p_true * torch.log2(p_safe / m), torch.zeros_like(p_true)) + torch.where(
        p_true < 1.0 - 1e-6, (1.0 - p_true) * torch.log2((1.0 - p_safe) / (1.0 - m)), torch.zeros_like(p_true)
    )
    kl_q = q * torch.log2(q / m) + (1.0 - q) * torch.log2((1.0 - q) / (1.0 - m))
    jsd = (weights * 0.5 * (kl_p + kl_q)).sum() / w_sum
    return loss_ll + 0.12 * (1.0 - pearson) + 0.08 * jsd


def rdrop_kl_bits(logits1: torch.Tensor, logits2: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    q1 = torch.sigmoid(logits1).clamp(1e-5, 1.0 - 1e-5)
    q2 = torch.sigmoid(logits2).clamp(1e-5, 1.0 - 1e-5)
    kl12 = q1 * torch.log2(q1 / q2) + (1.0 - q1) * torch.log2((1.0 - q1) / (1.0 - q2))
    kl21 = q2 * torch.log2(q2 / q1) + (1.0 - q2) * torch.log2((1.0 - q2) / (1.0 - q1))
    return (weights * 0.5 * (kl12 + kl21)).sum() / weights.sum().clamp_min(1e-8)


class ResidualMLPNet(nn.Module):
    def __init__(self, d_x: int, n_langs: int):
        super().__init__()
        self.l_emb = nn.Embedding(n_langs, 24)
        self.r_emb = nn.Embedding(5, 8)
        nn.init.normal_(self.l_emb.weight, std=0.05)
        nn.init.normal_(self.r_emb.weight, std=0.05)
        self.in_proj = nn.Sequential(nn.Linear(d_x + 32, 192), nn.LayerNorm(192), nn.GELU())
        self.blk1 = nn.Sequential(
            nn.Linear(192, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.25), nn.Linear(192, 192)
        )
        self.blk2 = nn.Sequential(
            nn.Linear(192, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.25), nn.Linear(192, 192)
        )
        self.head = nn.Linear(192, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        h = torch.cat([batch["x_full"], self.l_emb(batch["t_id"]), self.r_emb(batch["reg_id"])], dim=-1)
        h = self.in_proj(h)
        h = h + 0.5 * self.blk1(h)
        h = h + 0.5 * self.blk2(h)
        return batch["anchor"] + self.head(h).squeeze(-1)


class GatedMultimodalGMUNet(nn.Module):
    def __init__(self, d_src: int, d_vis: int, n_langs: int):
        super().__init__()
        self.l_emb = nn.Embedding(n_langs, 24)
        self.r_emb = nn.Embedding(5, 8)
        nn.init.normal_(self.l_emb.weight, std=0.05)
        nn.init.normal_(self.r_emb.weight, std=0.05)
        self.src_enc = nn.Sequential(
            nn.Linear(d_src + 32, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.22), nn.Linear(128, 128), nn.Tanh()
        )
        self.vis_enc = nn.Sequential(
            nn.Linear(d_vis + 32, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.22), nn.Linear(128, 128), nn.Tanh()
        )
        self.gate = nn.Linear(256 + 3, 128)
        self.head = nn.Sequential(nn.LayerNorm(128), nn.Dropout(0.20), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        lre = torch.cat([self.l_emb(batch["t_id"]), self.r_emb(batch["reg_id"])], dim=-1)
        hs = self.src_enc(torch.cat([batch["x_src"], lre], dim=-1))
        hv = self.vis_enc(torch.cat([batch["x_vis"], lre], dim=-1))
        z = torch.sigmoid(self.gate(torch.cat([hs, hv, batch["x_unc"]], dim=-1)))
        h = z * hs + (1.0 - z) * hv
        return batch["mu_t"] + self.head(h).squeeze(-1)


class FiLMCulturalColorNet(nn.Module):
    def __init__(self, d_src: int, d_cond: int, n_langs: int):
        super().__init__()
        self.l_emb = nn.Embedding(n_langs, 24)
        self.r_emb = nn.Embedding(5, 12)
        nn.init.normal_(self.l_emb.weight, std=0.05)
        nn.init.normal_(self.r_emb.weight, std=0.05)
        self.cond_net = nn.Sequential(
            nn.Linear(d_cond + 36, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.20), nn.Linear(128, 256 * 2)
        )
        self.fc1 = nn.Linear(d_src, 128)
        self.ln1 = nn.LayerNorm(128)
        self.fc2 = nn.Linear(128, 128)
        self.ln2 = nn.LayerNorm(128)
        self.drop = nn.Dropout(0.22)
        self.head = nn.Linear(128, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        c_in = torch.cat([batch["x_vis"], self.l_emb(batch["t_id"]), self.r_emb(batch["reg_id"])], dim=-1)
        gb1, gb2 = self.cond_net(c_in).chunk(2, dim=-1)
        g1, b1 = gb1.chunk(2, dim=-1)
        g2, b2 = gb2.chunk(2, dim=-1)
        h1 = F.gelu((1.0 + 0.3 * torch.tanh(g1)) * self.ln1(self.fc1(batch["x_src"])) + b1)
        h1 = self.drop(h1)
        h2 = F.gelu((1.0 + 0.3 * torch.tanh(g2)) * self.ln2(self.fc2(h1)) + b2) + h1
        return batch["anchor"] + self.head(self.drop(h2)).squeeze(-1)


class SetTransformerCrossAttnGMUNet(nn.Module):
    def __init__(self, d_vis: int, d_cf: int, n_langs: int):
        super().__init__()
        self.l_emb = nn.Embedding(n_langs, 32)
        self.r_emb = nn.Embedding(5, 8)
        nn.init.normal_(self.l_emb.weight, std=0.05)
        nn.init.normal_(self.r_emb.weight, std=0.05)
        self.tok_proj = nn.Sequential(nn.Linear(32 + 8, 96), nn.LayerNorm(96), nn.GELU())
        self.self_attn = nn.MultiheadAttention(embed_dim=96, num_heads=4, dropout=0.15, batch_first=True)
        self.ln_sa = nn.LayerNorm(96)
        self.q_proj = nn.Sequential(nn.Linear(32 + 8 + 1 + d_vis, 96), nn.LayerNorm(96), nn.GELU())
        self.cross_attn = nn.MultiheadAttention(embed_dim=96, num_heads=4, dropout=0.15, batch_first=True)
        self.ln_ca = nn.LayerNorm(96)
        self.vis_cf_enc = nn.Sequential(
            nn.Linear(d_vis + d_cf + 40, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.20), nn.Linear(96, 96), nn.Tanh()
        )
        self.gmu_gate = nn.Linear(192 + 3, 96)
        self.head = nn.Sequential(nn.LayerNorm(96), nn.Dropout(0.20), nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        tok = self.tok_proj(torch.cat([self.l_emb(batch["src_l"]), batch["src_f"]], dim=-1))
        mask = batch["src_mask"]
        if mask.all(dim=1).any():
            mask = mask.clone()
            mask[mask.all(dim=1), 0] = False
        sa_out, _ = self.self_attn(tok, tok, tok, key_padding_mask=mask, need_weights=False)
        tok = self.ln_sa(tok + 0.5 * torch.nan_to_num(sa_out, nan=0.0))

        te = self.l_emb(batch["t_id"])
        re = self.r_emb(batch["reg_id"])
        q = self.q_proj(torch.cat([te, re, batch["mu_t"].unsqueeze(-1), batch["x_vis"]], dim=-1)).unsqueeze(1)
        ca_out, _ = self.cross_attn(q, tok, tok, key_padding_mask=mask, need_weights=False)
        h_set = torch.tanh(self.ln_ca(q + torch.nan_to_num(ca_out, nan=0.0)).squeeze(1))

        h_vcf = self.vis_cf_enc(torch.cat([batch["x_vis"], batch["x_src"], te, re], dim=-1))
        z = torch.sigmoid(self.gmu_gate(torch.cat([h_set, h_vcf, batch["x_unc"]], dim=-1)))
        h = z * h_set + (1.0 - z) * h_vcf
        return batch["anchor"] + self.head(h).squeeze(-1)


def pack_to_gpu_tensors(
    pack: dict[str, np.ndarray], scaler_dict: dict[str, StandardScaler], device: torch.device
) -> dict[str, torch.Tensor]:
    x_src_raw = np.concatenate([pack["est_logits"], pack["ms_stats"]], axis=1)
    x_vis_raw = np.concatenate([pack["v64"], pack["color"], pack["emo8_p"], pack["est_logits"][:, 10:18]], axis=1)
    x_src = scaler_dict["src"].transform(x_src_raw).astype(np.float32)
    x_vis = scaler_dict["vis"].transform(x_vis_raw).astype(np.float32)
    x_full = np.concatenate([x_src, x_vis], axis=1)
    x_unc = np.column_stack([pack["ms_stats"][:, 1], pack["est_logits"][:, 7], pack["est_logits"][:, 18]]).astype(
        np.float32
    )
    return {
        "x_src": torch.tensor(x_src, dtype=torch.float32, device=device),
        "x_vis": torch.tensor(x_vis, dtype=torch.float32, device=device),
        "x_full": torch.tensor(x_full, dtype=torch.float32, device=device),
        "x_unc": torch.tensor(x_unc, dtype=torch.float32, device=device),
        "t_id": torch.tensor(pack["t_id"], dtype=torch.long, device=device),
        "reg_id": torch.tensor(pack["reg_id"], dtype=torch.long, device=device),
        "anchor": torch.tensor(pack["anchor_logit"], dtype=torch.float32, device=device),
        "mu_t": torch.tensor(pack["mu_t"], dtype=torch.float32, device=device),
        "src_l": torch.tensor(pack["src_lang_tok"], dtype=torch.long, device=device),
        "src_f": torch.tensor(pack["src_feat_tok"], dtype=torch.float32, device=device),
        "src_mask": torch.tensor(pack["src_pad_mask"], dtype=torch.bool, device=device),
    }


def slice_gpu_batch(gpu_d: dict[str, torch.Tensor], idx: torch.Tensor) -> dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in gpu_d.items()}


@torch.no_grad()
def predict_neural_probs(model: nn.Module, gpu_d: dict[str, torch.Tensor], bs: int = 4096) -> np.ndarray:
    model.eval()
    n_tot = len(gpu_d["t_id"])
    if n_tot == 0:
        return np.empty(0, dtype=np.float64)
    out = np.empty(n_tot, dtype=np.float64)
    for b0 in range(0, n_tot, bs):
        b1 = min(n_tot, b0 + bs)
        sub = {k: v[b0:b1] for k, v in gpu_d.items()}
        logits = model(sub)
        out[b0:b1] = torch.sigmoid(logits).clamp(0.015, 0.985).cpu().numpy()
    return out


def train_neural_fold(
    model: nn.Module,
    tr_gpu: dict[str, torch.Tensor],
    tr_idx: torch.Tensor,
    va_idx: torch.Tensor,
    p_all: torch.Tensor,
    w_all: torch.Tensor,
    all_langs: list[str],
    seen_lang_mask: np.ndarray,
    seen_reg_mask: np.ndarray,
    epochs: int = 14,
    lr: float = 1.6e-3,
    rdrop_alpha: float = 0.22,
    ema_decay: float = 0.99,
    anchor_state: dict[str, torch.Tensor] | None = None,
    anchor_l2: float = 0.0,
) -> nn.Module:
    ema_model = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    bs = min(1024, max(128, len(tr_idx) // 4))
    best_loss = float("inf")
    best_state = copy.deepcopy(ema_model.state_dict())

    for _ in range(epochs):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=tr_idx.device)]
        for b0 in range(0, len(perm), bs):
            b_idx = perm[b0 : b0 + bs]
            batch = slice_gpu_batch(tr_gpu, b_idx)
            wb = w_all[b_idx]
            pb = p_all[b_idx]

            l1 = model(batch)
            l2 = model(batch)
            loss = 0.5 * (combined_neural_loss(l1, pb, wb) + combined_neural_loss(l2, pb, wb))
            loss = loss + rdrop_alpha * rdrop_kl_bits(l1, l2, wb)
            if anchor_state is not None and anchor_l2 > 0.0:
                reg_pen = sum((p - anchor_state[name]).pow(2).sum() for name, p in model.named_parameters())
                loss = loss + anchor_l2 * reg_pen

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            with torch.no_grad():
                for ep, mp in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(ema_decay).add_(mp.data, alpha=1.0 - ema_decay)
        scheduler.step()

        if anchor_state is None:
            impute_unseen_embeddings(ema_model, seen_lang_mask, all_langs, seen_reg_mask)
        ema_model.eval()
        if len(va_idx) > 0:
            with torch.no_grad():
                va_logits = ema_model(slice_gpu_batch(tr_gpu, va_idx))
                va_loss = float(combined_neural_loss(va_logits, p_all[va_idx], w_all[va_idx]).item())
                if va_loss < best_loss:
                    best_loss = va_loss
                    best_state = copy.deepcopy(ema_model.state_dict())
        else:
            best_state = copy.deepcopy(ema_model.state_dict())

    ema_model.load_state_dict(best_state)
    if anchor_state is None:
        impute_unseen_embeddings(ema_model, seen_lang_mask, all_langs, seen_reg_mask)
    ema_model.eval()
    return ema_model


def fit_simplex_ensemble(
    Q_mat: np.ndarray,
    p_true: np.ndarray,
    w_sample: np.ndarray,
    l2_reg: float = 0.02,
    w_prior: np.ndarray | None = None,
) -> np.ndarray:
    M = Q_mat.shape[1]
    if w_prior is None:
        w_prior = np.full(M, 1.0 / M, dtype=np.float64)
    if len(Q_mat) < 10:
        return w_prior.copy()

    def obj(w: np.ndarray) -> float:
        q = np.clip(Q_mat @ w, 0.01, 0.99)
        ll = -(p_true * np.log2(q) + (1.0 - p_true) * np.log2(1.0 - q))
        loss_ll = float(np.sum(w_sample * ll) / np.sum(w_sample))
        qm = np.sum(w_sample * q) / np.sum(w_sample)
        pm = np.sum(w_sample * p_true) / np.sum(w_sample)
        dq, dp = q - qm, p_true - pm
        denom = np.sqrt((np.sum(w_sample * dq * dq) + 1e-12) * (np.sum(w_sample * dp * dp) + 1e-12))
        r = float(np.sum(w_sample * dq * dp) / denom)
        return loss_ll + 0.03 * (1.0 - r) + l2_reg * float(np.sum((w - w_prior) ** 2))

    res = opt.minimize(
        obj,
        x0=w_prior.copy(),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * M,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"maxiter": 250, "ftol": 1e-8},
    )
    w_opt = np.maximum(res.x, 0.0)
    s_w = float(np.sum(w_opt))
    return (w_opt / s_w) if s_w > 0.0 else w_prior.copy()


def write_submission_bundle(
    dev_test_raw: pd.DataFrame,
    pred_probs: np.ndarray,
    csv_path: Path,
    zip_path: Path,
) -> None:
    sub = dev_test_raw[["painting", "source_language", "target_language"]].copy()
    sub["p_positive"] = np.clip(np.asarray(pred_probs, dtype=np.float64), 0.01, 0.99).round(6)
    assert len(sub) == len(dev_test_raw), "Submission row count mismatch!"
    assert not sub["p_positive"].isna().any(), "NaN found in p_positive!"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(csv_path, index=False)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname="predictions.csv")


def write_leaderboard_files(
    model_order: list[tuple[str, str]],
    eval_preds: dict[str, np.ndarray],
    eval_df: pd.DataFrame,
    tr_oof_afr_metrics: dict[str, dict[str, float]],
    ensemble_weights_info: dict[str, float],
    elapsed_sec: float,
) -> dict[str, object]:
    afr_mask = eval_df["target_language"].isin(AFRICAN_SET).to_numpy()
    sub_df = eval_df[afr_mask].reset_index(drop=True)
    k_all = sub_df["k_target"].to_numpy(dtype=np.float64)
    n_all = sub_df["n_target"].to_numpy(dtype=np.float64)
    t_langs = sub_df["target_language"].to_numpy()
    t_regs = np.array([LANG_TO_REGION[l] for l in t_langs])

    records = []
    for m_id, fam_name in model_order:
        q_m = eval_preds[m_id][afr_mask]
        glob_m = compute_metrics(q_m, k_all, n_all)
        reg_m = {}
        for r_name in REGIONS:
            rm = t_regs == r_name
            reg_m[r_name] = compute_metrics(q_m[rm], k_all[rm], n_all[rm])
        lang_m = {}
        for l_name in AFRICAN_11:
            lm = t_langs == l_name
            lang_m[l_name] = compute_metrics(q_m[lm], k_all[lm], n_all[lm])
        rec_entry: dict[str, object] = {
            "model_id": m_id,
            "family": fam_name,
            "overall_african_11": glob_m,
            "train_oof_african_11": tr_oof_afr_metrics.get(m_id, {}),
            "by_region": reg_m,
            "by_language": lang_m,
        }
        records.append(rec_entry)

    records_sorted = sorted(records, key=lambda x: x["overall_african_11"]["log_loss_bits"])
    for rank, rec in enumerate(records_sorted, start=1):
        rec["rank"] = rank

    json_payload = {
        "task": "SemEval-2027 Task 12 (ArtEmotion-28) - Subtask 2 (Cross-Cultural Sentiment Divergence)",
        "focus": "11 African Target Languages across 4 Regions",
        "protocol": "Strict Painting-Disjoint Train/Val + 5-Fold GroupKFold(painting) OOF for Ensembles/Calibration",
        "n_eval_african_pairs": int(len(sub_df)),
        "n_eval_paintings": int(sub_df["painting"].nunique()),
        "runtime_seconds": round(elapsed_sec, 2),
        "champion_model": records_sorted[0]["model_id"],
        "champion_metrics": records_sorted[0]["overall_african_11"],
        "ensemble_top_weights": ensemble_weights_info,
        "leaderboard": records_sorted,
    }
    json_path = OUT_DIR / "leaderboard_st2_african11.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    lines = [
        "# SemEval-2027 Task 12 — Subtask 2 (ST2) Benchmark Leaderboard: 11 African Languages",
        "",
        f"- **Evaluation Pairs (11 African Target Languages)**: `{len(sub_df):,}` pairs across `{sub_df['painting'].nunique()}` validation paintings (strictly disjoint from `1,572` training paintings).",
        "- **Zero-Leakage Protocol**: Base models (`01..26`) trained strictly on `train` split; Super-Ensembles & Calibration (`27..28`) fit strictly Out-Of-Fold via `5-Fold GroupKFold(painting)` on `train` with zero access to `val`.",
        f"- **Total Runtime**: `{elapsed_sec:.1f}s` on NVIDIA L40S GPU + Xeon Gold CPUs.",
        "",
        "## 1. Global Leaderboard (28 Approaches Ranked by Official Log Loss in Bits/Annotator)",
        "",
        "| Rank | Model ID | Family | Log Loss (bits) ↓ | JSD (bits) ↓ | Pearson r ↑ | North (bits) | West (bits) | East (bits) | South (bits) |",
        "|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rec in records_sorted:
        ov = rec["overall_african_11"]
        br = rec["by_region"]
        lines.append(
            f"| {rec['rank']} | `{rec['model_id']}` | {rec['family']} | **{ov['log_loss_bits']:.4f}** | "
            f"{ov['jsd']:.4f} | {ov['pearson_r']:.4f} | {br['North Africa']['log_loss_bits']:.4f} | "
            f"{br['West Africa']['log_loss_bits']:.4f} | {br['East Africa']['log_loss_bits']:.4f} | "
            f"{br['South Africa']['log_loss_bits']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Regional Breakdown (Champion vs Key Family Representatives)",
            "",
            "| Region | Languages | N Pairs | Official Blend (`st2_05`) | MVN GP (`st2_11`) | HistGBDT (`st2_18`) | SetTransf (`st2_25`) | RegSpec (`st2_26`) | Champion (`st2_28`) | Champion Pearson r |",
            "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    by_id = {r["model_id"]: r for r in records}
    for r_name, r_langs in REGIONS.items():
        npairs = by_id["st2_28_champion_super_ensemble_african11"]["by_region"][r_name]["n_pairs"]
        c_rec = by_id["st2_28_champion_super_ensemble_african11"]["by_region"][r_name]
        lines.append(
            f"| **{r_name}** | {', '.join(r_langs)} | {npairs} | "
            f"{by_id['st2_05_official_pairwise_linear_blend']['by_region'][r_name]['log_loss_bits']:.4f} | "
            f"{by_id['st2_11_gaussian_process_ledoit_wolf_mvn']['by_region'][r_name]['log_loss_bits']:.4f} | "
            f"{by_id['st2_18_hist_gbdt_multimodal']['by_region'][r_name]['log_loss_bits']:.4f} | "
            f"{by_id['st2_25_neural_set_transformer_cross_attn']['by_region'][r_name]['log_loss_bits']:.4f} | "
            f"{by_id['st2_26_regional_african_specialists_4regions']['by_region'][r_name]['log_loss_bits']:.4f} | "
            f"**{c_rec['log_loss_bits']:.4f}** | **{c_rec['pearson_r']:.4f}** |"
        )

    lines.extend(
        [
            "",
            "## 3. Per-Language Detailed Performance Across All 11 African Languages",
            "",
            "| Language | Region | N Pairs | Prior (`st2_03`) | Official (`st2_05`) | MVN (`st2_11`) | Vision3L (`st2_15`) | 8EmoBridge (`st2_20`) | RegSpec (`st2_26`) | Champion (`st2_28`) Bits ↓ | Champion JSD ↓ | Champion Pearson r ↑ |",
            "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for l_name in AFRICAN_11:
        reg = LANG_TO_REGION[l_name]
        c_l = by_id["st2_28_champion_super_ensemble_african11"]["by_language"][l_name]
        lines.append(
            f"| **{l_name}** | {reg} | {c_l['n_pairs']} | "
            f"{by_id['st2_03_target_lang_prior']['by_language'][l_name]['log_loss_bits']:.4f} | "
            f"{by_id['st2_05_official_pairwise_linear_blend']['by_language'][l_name]['log_loss_bits']:.4f} | "
            f"{by_id['st2_11_gaussian_process_ledoit_wolf_mvn']['by_language'][l_name]['log_loss_bits']:.4f} | "
            f"{by_id['st2_15_vision_only_3large_svd_ridge']['by_language'][l_name]['log_loss_bits']:.4f} | "
            f"{by_id['st2_20_hierarchical_8emotions_kl_bridge']['by_language'][l_name]['log_loss_bits']:.4f} | "
            f"{by_id['st2_26_regional_african_specialists_4regions']['by_language'][l_name]['log_loss_bits']:.4f} | "
            f"**{c_l['log_loss_bits']:.4f}** | {c_l['jsd']:.4f} | **{c_l['pearson_r']:.4f}** |"
        )

    lines.extend(["", "## 4. Chronological Summary of All 28 Implemented Models", ""])
    lines.append("| # | Model ID | Family | Train OOF Bits ↓ | Val Log Loss (bits) ↓ | Val JSD (bits) ↓ | Val Pearson r ↑ |")
    lines.append("|---:|:---|:---|---:|---:|---:|---:|")
    for idx_m, (m_id, fam_name) in enumerate(model_order, start=1):
        ov = by_id[m_id]["overall_african_11"]
        tr_oof_ll = tr_oof_afr_metrics.get(m_id, {}).get("log_loss_bits", float("nan"))
        tr_str = f"{tr_oof_ll:.4f}" if np.isfinite(tr_oof_ll) else "N/A"
        lines.append(
            f"| {idx_m:02d} | `{m_id}` | {fam_name} | {tr_str} | {ov['log_loss_bits']:.4f} | {ov['jsd']:.4f} | {ov['pearson_r']:.4f} |"
        )

    md_path = OUT_DIR / "leaderboard_st2_african11.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[Saved] {md_path} and {json_path}")
    return json_payload


def main() -> None:
    t0 = time.time()
    seed_everything(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Init] Device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    train_shares, train_shares_all, val_shares, train_emo8, tr_meta, painting_to_img, all_langs = load_annotations()
    train_paintings_set = set(train_shares_all["painting"].unique())
    vis_cache = load_visual_caches(painting_to_img, train_paintings_set)

    dev_test_raw = pd.read_csv("phase_inputs/dev/st2_test.csv")
    dev_test = dev_test_raw.copy()
    dev_test["painting"] = dev_test["painting"].astype(str).str.strip()
    dev_test["source_language"] = (
        dev_test["source_language"]
        .astype(str)
        .str.strip()
        .replace({"arabic": "Arabic", "chinese": "Chinese", "english": "English"})
    )
    dev_test["target_language"] = (
        dev_test["target_language"]
        .astype(str)
        .str.strip()
        .replace({"arabic": "Arabic", "chinese": "Chinese", "english": "English"})
    )
    all_langs = sorted(
        set(all_langs) | set(dev_test["source_language"].unique()) | set(dev_test["target_language"].unique())
    )
    n_langs = len(all_langs)

    src_per_p = dev_test.groupby("painting")["source_language"].nunique().to_numpy()
    tgt_per_p = dev_test.groupby("painting")["target_language"].nunique().to_numpy()
    overlap_st = sum(
        len(set(g["source_language"]) & set(g["target_language"])) for _, g in dev_test.groupby("painting")
    )
    print(
        f"[TestSpec] st2_test rows={len(dev_test)}, unique_paintings={dev_test['painting'].nunique()}, "
        f"sources/painting={src_per_p.min()}..{src_per_p.max()} (mean={src_per_p.mean():.1f}), "
        f"targets/painting={tgt_per_p.min()}..{tgt_per_p.max()}, src_tgt_overlap={overlap_st}"
    )

    merged_eval = dev_test.merge(
        val_shares[["painting", "language", "k", "n", "p"]],
        left_on=["painting", "target_language"],
        right_on=["painting", "language"],
        how="left",
    ).rename(columns={"k": "k_target", "n": "n_target", "p": "p_target"})
    valid_eval_mask = merged_eval["k_target"].notna().to_numpy()
    match_ratio = float(np.mean(valid_eval_mask))
    print(f"[EvalMatch] dev/st2_test.csv match rate with val_shares = {match_ratio * 100:.2f}%")

    use_dev_slice_for_eval = match_ratio > 0.50
    if use_dev_slice_for_eval:
        eval_df = merged_eval[valid_eval_mask].reset_index(drop=True)
    else:
        eval_df = build_train_episodes(val_shares, src_per_p, n_repeats=2, seed=SEED + 7)
    assert len(set(eval_df["painting"]) & train_paintings_set) == 0, "Train/Val painting overlap detected!"

    print("[Step 1/5] Generating painting-disjoint 5-Fold Train OOF features & fitting Full-Train BaseST2Engine...")
    tr_episodes = build_train_episodes(train_shares, src_per_p, n_repeats=4, seed=SEED)
    gkf_tr = GroupKFold(n_splits=5)

    full_engine = BaseST2Engine(all_langs, vis_cache, device).fit(
        train_shares, train_shares_all, train_emo8, tr_meta, seed=SEED
    )
    dev_preds, dev_pt_df, dev_pt_inv, dev_pack = full_engine.predict_all_and_extract(dev_test, group_col="painting")

    if use_dev_slice_for_eval:
        eval_preds: dict[str, np.ndarray] = {k: v[valid_eval_mask].copy() for k, v in dev_preds.items()}
        eval_pt_df, eval_pt_inv, eval_pack = None, None, None
    else:
        eval_preds, eval_pt_df, eval_pt_inv, eval_pack = full_engine.predict_all_and_extract(
            eval_df, group_col="ep_key"
        )

    tr_p_unique = np.array(sorted(train_shares["painting"].unique().tolist()))
    fold_pt_dfs = []
    fold_packs = []
    fold_base_pt_preds: dict[str, list[np.ndarray]] = {}
    fold_pair_afr_metrics_accum: dict[str, list[np.ndarray]] = {
        m_k: [[], [], []]
        for m_k in (
            "st2_01_uniform_baseline",
            "st2_02_pan_african_prior",
            "st2_03_target_lang_prior",
            "st2_04_laplace_add_one_source",
            "st2_05_official_pairwise_linear_blend",
            "st2_06_beta_binomial_shrinkage_pairwise",
            "st2_07_logodds_pairwise_transfer",
        )
    }

    for fold_i, (in_idx, out_idx) in enumerate(gkf_tr.split(tr_p_unique, groups=tr_p_unique)):
        in_p = set(tr_p_unique[in_idx])
        out_p = set(tr_p_unique[out_idx])
        assert len(in_p & out_p) == 0

        sub_sh = train_shares[train_shares["painting"].isin(in_p)].reset_index(drop=True)
        sub_sh_all = train_shares_all[train_shares_all["painting"].isin(in_p)].reset_index(drop=True)
        sub_e8 = train_emo8[train_emo8["painting"].isin(in_p)].reset_index(drop=True)
        sub_mt = tr_meta[tr_meta["painting"].isin(in_p)].reset_index(drop=True)
        out_ep = tr_episodes[tr_episodes["painting"].isin(out_p)].reset_index(drop=True)

        eng_f = BaseST2Engine(all_langs, vis_cache, device).fit(
            sub_sh, sub_sh_all, sub_e8, sub_mt, seed=SEED + fold_i
        )
        f_preds, f_pt_df, f_pt_inv, f_pack = eng_f.predict_all_and_extract(out_ep, group_col="ep_key")
        f_pt_df["fold"] = fold_i

        afr_ep_m = out_ep["target_language"].isin(AFRICAN_SET).to_numpy()
        for pm_k in fold_pair_afr_metrics_accum:
            fold_pair_afr_metrics_accum[pm_k][0].append(f_preds[pm_k][afr_ep_m])
            fold_pair_afr_metrics_accum[pm_k][1].append(out_ep["k_target"].to_numpy()[afr_ep_m])
            fold_pair_afr_metrics_accum[pm_k][2].append(out_ep["n_target"].to_numpy()[afr_ep_m])

        _, first_pos = np.unique(f_pt_inv, return_index=True)
        for m_name, arr in f_preds.items():
            fold_base_pt_preds.setdefault(m_name, []).append(arr[first_pos])

        fold_pt_dfs.append(f_pt_df)
        fold_packs.append(f_pack)

    tr_pt_df = pd.concat(fold_pt_dfs, ignore_index=True)
    max_tok_tr = max(p["src_lang_tok"].shape[1] for p in fold_packs)
    tr_pack: dict[str, np.ndarray] = {}
    for key in fold_packs[0]:
        if key in ("src_lang_tok", "src_feat_tok", "src_pad_mask"):
            padded = []
            for p in fold_packs:
                cur = p[key]
                pad_w = max_tok_tr - cur.shape[1]
                if pad_w > 0:
                    fill_v = True if key == "src_pad_mask" else 0
                    pad_shape = (cur.shape[0], pad_w) if cur.ndim == 2 else (cur.shape[0], pad_w, cur.shape[2])
                    cur = np.concatenate([cur, np.full(pad_shape, fill_v, dtype=cur.dtype)], axis=1)
                padded.append(cur)
            tr_pack[key] = np.concatenate(padded, axis=0)
        else:
            tr_pack[key] = np.concatenate([p[key] for p in fold_packs], axis=0)

    tr_oof_pt_preds: dict[str, np.ndarray] = {k: np.concatenate(v, axis=0) for k, v in fold_base_pt_preds.items()}

    def register_pt_model(m_id: str, oof_pt: np.ndarray, dv_pt: np.ndarray, ev_pt: np.ndarray | None = None) -> None:
        oof_c = np.clip(np.asarray(oof_pt, dtype=np.float64), 0.012, 0.988)
        dv_c = np.clip(np.asarray(dv_pt, dtype=np.float64), 0.012, 0.988)
        tr_oof_pt_preds[m_id] = oof_c
        dev_preds[m_id] = dv_c[dev_pt_inv]
        if use_dev_slice_for_eval:
            eval_preds[m_id] = dev_preds[m_id][valid_eval_mask].copy()
        else:
            assert ev_pt is not None and eval_pt_inv is not None
            eval_preds[m_id] = np.clip(np.asarray(ev_pt, dtype=np.float64), 0.012, 0.988)[eval_pt_inv]

    print("[Step 2/5] Training Family 4 Multimodal Tabular Models (st2_17 Ridge, st2_18 HistGBDT, st2_19 ExtraTrees)...")

    def build_tab_X(pk: dict[str, np.ndarray], mode: str) -> np.ndarray:
        if mode == "ridge":
            return np.concatenate(
                [pk["est_logits"], pk["ms_stats"], pk["v64"], pk["color"], pk["lang_oh"], pk["reg_oh"]], axis=1
            )
        return np.concatenate(
            [pk["est_logits"], pk["ms_stats"], pk["v64"][:, :32], pk["color"], pk["emo8_p"], pk["reg_oh"]], axis=1
        )

    X_tr_ridge_raw = build_tab_X(tr_pack, "ridge")
    X_dv_ridge_raw = build_tab_X(dev_pack, "ridge")
    X_ev_ridge_raw = None if use_dev_slice_for_eval else build_tab_X(eval_pack, "ridge")

    X_tr_tree = build_tab_X(tr_pack, "tree")
    X_dv_tree = build_tab_X(dev_pack, "tree")
    X_ev_tree = None if use_dev_slice_for_eval else build_tab_X(eval_pack, "tree")

    k_tr = tr_pt_df["k_target"].to_numpy(dtype=np.float64)
    n_tr = tr_pt_df["n_target"].to_numpy(dtype=np.float64)
    p_tr = tr_pt_df["p_target"].to_numpy(dtype=np.float64)
    mult_tr = tr_pt_df["mult"].to_numpy(dtype=np.float64)
    folds_tr = tr_pt_df["fold"].to_numpy()
    reg_id_tr = tr_pack["reg_id"]
    is_afr_tr = tr_pt_df["target_language"].isin(AFRICAN_SET).to_numpy()

    w_tr_tab = mult_tr * np.where(is_afr_tr, 2.2, 0.6) * np.log2(1.0 + n_tr)
    y_tr_lo = logit((k_tr + 1.2 * tr_pack["est_logits"][:, 1]) / (n_tr + 1.2))

    n_ev_pt = 0 if use_dev_slice_for_eval else len(eval_pt_df)
    oof_17 = np.zeros(len(tr_pt_df), dtype=np.float64)
    oof_18 = np.zeros(len(tr_pt_df), dtype=np.float64)
    oof_19 = np.zeros(len(tr_pt_df), dtype=np.float64)
    dv_17, ev_17 = np.zeros(len(dev_pt_df)), np.zeros(n_ev_pt)
    dv_18, ev_18 = np.zeros(len(dev_pt_df)), np.zeros(n_ev_pt)
    dv_19, ev_19 = np.zeros(len(dev_pt_df)), np.zeros(n_ev_pt)

    for fi in range(5):
        m_in = folds_tr != fi
        m_out = folds_tr == fi

        sc_r = StandardScaler().fit(X_tr_ridge_raw[m_in])
        reg_17 = RidgeCV(alphas=np.logspace(1.0, 4.5, 12)).fit(
            sc_r.transform(X_tr_ridge_raw[m_in]), y_tr_lo[m_in], sample_weight=w_tr_tab[m_in]
        )
        oof_17[m_out] = sigmoid(reg_17.predict(sc_r.transform(X_tr_ridge_raw[m_out])))
        dv_17 += sigmoid(reg_17.predict(sc_r.transform(X_dv_ridge_raw))) / 5.0
        if not use_dev_slice_for_eval:
            ev_17 += sigmoid(reg_17.predict(sc_r.transform(X_ev_ridge_raw))) / 5.0

        gbdt = HistGradientBoostingRegressor(
            max_iter=280,
            learning_rate=0.035,
            max_leaf_nodes=31,
            min_samples_leaf=45,
            l2_regularization=6.0,
            random_state=SEED + fi,
        ).fit(X_tr_tree[m_in], p_tr[m_in], sample_weight=w_tr_tab[m_in])
        oof_18[m_out] = np.clip(gbdt.predict(X_tr_tree[m_out]), 0.015, 0.985)
        dv_18 += np.clip(gbdt.predict(X_dv_tree), 0.015, 0.985) / 5.0
        if not use_dev_slice_for_eval:
            ev_18 += np.clip(gbdt.predict(X_ev_tree), 0.015, 0.985) / 5.0

        et = ExtraTreesRegressor(
            n_estimators=280,
            max_depth=14,
            min_samples_leaf=18,
            max_features=0.5,
            n_jobs=-1,
            random_state=SEED + 10 + fi,
        ).fit(X_tr_tree[m_in], p_tr[m_in], sample_weight=w_tr_tab[m_in])
        oof_19[m_out] = np.clip(et.predict(X_tr_tree[m_out]), 0.015, 0.985)
        dv_19 += np.clip(et.predict(X_dv_tree), 0.015, 0.985) / 5.0
        if not use_dev_slice_for_eval:
            ev_19 += np.clip(et.predict(X_ev_tree), 0.015, 0.985) / 5.0

    register_pt_model("st2_17_multimodal_ridge_logodds", oof_17, dv_17, ev_17)
    register_pt_model("st2_18_hist_gbdt_multimodal", oof_18, dv_18, ev_18)
    register_pt_model("st2_19_random_forest_extratrees_multimodal", oof_19, dv_19, ev_19)

    print("[Step 3/5] Training Family 5 Deep Multimodal Neural Models (st2_22..st2_25) & Family 6 Regional Specialists (st2_26)...")

    x_src_raw_tr = np.concatenate([tr_pack["est_logits"], tr_pack["ms_stats"]], axis=1)
    x_vis_raw_tr = np.concatenate(
        [tr_pack["v64"], tr_pack["color"], tr_pack["emo8_p"], tr_pack["est_logits"][:, 10:18]], axis=1
    )
    d_src = x_src_raw_tr.shape[1]
    d_vis = x_vis_raw_tr.shape[1]
    d_full = d_src + d_vis

    p_all_t = torch.tensor(p_tr, dtype=torch.float32, device=device)
    w_all_t = torch.tensor(w_tr_tab, dtype=torch.float32, device=device)

    oof_22, dv_22, ev_22 = np.zeros(len(tr_pt_df)), np.zeros(len(dev_pt_df)), np.zeros(n_ev_pt)
    oof_23, dv_23, ev_23 = np.zeros(len(tr_pt_df)), np.zeros(len(dev_pt_df)), np.zeros(n_ev_pt)
    oof_24, dv_24, ev_24 = np.zeros(len(tr_pt_df)), np.zeros(len(dev_pt_df)), np.zeros(n_ev_pt)
    oof_25, dv_25, ev_25 = np.zeros(len(tr_pt_df)), np.zeros(len(dev_pt_df)), np.zeros(n_ev_pt)
    oof_26_nn, dv_26_nn, ev_26_nn = np.zeros(len(tr_pt_df)), np.zeros(len(dev_pt_df)), np.zeros(n_ev_pt)

    tr_paintings_col = tr_pt_df["painting"].to_numpy()

    for fi in range(5):
        m_in = folds_tr != fi
        m_out = folds_tr == fi

        in_paintings = np.unique(tr_paintings_col[m_in])
        rng_f = np.random.default_rng(SEED + 100 + fi)
        rng_f.shuffle(in_paintings)
        n_val_in = max(1, int(0.12 * len(in_paintings)))
        val_in_set = set(in_paintings[:n_val_in].tolist())
        is_inner_va = m_in & np.isin(tr_paintings_col, list(val_in_set))
        is_inner_tr = m_in & (~is_inner_va)

        seen_l_fold = np.bincount(tr_pack["t_id"][is_inner_tr], minlength=n_langs) >= 10
        seen_r_fold = np.bincount(tr_pack["reg_id"][is_inner_tr], minlength=5) >= 10

        sc_dict = {
            "src": StandardScaler().fit(x_src_raw_tr[m_in]),
            "vis": StandardScaler().fit(x_vis_raw_tr[m_in]),
        }
        tr_gpu = pack_to_gpu_tensors(tr_pack, sc_dict, device)
        dv_gpu = pack_to_gpu_tensors(dev_pack, sc_dict, device)
        ev_gpu = None if use_dev_slice_for_eval else pack_to_gpu_tensors(eval_pack, sc_dict, device)

        idx_itr = torch.tensor(np.flatnonzero(is_inner_tr), dtype=torch.long, device=device)
        idx_iva = torch.tensor(np.flatnonzero(is_inner_va), dtype=torch.long, device=device)
        out_gpu = slice_gpu_batch(tr_gpu, torch.tensor(np.flatnonzero(m_out), dtype=torch.long, device=device))

        seed_everything(SEED + 200 + fi)
        m22 = train_neural_fold(
            ResidualMLPNet(d_full, n_langs).to(device),
            tr_gpu,
            idx_itr,
            idx_iva,
            p_all_t,
            w_all_t,
            all_langs,
            seen_l_fold,
            seen_r_fold,
            epochs=14,
            lr=1.6e-3,
        )
        oof_22[m_out] = predict_neural_probs(m22, out_gpu)
        dv_22 += predict_neural_probs(m22, dv_gpu) / 5.0
        if not use_dev_slice_for_eval:
            ev_22 += predict_neural_probs(m22, ev_gpu) / 5.0

        seed_everything(SEED + 300 + fi)
        m23 = train_neural_fold(
            GatedMultimodalGMUNet(d_src, d_vis, n_langs).to(device),
            tr_gpu,
            idx_itr,
            idx_iva,
            p_all_t,
            w_all_t,
            all_langs,
            seen_l_fold,
            seen_r_fold,
            epochs=14,
            lr=1.6e-3,
        )
        oof_23[m_out] = predict_neural_probs(m23, out_gpu)
        dv_23 += predict_neural_probs(m23, dv_gpu) / 5.0
        if not use_dev_slice_for_eval:
            ev_23 += predict_neural_probs(m23, ev_gpu) / 5.0

        seed_everything(SEED + 400 + fi)
        m24 = train_neural_fold(
            FiLMCulturalColorNet(d_src, d_vis, n_langs).to(device),
            tr_gpu,
            idx_itr,
            idx_iva,
            p_all_t,
            w_all_t,
            all_langs,
            seen_l_fold,
            seen_r_fold,
            epochs=14,
            lr=1.6e-3,
        )
        oof_24[m_out] = predict_neural_probs(m24, out_gpu)
        dv_24 += predict_neural_probs(m24, dv_gpu) / 5.0
        if not use_dev_slice_for_eval:
            ev_24 += predict_neural_probs(m24, ev_gpu) / 5.0

        seed_everything(SEED + 500 + fi)
        m25 = train_neural_fold(
            SetTransformerCrossAttnGMUNet(d_vis, d_src, n_langs).to(device),
            tr_gpu,
            idx_itr,
            idx_iva,
            p_all_t,
            w_all_t,
            all_langs,
            seen_l_fold,
            seen_r_fold,
            epochs=15,
            lr=1.5e-3,
        )
        oof_25[m_out] = predict_neural_probs(m25, out_gpu)
        dv_25 += predict_neural_probs(m25, dv_gpu) / 5.0
        if not use_dev_slice_for_eval:
            ev_25 += predict_neural_probs(m25, ev_gpu) / 5.0

        global_anchor_state = {k: v.detach().clone() for k, v in m25.state_dict().items()}
        for r_idx in range(5):
            r_tr_mask = is_inner_tr & (reg_id_tr == r_idx)
            r_va_mask = is_inner_va & (reg_id_tr == r_idx)
            r_out_mask = m_out & (reg_id_tr == r_idx)
            r_dv_mask = dev_pack["reg_id"] == r_idx

            if int(np.sum(r_tr_mask)) < 40:
                if np.any(r_out_mask):
                    oof_26_nn[r_out_mask] = oof_25[r_out_mask]
                if np.any(r_dv_mask):
                    dv_26_nn[r_dv_mask] += (
                        predict_neural_probs(
                            m25,
                            slice_gpu_batch(
                                dv_gpu, torch.tensor(np.flatnonzero(r_dv_mask), dtype=torch.long, device=device)
                            ),
                        )
                        / 5.0
                    )
                if not use_dev_slice_for_eval:
                    r_ev_mask = eval_pack["reg_id"] == r_idx
                    if np.any(r_ev_mask):
                        ev_26_nn[r_ev_mask] += (
                            predict_neural_probs(
                                m25,
                                slice_gpu_batch(
                                    ev_gpu, torch.tensor(np.flatnonzero(r_ev_mask), dtype=torch.long, device=device)
                                ),
                            )
                            / 5.0
                        )
                continue

            spec_net = copy.deepcopy(m25)
            l2_sp = 1.2e-2 if r_idx == 0 else 5.0e-3
            spec_trained = train_neural_fold(
                spec_net,
                tr_gpu,
                torch.tensor(np.flatnonzero(r_tr_mask), dtype=torch.long, device=device),
                torch.tensor(np.flatnonzero(r_va_mask), dtype=torch.long, device=device),
                p_all_t,
                w_all_t,
                all_langs,
                seen_l_fold,
                seen_r_fold,
                epochs=7,
                lr=3.5e-4,
                rdrop_alpha=0.15,
                ema_decay=0.98,
                anchor_state=global_anchor_state,
                anchor_l2=l2_sp,
            )
            if np.any(r_out_mask):
                oof_26_nn[r_out_mask] = predict_neural_probs(
                    spec_trained,
                    slice_gpu_batch(tr_gpu, torch.tensor(np.flatnonzero(r_out_mask), dtype=torch.long, device=device)),
                )
            if np.any(r_dv_mask):
                dv_26_nn[r_dv_mask] += (
                    predict_neural_probs(
                        spec_trained,
                        slice_gpu_batch(
                            dv_gpu, torch.tensor(np.flatnonzero(r_dv_mask), dtype=torch.long, device=device)
                        ),
                    )
                    / 5.0
                )
            if not use_dev_slice_for_eval:
                r_ev_mask = eval_pack["reg_id"] == r_idx
                if np.any(r_ev_mask):
                    ev_26_nn[r_ev_mask] += (
                        predict_neural_probs(
                            spec_trained,
                            slice_gpu_batch(
                                ev_gpu, torch.tensor(np.flatnonzero(r_ev_mask), dtype=torch.long, device=device)
                            ),
                        )
                        / 5.0
                    )

    register_pt_model("st2_22_neural_residual_mlp_rdrop", oof_22, dv_22, ev_22)
    register_pt_model("st2_23_neural_gated_multimodal_gmu", oof_23, dv_23, ev_23)
    register_pt_model("st2_24_neural_film_cultural_color_net", oof_24, dv_24, ev_24)
    register_pt_model("st2_25_neural_set_transformer_cross_attn", oof_25, dv_25, ev_25)

    print("[Step 4/5] Finalizing 4-Region African Cultural Specialists (st2_26)...")
    oof_26_tab = np.zeros(len(tr_pt_df), dtype=np.float64)
    dv_26_tab = np.zeros(len(dev_pt_df), dtype=np.float64)
    ev_26_tab = np.zeros(n_ev_pt, dtype=np.float64)

    def build_spec_meta_X(
        pk: dict[str, np.ndarray], p17: np.ndarray, p18: np.ndarray, p22: np.ndarray, p25: np.ndarray
    ) -> np.ndarray:
        return np.column_stack(
            [
                logit(p17),
                logit(p18),
                logit(p22),
                logit(p25),
                pk["est_logits"],
                pk["ms_stats"][:, :8],
                pk["color"],
                pk["emo8_p"],
                pk["lang_oh"],
            ]
        )

    X_spec_tr = build_spec_meta_X(tr_pack, oof_17, oof_18, oof_22, oof_25)
    X_spec_dv = build_spec_meta_X(dev_pack, dv_17, dv_18, dv_22, dv_25)
    X_spec_ev = None if use_dev_slice_for_eval else build_spec_meta_X(eval_pack, ev_17, ev_18, ev_22, ev_25)

    for fi in range(5):
        m_in = folds_tr != fi
        m_out = folds_tr == fi
        sc_sp = StandardScaler().fit(X_spec_tr[m_in])
        Xs_in_all = sc_sp.transform(X_spec_tr[m_in])
        Xs_dv_all = sc_sp.transform(X_spec_dv)
        Xs_ev_all = None if use_dev_slice_for_eval else sc_sp.transform(X_spec_ev)

        for r_idx in range(5):
            if r_idx < 4:
                reg_boost = np.where(reg_id_tr[m_in] == r_idx, 5.0, np.where(is_afr_tr[m_in], 0.35, 0.10))
            else:
                reg_boost = np.where(reg_id_tr[m_in] == 4, 4.0, 0.25)
            w_sp = mult_tr[m_in] * reg_boost * np.log2(1.0 + n_tr[m_in])

            r_ridge = RidgeCV(alphas=np.logspace(1.5, 4.5, 10)).fit(Xs_in_all, y_tr_lo[m_in], sample_weight=w_sp)
            r_gbdt = HistGradientBoostingRegressor(
                max_iter=140,
                learning_rate=0.03,
                max_leaf_nodes=15,
                min_samples_leaf=40,
                l2_regularization=10.0,
                random_state=SEED + 600 + 10 * fi + r_idx,
            ).fit(Xs_in_all, p_tr[m_in], sample_weight=w_sp)

            r_out_m = m_out & (reg_id_tr == r_idx)
            if np.any(r_out_m):
                Xo_sub = sc_sp.transform(X_spec_tr[r_out_m])
                p_r = sigmoid(r_ridge.predict(Xo_sub))
                p_g = np.clip(r_gbdt.predict(Xo_sub), 0.015, 0.985)
                oof_26_tab[r_out_m] = 0.55 * p_r + 0.45 * p_g

            r_dv_m = dev_pack["reg_id"] == r_idx
            if np.any(r_dv_m):
                p_r_dv = sigmoid(r_ridge.predict(Xs_dv_all[r_dv_m]))
                p_g_dv = np.clip(r_gbdt.predict(Xs_dv_all[r_dv_m]), 0.015, 0.985)
                dv_26_tab[r_dv_m] += (0.55 * p_r_dv + 0.45 * p_g_dv) / 5.0

            if not use_dev_slice_for_eval:
                r_ev_m = eval_pack["reg_id"] == r_idx
                if np.any(r_ev_m):
                    p_r_ev = sigmoid(r_ridge.predict(Xs_ev_all[r_ev_m]))
                    p_g_ev = np.clip(r_gbdt.predict(Xs_ev_all[r_ev_m]), 0.015, 0.985)
                    ev_26_tab[r_ev_m] += (0.55 * p_r_ev + 0.45 * p_g_ev) / 5.0

    oof_26 = sigmoid(0.50 * logit(oof_26_nn) + 0.50 * logit(oof_26_tab))
    dv_26 = sigmoid(0.50 * logit(dv_26_nn) + 0.50 * logit(dv_26_tab))
    ev_26 = None if use_dev_slice_for_eval else sigmoid(0.50 * logit(ev_26_nn) + 0.50 * logit(ev_26_tab))
    register_pt_model("st2_26_regional_african_specialists_4regions", oof_26, dv_26, ev_26)

    print("[Step 5/5] Fitting Out-Of-Fold Simplex Ensemble (st2_27) & Champion Regional Super-Ensemble + Calibration (st2_28)...")

    ens_candidate_ids = [
        "st2_03_target_lang_prior",
        "st2_09_multisource_annotator_n_weighted",
        "st2_10_multisource_pearson_affinity_matrix",
        "st2_11_gaussian_process_ledoit_wolf_mvn",
        "st2_12_svd_low_rank_matrix_completion",
        "st2_13_collaborative_painting_knn",
        "st2_14_vision_only_color32d_ridge",
        "st2_15_vision_only_3large_svd_ridge",
        "st2_16_visual_knn_painting_retriever",
        "st2_17_multimodal_ridge_logodds",
        "st2_18_hist_gbdt_multimodal",
        "st2_19_random_forest_extratrees_multimodal",
        "st2_20_hierarchical_8emotions_kl_bridge",
        "st2_21_stilts_art_style_genre_bridge",
        "st2_22_neural_residual_mlp_rdrop",
        "st2_23_neural_gated_multimodal_gmu",
        "st2_24_neural_film_cultural_color_net",
        "st2_25_neural_set_transformer_cross_attn",
        "st2_26_regional_african_specialists_4regions",
    ]

    _, dv_first_idx = np.unique(dev_pt_inv, return_index=True)
    Q_tr_ens = np.column_stack([tr_oof_pt_preds[m] for m in ens_candidate_ids])
    Q_dv_ens = np.column_stack([dev_preds[m][dv_first_idx] for m in ens_candidate_ids])
    if not use_dev_slice_for_eval:
        _, ev_first_idx = np.unique(eval_pt_inv, return_index=True)
        Q_ev_ens = np.column_stack([eval_preds[m][ev_first_idx] for m in ens_candidate_ids])
    else:
        Q_ev_ens = None

    Z_tr_ens = logit(np.clip(Q_tr_ens, 0.008, 0.992))
    Z_dv_ens = logit(np.clip(Q_dv_ens, 0.008, 0.992))
    Z_ev_ens = None if use_dev_slice_for_eval else logit(np.clip(Q_ev_ens, 0.008, 0.992))

    M_ens = len(ens_candidate_ids)
    w_afr_accum = np.zeros(M_ens, dtype=np.float64)

    oof_27 = np.zeros(len(tr_pt_df), dtype=np.float64)
    dv_27 = np.zeros(len(dev_pt_df), dtype=np.float64)
    ev_27 = np.zeros(n_ev_pt, dtype=np.float64)

    oof_28 = np.zeros(len(tr_pt_df), dtype=np.float64)
    dv_28 = np.zeros(len(dev_pt_df), dtype=np.float64)
    ev_28 = np.zeros(n_ev_pt, dtype=np.float64)

    dv_is_afr = dev_pt_df["target_language"].isin(AFRICAN_SET).to_numpy()
    ev_is_afr = None if use_dev_slice_for_eval else eval_pt_df["target_language"].isin(AFRICAN_SET).to_numpy()

    for fi in range(5):
        m_in = folds_tr != fi
        m_out = folds_tr == fi

        in_afr = m_in & is_afr_tr
        in_oth = m_in & (~is_afr_tr)
        fit_afr = in_afr if int(np.sum(in_afr)) >= 20 else m_in
        fit_oth = in_oth if int(np.sum(in_oth)) >= 20 else m_in

        w_afr = fit_simplex_ensemble(Q_tr_ens[fit_afr], p_tr[fit_afr], mult_tr[fit_afr], l2_reg=0.025)
        w_oth = fit_simplex_ensemble(Q_tr_ens[fit_oth], p_tr[fit_oth], mult_tr[fit_oth], l2_reg=0.025)
        w_afr_accum += w_afr / 5.0

        out_afr = m_out & is_afr_tr
        out_oth = m_out & (~is_afr_tr)
        if np.any(out_afr):
            oof_27[out_afr] = np.clip(Q_tr_ens[out_afr] @ w_afr, 0.012, 0.988)
        if np.any(out_oth):
            oof_27[out_oth] = np.clip(Q_tr_ens[out_oth] @ w_oth, 0.012, 0.988)

        if np.any(dv_is_afr):
            dv_27[dv_is_afr] += np.clip(Q_dv_ens[dv_is_afr] @ w_afr, 0.012, 0.988) / 5.0
        if np.any(~dv_is_afr):
            dv_27[~dv_is_afr] += np.clip(Q_dv_ens[~dv_is_afr] @ w_oth, 0.012, 0.988) / 5.0
        if not use_dev_slice_for_eval:
            if np.any(ev_is_afr):
                ev_27[ev_is_afr] += np.clip(Q_ev_ens[ev_is_afr] @ w_afr, 0.012, 0.988) / 5.0
            if np.any(~ev_is_afr):
                ev_27[~ev_is_afr] += np.clip(Q_ev_ens[~ev_is_afr] @ w_oth, 0.012, 0.988) / 5.0

        raw_in = np.zeros(len(tr_pt_df), dtype=np.float64)
        raw_out = np.zeros(len(tr_pt_df), dtype=np.float64)
        raw_dv = np.zeros(len(dev_pt_df), dtype=np.float64)
        raw_ev = np.zeros(n_ev_pt, dtype=np.float64)

        for r_idx in range(5):
            r_in = m_in & (reg_id_tr == r_idx)
            prior_w = w_afr if r_idx < 4 else w_oth
            if int(np.sum(r_in)) >= 80:
                l2_r = 0.12 if r_idx == 0 else 0.06
                w_reg = fit_simplex_ensemble(
                    Q_tr_ens[r_in], p_tr[r_in], mult_tr[r_in], l2_reg=l2_r, w_prior=prior_w
                )
            else:
                w_reg = prior_w

            def hybrid_pool(Q_sub: np.ndarray, Z_sub: np.ndarray) -> np.ndarray:
                q_lin = np.clip(Q_sub @ w_reg, 0.01, 0.99)
                q_geo = np.clip(sigmoid(Z_sub @ w_reg), 0.01, 0.99)
                return 0.65 * q_lin + 0.35 * q_geo

            if np.any(r_in):
                raw_in[r_in] = hybrid_pool(Q_tr_ens[r_in], Z_tr_ens[r_in])
            r_out = m_out & (reg_id_tr == r_idx)
            if np.any(r_out):
                raw_out[r_out] = hybrid_pool(Q_tr_ens[r_out], Z_tr_ens[r_out])
            r_dv = dev_pack["reg_id"] == r_idx
            if np.any(r_dv):
                raw_dv[r_dv] = hybrid_pool(Q_dv_ens[r_dv], Z_dv_ens[r_dv])
            if not use_dev_slice_for_eval:
                r_ev = eval_pack["reg_id"] == r_idx
                if np.any(r_ev):
                    raw_ev[r_ev] = hybrid_pool(Q_ev_ens[r_ev], Z_ev_ens[r_ev])

        a_glob_afr, b_glob_afr = calibrate_platt_oof(
            raw_in[fit_afr], k_tr[fit_afr], n_tr[fit_afr], mult_tr[fit_afr], l2_ab=0.04
        )
        a_glob_oth, b_glob_oth = calibrate_platt_oof(
            raw_in[fit_oth], k_tr[fit_oth], n_tr[fit_oth], mult_tr[fit_oth], l2_ab=0.04
        )

        for r_idx in range(5):
            r_in = m_in & (reg_id_tr == r_idx)
            a0, b0 = (a_glob_afr, b_glob_afr) if r_idx < 4 else (a_glob_oth, b_glob_oth)
            n_eff = float(np.sum(r_in))
            if n_eff >= 150:
                ar, br = calibrate_platt_oof(raw_in[r_in], k_tr[r_in], n_tr[r_in], mult_tr[r_in], l2_ab=0.10)
                shrink = n_eff / (n_eff + 1800.0)
                a_use = shrink * ar + (1.0 - shrink) * a0
                b_use = shrink * br + (1.0 - shrink) * b0
            else:
                a_use, b_use = a0, b0

            r_out = m_out & (reg_id_tr == r_idx)
            if np.any(r_out):
                oof_28[r_out] = np.clip(sigmoid(a_use * logit(raw_out[r_out]) + b_use), 0.012, 0.988)
            r_dv = dev_pack["reg_id"] == r_idx
            if np.any(r_dv):
                dv_28[r_dv] += np.clip(sigmoid(a_use * logit(raw_dv[r_dv]) + b_use), 0.012, 0.988) / 5.0
            if not use_dev_slice_for_eval:
                r_ev = eval_pack["reg_id"] == r_idx
                if np.any(r_ev):
                    ev_28[r_ev] += np.clip(sigmoid(a_use * logit(raw_ev[r_ev]) + b_use), 0.012, 0.988) / 5.0

    register_pt_model("st2_27_diverse_family_simplex_ensemble", oof_27, dv_27, ev_27)
    register_pt_model("st2_28_champion_super_ensemble_african11", oof_28, dv_28, ev_28)

    tr_oof_afr_metrics: dict[str, dict[str, float]] = {}
    k_afr_tr = k_tr[is_afr_tr]
    n_afr_tr = n_tr[is_afr_tr]
    p_afr_tr = k_afr_tr / n_afr_tr
    w_afr_tr = mult_tr[is_afr_tr]

    for m_id, _ in MODEL_ORDER:
        if m_id in fold_pair_afr_metrics_accum:
            qq = np.concatenate(fold_pair_afr_metrics_accum[m_id][0])
            kk = np.concatenate(fold_pair_afr_metrics_accum[m_id][1])
            nn_a = np.concatenate(fold_pair_afr_metrics_accum[m_id][2])
            tr_oof_afr_metrics[m_id] = compute_metrics(qq, kk, nn_a)
        elif m_id in tr_oof_pt_preds and len(k_afr_tr) > 0:
            q_sub = np.clip(tr_oof_pt_preds[m_id][is_afr_tr], 0.01, 0.99)
            ll_vec = -(k_afr_tr * np.log2(q_sub) + (n_afr_tr - k_afr_tr) * np.log2(1.0 - q_sub)) / n_afr_tr
            ll_w = float(np.sum(w_afr_tr * ll_vec) / np.sum(w_afr_tr))
            tr_oof_afr_metrics[m_id] = {
                "log_loss_bits": ll_w,
                "jsd": jsd_bits(q_sub, p_afr_tr),
                "pearson_r": pearson_r(q_sub, p_afr_tr),
                "n_pairs": int(np.sum(w_afr_tr)),
            }

    ensemble_weights_info = {
        m_id: round(float(wt), 4)
        for m_id, wt in sorted(zip(ens_candidate_ids, w_afr_accum), key=lambda x: -x[1])
        if float(wt) >= 0.005
    }

    write_submission_bundle(
        dev_test_raw,
        dev_preds["st2_28_champion_super_ensemble_african11"],
        SUB_DIR / "predictions.csv",
        SUB_DIR / "st2_dev_submission.zip",
    )
    for export_id in (
        "st2_28_champion_super_ensemble_african11",
        "st2_27_diverse_family_simplex_ensemble",
        "st2_26_regional_african_specialists_4regions",
        "st2_25_neural_set_transformer_cross_attn",
        "st2_18_hist_gbdt_multimodal",
        "st2_11_gaussian_process_ledoit_wolf_mvn",
    ):
        write_submission_bundle(
            dev_test_raw,
            dev_preds[export_id],
            SUB_DIR / export_id / "predictions.csv",
            SUB_DIR / f"{export_id}_dev_submission.zip",
        )

    elapsed = time.time() - t0
    payload = write_leaderboard_files(
        MODEL_ORDER, eval_preds, eval_df, tr_oof_afr_metrics, ensemble_weights_info, elapsed
    )

    print("\n" + "=" * 96)
    print(f"ST2 AFRICAN-11 BENCHMARK COMPLETE | 28 Models | Runtime: {elapsed:.1f}s")
    print("=" * 96)
    print(f"{'Rank':>4}  {'Model ID':<46} {'TrainOOF':>9} {'ValBits':>9} {'ValJSD':>8} {'Pearson':>8}")
    print("-" * 96)
    for rec in payload["leaderboard"]:
        m_id = rec["model_id"]
        ov = rec["overall_african_11"]
        tr_b = tr_oof_afr_metrics.get(m_id, {}).get("log_loss_bits", float("nan"))
        print(
            f"{rec['rank']:>4d}  {m_id:<46} {tr_b:>9.4f} {ov['log_loss_bits']:>9.4f} "
            f"{ov['jsd']:>8.4f} {ov['pearson_r']:>8.4f}"
        )
    print("-" * 96)
    print(f"[Ensemble Top Weights] {ensemble_weights_info}")
    print(f"[Submission Ready] {SUB_DIR / 'st2_dev_submission.zip'}")


if __name__ == "__main__":
    main()
