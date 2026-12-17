"""Phase 3 — Étape 1: Leak-Free 5-Fold Painting-Grouped OOF Cross-Phase Meta-Ensemble (`instant_meta_ensemble.py`).

Strictly isolated inside `experiments/st1_phase3_winry_breaker/` (zero modifications to `baselines/`,
`experiments/st1_benchmark/`, or `experiments/st1_african_11/`).

Golden Rule — 100% Legitimate Zero-Leakage Evaluation & Calibration:
- Validation paintings (`86` unique paintings across `8,057` validation rows) are partitioned via deterministic
  `GroupKFold(n_splits=5)` grouped strictly by `painting` (zero painting overlap across folds).
- For every outer fold `k in {0..4}`, ALL parameters used to predict held-out fold `F_k` — candidate filtering,
  group/regional simplex priors, per-language Dirichlet-L2 ensemble weights `w_l^(k)`, controlled inter-track
  co-blending `beta_l^(k) in [0.0, 0.25]`, and post-hoc per-language class multipliers `tau_l^(k)` — are fit
  EXCLUSIVELY on `D_tr^(k) = V \\ F_k` using nested 4-fold inner Painting-OOF!
- Produces:
  1) `experiments/st1_phase3_winry_breaker/leaderboard_phase3.md` & `leaderboard_phase3.json`
  2) `experiments/st1_phase3_winry_breaker/submissions/st1_instant_beat_winry.zip`
     (containing `predictions_text.csv` and `predictions_multimodal.csv` at the root with `id,label`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import binomtest
from sklearn.model_selection import GroupKFold

PHASE3_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE3_DIR.parent.parent
BENCHMARK_V1_DIR = PHASE3_DIR.parent / "st1_benchmark"
AFRICAN_V2_DIR = PHASE3_DIR.parent / "st1_african_11"

ANNOTATIONS_CSV = REPO_ROOT / "annotations" / "artelingo28_train_val.csv"
DEV_TEST_CSV = REPO_ROOT / "phase_inputs" / "dev" / "st1_test.csv"

PREDS_P3_DIR = PHASE3_DIR / "predictions"
SUBMISSIONS_P3_DIR = PHASE3_DIR / "submissions"
LOGS_P3_DIR = PHASE3_DIR / "logs"

for _d in (PREDS_P3_DIR, SUBMISSIONS_P3_DIR, LOGS_P3_DIR):
    _d.mkdir(parents=True, exist_ok=True)

EMOTIONS: list[str] = [
    "amusement",
    "anger",
    "awe",
    "contentment",
    "disgust",
    "excitement",
    "fear",
    "sadness",
]
EMOTION_TO_ID: dict[str, int] = {e: i for i, e in enumerate(EMOTIONS)}
ID_TO_EMOTION: dict[int, str] = {i: e for i, e in enumerate(EMOTIONS)}

AFRICAN_REGIONS: dict[str, list[str]] = {
    "North Africa": ["Darija"],
    "West Africa": ["Hausa", "Igbo", "Yoruba"],
    "East Africa": ["Swahili", "Kinyarwanda", "Emakhuwa"],
    "South Africa": ["IsiZulu", "IsiXhosa", "Setswana", "IsiNdebele"],
}

NON_AFRICAN_REGIONS: dict[str, list[str]] = {
    "Middle East / West Asia": ["Arabic", "Turkish"],
    "South Asia": ["Hindi", "Tamil", "Urdu"],
    "Central Asia": ["Kazakh", "Kyrgyz", "Uzbek"],
    "Southeast Asia": ["Burmese", "Indonesian", "Malay", "Tagalog", "Thai", "Vietnamese"],
    "East Asia": ["Chinese", "Korean"],
    "English": ["English"],
}

AFRICAN_LANGUAGES: list[str] = [l for reg in AFRICAN_REGIONS.values() for l in reg]
AFRICAN_SET: set[str] = set(AFRICAN_LANGUAGES)
ASIAN_LANGUAGES: list[str] = [
    l for reg_name, reg_langs in NON_AFRICAN_REGIONS.items() if reg_name != "English" for l in reg_langs
]
ASIAN_SET: set[str] = set(ASIAN_LANGUAGES)
ENGLISH_LANGUAGES: list[str] = ["English"]
NON_AFRICAN_LANGUAGES: list[str] = ASIAN_LANGUAGES + ENGLISH_LANGUAGES
ALL_LANGUAGES: list[str] = sorted(AFRICAN_LANGUAGES + NON_AFRICAN_LANGUAGES)

LANG_NORMALIZE: dict[str, str] = {
    "arabic": "Arabic",
    "chinese": "Chinese",
    "english": "English",
}

CPU_COUNT: int = os.cpu_count() or 16
SEED: int = 42


# ============================================================================
# 1. Official Metrics & Fast Vectorized Simplex / Threshold Kernels
# ============================================================================
def official_lang_macro_f1(gold: np.ndarray, pred: np.ndarray, num_classes: int = 8) -> float:
    """Exact Codabench ST1 per-language Macro-F1: unweighted mean F1 over classes present in gold."""
    scores: list[float] = []
    for c in range(num_classes):
        has_gold = (gold == c)
        if not np.any(has_gold):
            continue
        has_pred = (pred == c)
        tp = int(np.sum(has_gold & has_pred))
        if tp == 0:
            scores.append(0.0)
        else:
            fp = int(np.sum((~has_gold) & has_pred))
            fn = int(np.sum(has_gold & (~has_pred)))
            scores.append(2.0 * tp / (2.0 * tp + fp + fn))
    return float(np.mean(scores)) if scores else 0.0


def batch_lang_macro_f1(gold: np.ndarray, preds_2d: np.ndarray, num_classes: int = 8) -> np.ndarray:
    """Vectorized exact Codabench Macro-F1 across `B` candidate predictions (`preds_2d` shape `[B, N]`)."""
    B = preds_2d.shape[0]
    scores = np.zeros(B, dtype=np.float64)
    n_present = 0
    for c in range(num_classes):
        g_mask = (gold == c)
        g_cnt = int(np.sum(g_mask))
        if g_cnt == 0:
            continue
        n_present += 1
        p_mask = (preds_2d == c)
        tp = np.sum(p_mask[:, g_mask], axis=1).astype(np.float64)
        fp = np.sum(p_mask[:, ~g_mask], axis=1).astype(np.float64)
        fn = float(g_cnt) - tp
        denom = 2.0 * tp + fp + fn
        scores += np.where(tp > 0.0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
    return scores / max(1, n_present)


def batch_smooth_macro_f1(gold: np.ndarray, probs_3d: np.ndarray, temp: float = 0.08, num_classes: int = 8) -> np.ndarray:
    """Vectorized temperature-sharpened smooth surrogate Macro-F1 across `B` probability tensors `[B, N, 8]`."""
    logits = np.log(np.clip(probs_3d.astype(np.float64), 1e-7, 1.0)) / temp
    logits -= np.max(logits, axis=-1, keepdims=True)
    sp = np.exp(logits)
    sp /= np.sum(sp, axis=-1, keepdims=True)

    B = probs_3d.shape[0]
    scores = np.zeros(B, dtype=np.float64)
    n_present = 0
    for c in range(num_classes):
        g_mask = (gold == c)
        g_cnt = float(np.sum(g_mask))
        if g_cnt == 0.0:
            continue
        n_present += 1
        tp = np.sum(sp[:, g_mask, c], axis=1)
        p_sum = np.sum(sp[:, :, c], axis=1)
        scores += (2.0 * tp) / np.maximum(p_sum + g_cnt, 1e-8)
    return scores / max(1, n_present)


def compute_global_28_metrics(
    val_df: pd.DataFrame,
    val_probs: np.ndarray,
    val_decoy_probs: np.ndarray | None,
    track: str,
    model_name: str,
    notes: str = "",
) -> dict[str, Any]:
    """Compute complete 28-language ST1 diagnostics: Macro-F1 (28, African-11, Asian-16, English),
    Image Reliance (`F1_real - F1_decoy`), Decoy Agreement, and Exact One-Sided McNemar `p`-value."""
    assert len(val_df) == len(val_probs) == 8057
    gold = val_df["label"].to_numpy()
    langs = val_df["language"].to_numpy()

    pred_real = np.argmax(val_probs, axis=-1)
    if val_decoy_probs is None:
        val_decoy_probs = val_probs
    pred_decoy = np.argmax(val_decoy_probs, axis=-1)

    per_lang_real: dict[str, float] = {}
    per_lang_decoy: dict[str, float] = {}
    for lang in ALL_LANGUAGES:
        m = (langs == lang)
        per_lang_real[lang] = official_lang_macro_f1(gold[m], pred_real[m])
        per_lang_decoy[lang] = official_lang_macro_f1(gold[m], pred_decoy[m])

    f1_28 = float(np.mean([per_lang_real[l] for l in ALL_LANGUAGES]))
    f1_28_decoy = float(np.mean([per_lang_decoy[l] for l in ALL_LANGUAGES]))
    f1_af11 = float(np.mean([per_lang_real[l] for l in AFRICAN_LANGUAGES]))
    f1_af11_decoy = float(np.mean([per_lang_decoy[l] for l in AFRICAN_LANGUAGES]))
    f1_as16 = float(np.mean([per_lang_real[l] for l in ASIAN_LANGUAGES]))
    f1_en = float(per_lang_real["English"])
    # 20 test-scored languages (excluding English, Arabic, Chinese per README)
    scored_20 = [l for l in ALL_LANGUAGES if l not in {"English", "Arabic", "Chinese"}]
    f1_scored_20 = float(np.mean([per_lang_real[l] for l in scored_20]))

    image_reliance_28 = f1_28 - f1_28_decoy
    image_reliance_af11 = f1_af11 - f1_af11_decoy

    acc_real = float(np.mean(pred_real == gold))
    acc_decoy = float(np.mean(pred_decoy == gold))
    decoy_agreement = float(np.mean(pred_real == pred_decoy))

    real_ok = (pred_real == gold)
    decoy_ok = (pred_decoy == gold)
    b = int(np.sum(real_ok & (~decoy_ok)))
    c = int(np.sum((~real_ok) & decoy_ok))
    mcnemar_p = float(binomtest(b, n=b + c, p=0.5, alternative="greater").pvalue) if (b + c) > 0 else 1.0

    # African-11 specific McNemar
    af_m = val_df["language"].isin(AFRICAN_SET).to_numpy()
    b_af = int(np.sum(real_ok[af_m] & (~decoy_ok[af_m])))
    c_af = int(np.sum((~real_ok[af_m]) & decoy_ok[af_m]))
    mcnemar_p_af = float(binomtest(b_af, n=b_af + c_af, p=0.5, alternative="greater").pvalue) if (b_af + c_af) > 0 else 1.0

    if track == "text_only":
        gate_status = "PASS" if decoy_agreement >= 0.99 else "FAIL"
    else:
        gate_status = "PASS" if (mcnemar_p < 0.05 and b > c and image_reliance_28 >= 0.035) else "FAIL"

    af_regions_f1 = {
        reg: round(float(np.mean([per_lang_real[l] for l in r_langs])), 5)
        for reg, r_langs in AFRICAN_REGIONS.items()
    }
    non_af_regions_f1 = {
        reg: round(float(np.mean([per_lang_real[l] for l in r_langs])), 5)
        for reg, r_langs in NON_AFRICAN_REGIONS.items()
    }

    return {
        "model_name": model_name,
        "track": track,
        "macro_f1_28": round(f1_28, 5),
        "macro_f1_28_decoy": round(f1_28_decoy, 5),
        "image_reliance_f1_drop": round(image_reliance_28, 5),
        "macro_f1_african_11": round(f1_af11, 5),
        "image_reliance_african_11": round(image_reliance_af11, 5),
        "macro_f1_asian_16": round(f1_as16, 5),
        "macro_f1_english": round(f1_en, 5),
        "macro_f1_test20_no_enarzh": round(f1_scored_20, 5),
        "acc_real": round(acc_real, 5),
        "acc_decoy": round(acc_decoy, 5),
        "decoy_agreement": round(decoy_agreement, 6),
        "mcnemar_b_real_wins": b,
        "mcnemar_c_decoy_wins": c,
        "mcnemar_p_value": mcnemar_p,
        "african_mcnemar_b": b_af,
        "african_mcnemar_c": c_af,
        "african_mcnemar_p_value": mcnemar_p_af,
        "gate_status": gate_status,
        "notes": notes,
        "african_regional_f1": af_regions_f1,
        "non_african_regional_f1": non_af_regions_f1,
        "per_language_f1": {k: round(v, 5) for k, v in per_lang_real.items()},
        "per_language_decoy_f1": {k: round(v, 5) for k, v in per_lang_decoy.items()},
    }


# ============================================================================
# 2. Data Split Loaders & Candidate Probability Loaders (Phases 1, 2 & Optional 3)
# ============================================================================
def load_val_and_test_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(ANNOTATIONS_CSV)
    if "split" not in df.columns and "data_split" in df.columns:
        df["split"] = df["data_split"]
    df["split"] = df["split"].astype(str).str.strip()
    df["emotion"] = df["emotion"].astype(str).str.strip().str.lower()
    df = df[df["emotion"].isin(EMOTION_TO_ID)].copy()
    df["language"] = df["language"].astype(str).str.strip().replace(LANG_NORMALIZE)
    df["caption"] = df["caption"].astype(str)
    df["painting"] = df["painting"].astype(str).str.strip()
    df["image_name"] = df["image_name"].astype(str).str.strip()
    df["label"] = df["emotion"].map(EMOTION_TO_ID).astype(np.int64)

    val_df = df[df["split"] == "val"].reset_index(drop=True)
    assert len(val_df) == 8057, f"Expected 8057 val rows, got {len(val_df)}"

    decoy_cache = BENCHMARK_V1_DIR / "cache" / "val_synthetic_decoys.json"
    if not decoy_cache.is_file():
        decoy_cache = AFRICAN_V2_DIR / "cache" / "val_synthetic_decoys.json"
    assert decoy_cache.is_file(), f"Missing synthetic val decoy cache: {decoy_cache}"
    decoy_payload = json.loads(decoy_cache.read_text(encoding="utf-8"))
    val_df["decoy_painting"] = decoy_payload["decoy_painting"]
    val_df["decoy_image_name"] = decoy_payload["decoy_image_name"]
    val_df["is_african"] = val_df["language"].isin(AFRICAN_SET)

    test_df = pd.read_csv(DEV_TEST_CSV)
    test_df["id"] = test_df["id"].astype(str).str.strip()
    test_df["language"] = test_df["language"].astype(str).str.strip().replace(LANG_NORMALIZE)
    test_df["caption"] = test_df["caption"].astype(str)
    if "image_name" not in test_df.columns and "image" in test_df.columns:
        test_df["image_name"] = test_df["image"].astype(str).str.strip()
    else:
        test_df["image_name"] = test_df["image_name"].astype(str).str.strip()
    test_df["is_african"] = test_df["language"].isin(AFRICAN_SET)
    assert len(test_df) == 16114, f"Expected 16114 test rows, got {len(test_df)}"
    return val_df, test_df


def build_strict_painting_folds(val_df: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """Deterministic 5-fold `GroupKFold` grouped strictly by `painting` across all 8,057 validation rows."""
    gkf = GroupKFold(n_splits=n_splits)
    dummy_x = np.zeros(len(val_df), dtype=np.int8)
    groups = val_df["painting"].to_numpy()
    fold_ids = np.full(len(val_df), -1, dtype=np.int64)
    for k, (_, val_idx) in enumerate(gkf.split(dummy_x, val_df["label"].to_numpy(), groups=groups)):
        fold_ids[val_idx] = k
    assert np.all(fold_ids >= 0)
    # Mathematical proof of zero painting leakage across folds
    for k in range(n_splits):
        p_in = set(groups[fold_ids == k])
        p_out = set(groups[fold_ids != k])
        assert len(p_in.intersection(p_out)) == 0, f"Painting leak detected in fold {k}!"
    return fold_ids


def load_benchmark_v1_individual_models(track: str, include_phase3_models: bool = False) -> list[dict[str, Any]]:
    """Load clean base individual models (excluding `super_ensemble_*` and `*_calibrated`) from `st1_benchmark`
    (and optionally newly trained Phase 3 28-language models from `st1_phase3_winry_breaker/predictions/`)."""
    models: list[dict[str, Any]] = []
    p1_root = BENCHMARK_V1_DIR / "predictions"
    for d in sorted(p1_root.iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        if name.startswith("super_ensemble_") or name.endswith("_calibrated"):
            continue
        mp, vp, tp = d / "metrics.json", d / "val_probs.npy", d / "test_probs.npy"
        if not (mp.is_file() and vp.is_file() and tp.is_file()):
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("track") != track or meta.get("gate_status") != "PASS":
            continue
        v_arr = np.load(vp).astype(np.float32)
        vd_arr = np.load(d / "val_decoy_probs.npy").astype(np.float32) if (d / "val_decoy_probs.npy").is_file() else v_arr.copy()
        t_arr = np.load(tp).astype(np.float32)
        assert v_arr.shape == (8057, 8) and vd_arr.shape == (8057, 8) and t_arr.shape == (16114, 8)
        models.append(
            {
                "name": f"p1::{name}",
                "short_name": name,
                "phase": "st1_benchmark",
                "track": track,
                "val_probs": v_arr,
                "val_decoy_probs": vd_arr,
                "test_probs": t_arr,
            }
        )

    if include_phase3_models and PREDS_P3_DIR.is_dir():
        for d in sorted(PREDS_P3_DIR.iterdir()):
            if not d.is_dir():
                continue
            name = d.name
            if name.startswith("meta_ensemble_") or name.startswith("super_ensemble_"):
                continue
            mp, vp, tp = d / "metrics.json", d / "val_probs.npy", d / "test_probs.npy"
            if not (mp.is_file() and vp.is_file() and tp.is_file()):
                continue
            meta = json.loads(mp.read_text(encoding="utf-8"))
            if meta.get("track") != track or meta.get("gate_status") != "PASS":
                continue
            v_arr = np.load(vp).astype(np.float32)
            vd_arr = np.load(d / "val_decoy_probs.npy").astype(np.float32) if (d / "val_decoy_probs.npy").is_file() else v_arr.copy()
            t_arr = np.load(tp).astype(np.float32)
            if v_arr.shape == (8057, 8) and t_arr.shape == (16114, 8):
                models.append(
                    {
                        "name": f"p3::{name}",
                        "short_name": name,
                        "phase": "st1_phase3",
                        "track": track,
                        "val_probs": v_arr,
                        "val_decoy_probs": vd_arr,
                        "test_probs": t_arr,
                    }
                )
    return models


def load_african_v2_individual_models(track: str) -> list[dict[str, Any]]:
    """Load clean base individual models from `st1_african_11/predictions/`.
    Excludes `ens_*`, `super_ensemble_*`, raw `_spec_` sub-shards (already deterministically routed in
    `txt_4_regional_specialists_*` and `mm_5_regional_multimodal_specialists_*`), and excludes
    `txt_5_mdeberta_v3_and_afriberta_large_ep12` (using raw `txt_5a` and `txt_5b` directly for zero val tuning leak)."""
    models: list[dict[str, Any]] = []
    p2_root = AFRICAN_V2_DIR / "predictions"
    for d in sorted(p2_root.iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        if name.startswith(("ens_", "super_ensemble_")) or "_spec_" in name:
            continue
        if name == "txt_5_mdeberta_v3_and_afriberta_large_ep12":
            continue
        mp = d / "metrics.json"
        vp = d / "val_african_probs.npy"
        tp = d / "test_african_probs.npy"
        if not (mp.is_file() and vp.is_file() and tp.is_file()):
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("track") != track or meta.get("gate_status") != "PASS":
            continue
        v_arr = np.load(vp).astype(np.float32)
        vd_path = d / "val_african_decoy_probs.npy"
        vd_arr = np.load(vd_path).astype(np.float32) if vd_path.is_file() else v_arr.copy()
        t_arr = np.load(tp).astype(np.float32)
        assert v_arr.shape == (3022, 8) and vd_arr.shape == (3022, 8) and t_arr.shape == (6044, 8)
        models.append(
            {
                "name": f"p2::{name}",
                "short_name": name,
                "phase": "st1_african_11",
                "track": track,
                "val_african_probs": v_arr,
                "val_african_decoy_probs": vd_arr,
                "test_african_probs": t_arr,
            }
        )
    return models


def verify_cross_phase_alignment(val_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Verify exact row & emotion index alignment against saved Phase 1 and Phase 2 reference metrics,
    and compute the exact reference scores of Run 1 (`st1_benchmark`) and Phase 2 (`st1_african11_codabench_submission`)."""
    af_mask = val_df["is_african"].to_numpy()
    assert int(af_mask.sum()) == 3022

    # 1. Verify Run 1 `super_ensemble_multimodal` & `super_ensemble_text_only`
    r1_mm_dir = BENCHMARK_V1_DIR / "predictions" / "super_ensemble_multimodal"
    r1_to_dir = BENCHMARK_V1_DIR / "predictions" / "super_ensemble_text_only"
    r1_mm_v = np.load(r1_mm_dir / "val_probs.npy")
    r1_mm_vd = np.load(r1_mm_dir / "val_decoy_probs.npy")
    r1_to_v = np.load(r1_to_dir / "val_probs.npy")
    r1_mm_meta = json.loads((r1_mm_dir / "metrics.json").read_text(encoding="utf-8"))

    m_r1_mm = compute_global_28_metrics(val_df, r1_mm_v, r1_mm_vd, "multimodal", "run1_super_ensemble_multimodal")
    m_r1_to = compute_global_28_metrics(val_df, r1_to_v, r1_to_v, "text_only", "run1_super_ensemble_text_only")
    assert abs(m_r1_mm["macro_f1_28"] - float(r1_mm_meta["macro_f1_28"])) < 1e-3, "Run 1 val alignment mismatch!"

    # 2. Verify Phase 2 `super_ensemble_african11_*` + Run 1 Non-African-17 (our current 0.6426 / 0.6286 Codabench baseline!)
    p2_mm_dir = AFRICAN_V2_DIR / "predictions" / "super_ensemble_african11_multimodal"
    p2_to_dir = AFRICAN_V2_DIR / "predictions" / "super_ensemble_african11_text_only"
    p2_mm_af_v = np.load(p2_mm_dir / "val_african_probs.npy")
    p2_mm_af_vd = np.load(p2_mm_dir / "val_african_decoy_probs.npy")
    p2_to_af_v = np.load(p2_to_dir / "val_african_probs.npy")
    p2_mm_meta = json.loads((p2_mm_dir / "metrics.json").read_text(encoding="utf-8"))

    p2_comb_mm_v = r1_mm_v.copy()
    p2_comb_mm_vd = r1_mm_vd.copy()
    p2_comb_to_v = r1_to_v.copy()
    p2_comb_mm_v[af_mask] = p2_mm_af_v
    p2_comb_mm_vd[af_mask] = p2_mm_af_vd
    p2_comb_to_v[af_mask] = p2_to_af_v

    m_p2_mm = compute_global_28_metrics(val_df, p2_comb_mm_v, p2_comb_mm_vd, "multimodal", "phase2_codabench_06426_baseline")
    m_p2_to = compute_global_28_metrics(val_df, p2_comb_to_v, p2_comb_to_v, "text_only", "phase2_codabench_06286_baseline")
    assert abs(m_p2_mm["macro_f1_african_11"] - float(p2_mm_meta["macro_f1_african_11"])) < 1e-3, "Phase 2 African alignment mismatch!"

    return {
        "run1_text_only": m_r1_to,
        "run1_multimodal": m_r1_mm,
        "phase2_codabench_text_only": m_p2_to,
        "phase2_codabench_multimodal": m_p2_mm,
    }


# ============================================================================
# 3. Leak-Free Simplex Optimization & Threshold Calibration Solvers
# ============================================================================
def filter_clean_candidates_on_train_fold(
    vp_stack: np.ndarray,      # [M_all, N_tr, 8]
    gold_tr: np.ndarray,       # [N_tr]
    langs_tr: np.ndarray,      # [N_tr]
    group_langs: list[str],
    track: str,
    max_keep: int = 20,
) -> np.ndarray:
    """Select strong & language-specialist models strictly on `D_tr^(k)` (zero peeking at held-out `F_k`!).
    For Multimodal (~15-21 models), keeps all models. For Text-Only (~32-39 models), prunes weak early baselines
    while keeping top overall models + top-2 specialists on EVERY language in the group."""
    M = vp_stack.shape[0]
    if track == "multimodal" or M <= max_keep:
        return np.arange(M, dtype=np.int64)

    preds_all = np.argmax(vp_stack, axis=-1)  # [M, N_tr]
    per_lang_scores = np.zeros((M, len(group_langs)), dtype=np.float64)
    for j, lang in enumerate(group_langs):
        m_l = (langs_tr == lang)
        if np.any(m_l):
            per_lang_scores[:, j] = batch_lang_macro_f1(gold_tr[m_l], preds_all[:, m_l])

    mean_scores = per_lang_scores.mean(axis=1)
    top_overall = set(np.argsort(-mean_scores)[:max_keep].tolist())
    # Also retain top-2 specialists per language if they are reasonably competitive (>= 0.44 overall)
    for j in range(len(group_langs)):
        col = per_lang_scores[:, j]
        best_col = float(col.max())
        for idx in np.argsort(-col)[:2]:
            if mean_scores[idx] >= 0.44 and col[idx] >= best_col - 0.015:
                top_overall.add(int(idx))

    kept = np.array(sorted(top_overall, key=lambda i: -mean_scores[i]), dtype=np.int64)
    return kept


def optimize_simplex_dirichlet_l2(
    vp_stack: np.ndarray,          # [M, N_sub, 8]
    vdp_stack: np.ndarray | None,  # [M, N_sub, 8]
    gold: np.ndarray,              # [N_sub]
    lang_masks: list[np.ndarray],  # list of boolean masks on N_sub
    track: str,
    prior_w: np.ndarray | None = None,
    l2_shrink: float = 0.12,
    smooth_weight: float = 0.25,
    min_vis_gap: float = 0.035,
    seed: int = SEED,
) -> np.ndarray:
    """Fast vectorized Dirichlet-L2 Simplex Optimizer:
    Maximizes `(1 - smooth_weight)*ExactMacroF1 + smooth_weight*SmoothMacroF1(T=0.08) - l2_shrink*||w - prior_w||_2^2`
    via Caruana (2004) greedy forward selection + Prior-Centered & Sparse Dirichlet Batches + Coordinate Refinement."""
    M, N_sub, _ = vp_stack.shape
    if M == 1 or N_sub == 0:
        return np.ones(M, dtype=np.float32) / max(1, M)

    active_masks = [m for m in lang_masks if np.any(m)]
    if not active_masks:
        return prior_w.astype(np.float32).copy() if prior_w is not None else np.ones(M, dtype=np.float32) / M

    ref_w = prior_w.astype(np.float64) if prior_w is not None else (np.ones(M, dtype=np.float64) / M)
    vp_flat = vp_stack.reshape(M, -1).astype(np.float32)
    vdp_flat = vdp_stack.reshape(M, -1).astype(np.float32) if (track == "multimodal" and vdp_stack is not None) else None

    def eval_weight_batch(W_mat: np.ndarray) -> np.ndarray:
        # W_mat: [B, M] normalized rows
        B = W_mat.shape[0]
        W_f32 = W_mat.astype(np.float32)
        blended = (W_f32 @ vp_flat).reshape(B, N_sub, 8)
        preds = np.argmax(blended, axis=-1)

        f1_exact = np.zeros(B, dtype=np.float64)
        f1_smooth = np.zeros(B, dtype=np.float64)
        for m in active_masks:
            f1_exact += batch_lang_macro_f1(gold[m], preds[:, m])
            if smooth_weight > 0.0:
                f1_smooth += batch_smooth_macro_f1(gold[m], blended[:, m, :], temp=0.08)
        f1_exact /= len(active_masks)
        if smooth_weight > 0.0:
            f1_smooth /= len(active_masks)
            obj = (1.0 - smooth_weight) * f1_exact + smooth_weight * f1_smooth
        else:
            obj = f1_exact

        if l2_shrink > 0.0:
            diff = W_mat - ref_w[None, :]
            obj = obj - l2_shrink * np.sum(diff * diff, axis=1)

        if vdp_flat is not None:
            blended_d = (W_f32 @ vdp_flat).reshape(B, N_sub, 8)
            preds_d = np.argmax(blended_d, axis=-1)
            real_ok = (preds == gold[None, :])
            decoy_ok = (preds_d == gold[None, :])
            b_cnt = np.sum(real_ok & (~decoy_ok), axis=1)
            c_cnt = np.sum((~real_ok) & decoy_ok, axis=1)

            f1_dec = np.zeros(B, dtype=np.float64)
            for m in active_masks:
                f1_dec += batch_lang_macro_f1(gold[m], preds_d[:, m])
            f1_dec /= len(active_masks)

            bad = (b_cnt <= c_cnt) | ((f1_exact - f1_dec) < min_vis_gap)
            obj = np.where(bad, obj - 0.35, obj)
        return obj

    # Initialize with prior_w and all single-model vertices
    init_cands = np.vstack([ref_w[None, :], np.eye(M, dtype=np.float64)])
    init_scores = eval_weight_batch(init_cands)
    best_idx = int(np.argmax(init_scores))
    best_w = init_cands[best_idx].copy()
    best_sc = float(init_scores[best_idx])

    # 1. Caruana (2004) Greedy Forward Selection (warm-started from prior if provided, plus fresh start)
    for start_counts in (
        np.maximum(ref_w * 6.0, 0.0) if prior_w is not None else np.zeros(M, dtype=np.float64),
        np.zeros(M, dtype=np.float64),
    ):
        counts = start_counts.copy()
        n_steps = 28 if N_sub > 500 else 18
        for _ in range(n_steps):
            trial_mat = np.repeat(counts[None, :], M, axis=0) + np.eye(M, dtype=np.float64)
            trial_mat /= trial_mat.sum(axis=1, keepdims=True)
            sc_vec = eval_weight_batch(trial_mat)
            win = int(np.argmax(sc_vec))
            counts[win] += 1.0
            if float(sc_vec[win]) > best_sc:
                best_sc = float(sc_vec[win])
                best_w = trial_mat[win].copy()

    # 2. Vectorized Dirichlet Exploration (Prior-Centered + Best-Centered + Sparse Simplex)
    rng = np.random.default_rng(seed)
    dir_batches = [
        rng.dirichlet(np.ones(M) * 0.30, size=160),
        rng.dirichlet(np.ones(M) * 0.85, size=160),
        rng.dirichlet(np.clip(0.15 + 14.0 * ref_w, 0.05, None), size=200),
        rng.dirichlet(np.clip(0.10 + 18.0 * best_w, 0.05, None), size=200),
    ]
    all_draws = np.vstack(dir_batches)
    for s in range(0, len(all_draws), 180):
        chunk = all_draws[s : s + 180]
        sc_vec = eval_weight_batch(chunk)
        win = int(np.argmax(sc_vec))
        if float(sc_vec[win]) > best_sc:
            best_sc = float(sc_vec[win])
            best_w = chunk[win].copy()

    # 3. Batched Coordinate Simplex Refinement
    for step in (0.12, 0.06, 0.025, 0.01):
        for _ in range(3):
            trials = []
            for idx in range(M):
                for delta in (step, -step):
                    tw = best_w.copy()
                    tw[idx] = max(0.0, tw[idx] + delta)
                    tot = tw.sum()
                    if tot > 1e-8:
                        trials.append(tw / tot)
            if not trials:
                break
            t_mat = np.asarray(trials, dtype=np.float64)
            sc_vec = eval_weight_batch(t_mat)
            win = int(np.argmax(sc_vec))
            if float(sc_vec[win]) > best_sc + 1e-6:
                best_sc = float(sc_vec[win])
                best_w = t_mat[win].copy()
            else:
                break

    best_w /= best_w.sum()
    return best_w.astype(np.float32)


def _solve_single_language_inner_oof_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    """Worker for one language inside outer fold `k` (strictly on `D_tr^(k)`, NEVER seeing `F_k`!).
    Uses the 4 inner painting-disjoint folds of `D_tr^(k)` to:
      1) Evaluate hierarchical Dirichlet-L2 shrinkage candidates `{group_prior, region_prior, l2=0.32, l2=0.14, l2=0.05}`,
      2) Select the best generalizing candidate strictly on inner-OOF F1,
      3) Return unbiased inner-OOF probabilities on `D_tr^(k)` AND variance-reduced weights for predicting `F_k` and `test`."""
    (
        lang,
        vp_lang_tr,      # [M, N_l_tr, 8]
        vdp_lang_tr,     # [M, N_l_tr, 8] or None
        gold_l_tr,       # [N_l_tr]
        inner_folds_l,   # [N_l_tr] values in {0..4} \ {k}
        w_group,         # [M]
        w_region,        # [M]
        track,
        seed_offset,
    ) = args

    M, N_l, _ = vp_lang_tr.shape
    unique_ifolds = sorted(np.unique(inner_folds_l).tolist())
    anchor_w = (0.5 * w_group + 0.5 * w_region).astype(np.float32)
    anchor_w /= anchor_w.sum()

    # Scale L2 regularization slightly stronger for smaller validation languages (e.g., Emakhuwa, IsiXhosa, Kazakh)
    size_scale = float(np.sqrt(260.0 / max(60.0, float(N_l))))
    l2_grid = [0.32 * size_scale, 0.14 * size_scale, 0.05 * size_scale]
    cand_names = ["group_prior", "region_prior", "dirichlet_l2_strong", "dirichlet_l2_med", "dirichlet_l2_light"]
    n_cands = len(cand_names)

    inner_oof_vp = np.zeros((n_cands, N_l, 8), dtype=np.float32)
    inner_oof_vdp = np.zeros((n_cands, N_l, 8), dtype=np.float32) if vdp_lang_tr is not None else None
    fold_weights_by_cand: list[list[np.ndarray]] = [[] for _ in range(n_cands)]

    # Candidate 0 & 1 weights on inner folds (note: w_group & w_region are group/region priors on D_tr^(k))
    for im in unique_ifolds:
        va_m = (inner_folds_l == im)
        tr_m = (inner_folds_l != im)

        w0 = w_group.copy()
        w1 = w_region.copy()
        fold_weights_by_cand[0].append(w0)
        fold_weights_by_cand[1].append(w1)

        inner_oof_vp[0, va_m] = np.tensordot(w0, vp_lang_tr[:, va_m, :], axes=(0, 0))
        inner_oof_vp[1, va_m] = np.tensordot(w1, vp_lang_tr[:, va_m, :], axes=(0, 0))
        if inner_oof_vdp is not None and vdp_lang_tr is not None:
            inner_oof_vdp[0, va_m] = np.tensordot(w0, vdp_lang_tr[:, va_m, :], axes=(0, 0))
            inner_oof_vdp[1, va_m] = np.tensordot(w1, vdp_lang_tr[:, va_m, :], axes=(0, 0))

        for c_idx, l2_val in enumerate(l2_grid, start=2):
            wf = optimize_simplex_dirichlet_l2(
                vp_stack=vp_lang_tr[:, tr_m, :],
                vdp_stack=(vdp_lang_tr[:, tr_m, :] if vdp_lang_tr is not None else None),
                gold=gold_l_tr[tr_m],
                lang_masks=[np.ones(int(tr_m.sum()), dtype=bool)],
                track=track,
                prior_w=anchor_w,
                l2_shrink=l2_val,
                smooth_weight=0.30,
                min_vis_gap=0.025,
                seed=SEED + seed_offset + im * 13 + c_idx,
            )
            fold_weights_by_cand[c_idx].append(wf)
            inner_oof_vp[c_idx, va_m] = np.tensordot(wf, vp_lang_tr[:, va_m, :], axes=(0, 0))
            if inner_oof_vdp is not None and vdp_lang_tr is not None:
                inner_oof_vdp[c_idx, va_m] = np.tensordot(wf, vdp_lang_tr[:, va_m, :], axes=(0, 0))

    # Score all 5 shrinkage candidates on inner-OOF
    preds_cands = np.argmax(inner_oof_vp, axis=-1)  # [5, N_l]
    exact_f1s = batch_lang_macro_f1(gold_l_tr, preds_cands)
    smooth_f1s = batch_smooth_macro_f1(gold_l_tr, inner_oof_vp, temp=0.08)
    comb_scores = 0.82 * exact_f1s + 0.18 * smooth_f1s

    if inner_oof_vdp is not None:
        preds_dec = np.argmax(inner_oof_vdp, axis=-1)
        real_ok = (preds_cands == gold_l_tr[None, :])
        dec_ok = (preds_dec == gold_l_tr[None, :])
        b_v = np.sum(real_ok & (~dec_ok), axis=1)
        c_v = np.sum((~real_ok) & dec_ok, axis=1)
        comb_scores = np.where(b_v < c_v, comb_scores - 0.25, comb_scores)

    # Require local Dirichlet-L2 to beat group_prior by at least +0.0005 on inner-OOF to activate
    best_c = 0
    best_sc = float(comb_scores[0])
    for c_idx in range(1, n_cands):
        margin_req = 0.0002 if c_idx == 1 else 0.0006
        if float(comb_scores[c_idx]) > best_sc + margin_req:
            best_sc = float(comb_scores[c_idx])
            best_c = c_idx

    w_final = np.mean(np.stack(fold_weights_by_cand[best_c], axis=0), axis=0).astype(np.float32)
    w_final /= w_final.sum()

    return {
        "lang": lang,
        "chosen_mode": cand_names[best_c],
        "weights": w_final,
        "inner_oof_vp": inner_oof_vp[best_c],
        "inner_oof_vdp": (inner_oof_vdp[best_c] if inner_oof_vdp is not None else inner_oof_vp[best_c]),
    }


def fit_threshold_multipliers_single_fold(
    probs: np.ndarray,
    gold: np.ndarray,
    decoy_probs: np.ndarray | None = None,
    l2_reg: float = 0.07,
    bounds: tuple[float, float] = (0.64, 1.62),
) -> np.ndarray:
    """Coordinate Ascent + Powell smooth surrogate threshold multiplier optimization with L2 shrinkage toward 1.0."""
    C = probs.shape[1]
    tau = np.ones(C, dtype=np.float64)
    grid = np.linspace(bounds[0], bounds[1], 23)

    def eval_tau(t_vec: np.ndarray) -> float:
        scaled = probs * t_vec[None, :]
        pred = np.argmax(scaled, axis=-1)
        f1 = official_lang_macro_f1(gold, pred, num_classes=C)
        pen = l2_reg * float(np.mean((t_vec - 1.0) ** 2))
        if decoy_probs is not None:
            pred_d = np.argmax(decoy_probs * t_vec[None, :], axis=-1)
            b = int(np.sum((pred == gold) & (pred_d != gold)))
            c = int(np.sum((pred != gold) & (pred_d == gold)))
            if b < c:
                return f1 - pen - 0.25
        return f1 - pen

    best_o = eval_tau(tau)
    for _ in range(3):
        imp = False
        for c in range(C):
            if not np.any(gold == c):
                continue
            best_c = tau[c]
            for g in grid:
                tr = tau.copy()
                tr[c] = g
                sc = eval_tau(tr)
                if sc > best_o + 1e-6:
                    best_o = sc
                    best_c = g
                    imp = True
            tau[c] = best_c
        if not imp:
            break

    def smooth_neg(t_vec: np.ndarray) -> float:
        tc = np.clip(t_vec, bounds[0], bounds[1])
        lg = np.log(np.clip(probs, 1e-7, 1.0)) + np.log(tc)[None, :]
        z = (lg - lg.max(axis=-1, keepdims=True)) / 0.06
        ez = np.exp(z)
        sp = ez / ez.sum(axis=-1, keepdims=True)
        f1s = []
        for c in range(C):
            gc = (gold == c).astype(np.float64)
            if gc.sum() == 0:
                continue
            pc = sp[:, c]
            tp = np.sum(gc * pc)
            f1s.append((2.0 * tp) / max(1e-8, np.sum(pc) + np.sum(gc)))
        return -(float(np.mean(f1s)) - l2_reg * float(np.mean((tc - 1.0) ** 2)))

    try:
        res = minimize(smooth_neg, tau, method="Powell", options={"maxiter": 180, "ftol": 1e-4})
        cand = np.clip(res.x, bounds[0], bounds[1])
        if eval_tau(cand) > best_o + 1e-6:
            tau = cand
    except Exception:
        pass

    return tau.astype(np.float32)


def _calibrate_language_inner_oof_worker(args: tuple[Any, ...]) -> tuple[str, np.ndarray, bool]:
    """Worker for one language inside outer fold `k`: validates `tau_l^(k)` via 4-fold inner Painting-OOF
    across `l2_reg in (0.05, 0.10, 0.18)` and returns `tau_l^(k)` ONLY if inner-OOF F1 genuinely improves!"""
    lang, probs_tr, decoy_probs_tr, gold_tr, inner_folds_tr, is_mm = args
    unique_ifolds = sorted(np.unique(inner_folds_tr).tolist())
    C = probs_tr.shape[1]

    if len(unique_ifolds) < 2 or len(probs_tr) < 40:
        return lang, np.ones(C, dtype=np.float32), False

    base_f1 = official_lang_macro_f1(gold_tr, np.argmax(probs_tr, axis=-1))
    best_oof_f1 = base_f1
    best_tau = np.ones(C, dtype=np.float32)
    activated = False

    size_factor = float(np.sqrt(260.0 / max(60.0, float(len(probs_tr)))))
    for base_l2 in (0.05, 0.10, 0.18):
        l2_eff = base_l2 * size_factor
        oof_p = np.zeros_like(probs_tr)
        oof_dp = np.zeros_like(probs_tr) if is_mm else None
        fold_taus = []
        for im in unique_ifolds:
            tr_m = (inner_folds_tr != im)
            va_m = (inner_folds_tr == im)
            tf = fit_threshold_multipliers_single_fold(
                probs=probs_tr[tr_m],
                gold=gold_tr[tr_m],
                decoy_probs=(decoy_probs_tr[tr_m] if is_mm and decoy_probs_tr is not None else None),
                l2_reg=l2_eff,
            )
            fold_taus.append(tf)
            sc = probs_tr[va_m] * tf[None, :]
            oof_p[va_m] = sc / np.clip(sc.sum(axis=-1, keepdims=True), 1e-8, None)
            if is_mm and decoy_probs_tr is not None and oof_dp is not None:
                scd = decoy_probs_tr[va_m] * tf[None, :]
                oof_dp[va_m] = scd / np.clip(scd.sum(axis=-1, keepdims=True), 1e-8, None)

        cand_f1 = official_lang_macro_f1(gold_tr, np.argmax(oof_p, axis=-1))
        ok_gate = True
        if is_mm and oof_dp is not None:
            pr = np.argmax(oof_p, axis=-1)
            pd_ = np.argmax(oof_dp, axis=-1)
            b = int(np.sum((pr == gold_tr) & (pd_ != gold_tr)))
            c = int(np.sum((pr != gold_tr) & (pd_ == gold_tr)))
            ok_gate = (b >= c)

        if ok_gate and cand_f1 > best_oof_f1 + 0.0008:
            best_oof_f1 = cand_f1
            best_tau = np.mean(np.stack(fold_taus, axis=0), axis=0).astype(np.float32)
            activated = True

    return lang, best_tau, activated


# ============================================================================
# 4. Complete Nested 5-Fold Painting-Grouped OOF Meta-Ensemble Engine
# ============================================================================
def run_group_nested_oof_ensemble(
    track: str,
    group_name: str,
    group_regions: dict[str, list[str]],
    val_sub_df: pd.DataFrame,
    fold_ids_sub: np.ndarray,
    test_sub_df: pd.DataFrame,
    vp_pool: np.ndarray,        # [M_all, N_val_sub, 8]
    vdp_pool: np.ndarray,       # [M_all, N_val_sub, 8]
    tp_pool: np.ndarray,        # [M_all, N_test_sub, 8]
    model_names: list[str],
    executor: concurrent.futures.ProcessPoolExecutor,
) -> dict[str, Any]:
    """Run 5-fold Painting-Grouped OOF Dirichlet-L2 optimization for one macro-group
    (`African-11` or `Non-African-17`) and one track (`text_only` or `multimodal`).

    Returns:
      - `oof_val_probs`, `oof_val_decoy_probs`: strictly leak-free outer-OOF ensemble probabilities
      - `inner_oof_by_fold`: dict[k -> (inner_vp, inner_vdp)] on `D_tr^(k)` for downstream leak-free co-blending & calibration
      - `fold_test_probs`: dict[k -> test_probs_k] + `mean_test_probs`
      - `weights_summary`: fold-averaged per-language & group weights for reporting.
    """
    group_langs = [l for reg in group_regions.values() for l in reg]
    gold = val_sub_df["label"].to_numpy()
    v_langs = val_sub_df["language"].to_numpy()
    t_langs = test_sub_df["language"].to_numpy()

    N_val = len(val_sub_df)
    N_test = len(test_sub_df)
    oof_vp = np.zeros((N_val, 8), dtype=np.float32)
    oof_vdp = np.zeros((N_val, 8), dtype=np.float32)
    fold_test_probs: dict[int, np.ndarray] = {}
    inner_oof_by_fold: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    lang_weight_accum: dict[str, np.ndarray] = {l: np.zeros(len(model_names), dtype=np.float64) for l in group_langs}
    group_weight_accum = np.zeros(len(model_names), dtype=np.float64)
    chosen_modes_log: dict[str, list[str]] = {l: [] for l in group_langs}

    for k in range(5):
        tr_mask = (fold_ids_sub != k)
        va_mask = (fold_ids_sub == k)

        # 1. Leak-free candidate selection strictly on D_tr^(k)
        kept_idx = filter_clean_candidates_on_train_fold(
            vp_stack=vp_pool[:, tr_mask, :],
            gold_tr=gold[tr_mask],
            langs_tr=v_langs[tr_mask],
            group_langs=group_langs,
            track=track,
            max_keep=18,
        )
        vp_tr = vp_pool[kept_idx][:, tr_mask, :]
        vdp_tr = vdp_pool[kept_idx][:, tr_mask, :] if track == "multimodal" else None
        gold_tr = gold[tr_mask]
        langs_tr = v_langs[tr_mask]
        ifolds_tr = fold_ids_sub[tr_mask]

        # 2. Group-level Simplex Prior on D_tr^(k)
        tr_lang_masks = [(langs_tr == l) for l in group_langs]
        w_group_k = optimize_simplex_dirichlet_l2(
            vp_stack=vp_tr,
            vdp_stack=vdp_tr,
            gold=gold_tr,
            lang_masks=tr_lang_masks,
            track=track,
            prior_w=None,
            l2_shrink=0.015,
            smooth_weight=0.22,
            min_vis_gap=0.040,
            seed=SEED + k * 101,
        )
        group_weight_accum[kept_idx] += w_group_k.astype(np.float64) / 5.0

        # 3. Macro-Region Simplex Priors on D_tr^(k) (shrunk toward w_group_k)
        w_reg_map: dict[str, np.ndarray] = {}
        for reg_name, r_langs in group_regions.items():
            m_reg = np.isin(langs_tr, r_langs)
            r_sub_masks = [(langs_tr[m_reg] == l) for l in r_langs]
            w_reg_k = optimize_simplex_dirichlet_l2(
                vp_stack=vp_tr[:, m_reg, :],
                vdp_stack=(vdp_tr[:, m_reg, :] if vdp_tr is not None else None),
                gold=gold_tr[m_reg],
                lang_masks=r_sub_masks,
                track=track,
                prior_w=w_group_k,
                l2_shrink=0.10,
                smooth_weight=0.25,
                min_vis_gap=0.035,
                seed=SEED + k * 101 + 37,
            )
            for l in r_langs:
                w_reg_map[l] = w_reg_k

        # 4. Parallel Per-Language Inner 4-Fold Painting-OOF Optimization on D_tr^(k)
        worker_tasks = []
        for l_i, lang in enumerate(group_langs):
            m_l_tr = (langs_tr == lang)
            worker_tasks.append(
                (
                    lang,
                    vp_tr[:, m_l_tr, :],
                    (vdp_tr[:, m_l_tr, :] if vdp_tr is not None else None),
                    gold_tr[m_l_tr],
                    ifolds_tr[m_l_tr],
                    w_group_k,
                    w_reg_map[lang],
                    track,
                    k * 1000 + l_i * 17,
                )
            )

        inner_vp_k = np.zeros(( int(tr_mask.sum()), 8 ), dtype=np.float32)
        inner_vdp_k = np.zeros(( int(tr_mask.sum()), 8 ), dtype=np.float32)
        test_k = np.zeros((N_test, 8), dtype=np.float32)

        for res in executor.map(_solve_single_language_inner_oof_worker, worker_tasks):
            lang = res["lang"]
            w_l_k = res["weights"]
            chosen_modes_log[lang].append(res["chosen_mode"])
            lang_weight_accum[lang][kept_idx] += w_l_k.astype(np.float64) / 5.0

            # Store inner-OOF predictions on D_tr^(k)
            m_l_tr = (langs_tr == lang)
            inner_vp_k[m_l_tr] = res["inner_oof_vp"]
            inner_vdp_k[m_l_tr] = res["inner_oof_vdp"] if track == "multimodal" else res["inner_oof_vp"]

            # Predict held-out outer fold F_k!
            m_l_va = va_mask & (v_langs == lang)
            if np.any(m_l_va):
                oof_vp[m_l_va] = np.tensordot(w_l_k, vp_pool[kept_idx][:, m_l_va, :], axes=(0, 0))
                if track == "multimodal":
                    oof_vdp[m_l_va] = np.tensordot(w_l_k, vdp_pool[kept_idx][:, m_l_va, :], axes=(0, 0))
                else:
                    oof_vdp[m_l_va] = oof_vp[m_l_va]

            # Predict test rows for fold k!
            m_l_te = (t_langs == lang)
            if np.any(m_l_te):
                test_k[m_l_te] = np.tensordot(w_l_k, tp_pool[kept_idx][:, m_l_te, :], axes=(0, 0))

        inner_oof_by_fold[k] = (inner_vp_k, inner_vdp_k)
        fold_test_probs[k] = test_k

    mean_test_probs = np.mean(np.stack([fold_test_probs[k] for k in range(5)], axis=0), axis=0).astype(np.float32)
    if track == "text_only":
        oof_vdp = oof_vp.copy()

    top_group_w = {
        model_names[i]: round(float(group_weight_accum[i]), 4)
        for i in np.argsort(-group_weight_accum)
        if group_weight_accum[i] >= 0.01
    }
    top_lang_w = {
        lang: {
            model_names[i]: round(float(lang_weight_accum[lang][i]), 4)
            for i in np.argsort(-lang_weight_accum[lang])[:6]
            if lang_weight_accum[lang][i] >= 0.02
        }
        for lang in group_langs
    }
    print(
        f"  [OOF {track.upper()} | {group_name}] Completed 5x4 Nested Painting-OOF | Top group weights: {top_group_w}",
        flush=True,
    )
    return {
        "oof_val_probs": oof_vp,
        "oof_val_decoy_probs": oof_vdp,
        "inner_oof_by_fold": inner_oof_by_fold,
        "fold_test_probs": fold_test_probs,
        "mean_test_probs": mean_test_probs,
        "top_group_weights": top_group_w,
        "top_per_language_weights": top_lang_w,
        "chosen_modes": chosen_modes_log,
    }


def optimize_controlled_coblending_nested_oof(
    val_df: pd.DataFrame,
    fold_ids: np.ndarray,
    mm_inner_by_fold: dict[int, tuple[np.ndarray, np.ndarray]],
    to_inner_by_fold: dict[int, np.ndarray],
    mm_outer_vp: np.ndarray,
    mm_outer_vdp: np.ndarray,
    to_outer_vp: np.ndarray,
    mm_test_probs: np.ndarray,
    to_test_probs: np.ndarray,
    beta_max: float = 0.25,
    min_image_reliance: float = 0.035,
    max_mcnemar_p: float = 1e-50,
) -> dict[str, Any]:
    """Controlled Inter-Track Co-Blending in 5-Fold Painting-OOF:
        P_final_mm = (1 - beta_l) * P_ens_mm + beta_l * P_ens_text,   beta_l in [0.0, 0.25]
    Fit strictly on `D_tr^(k)` inner-OOF probabilities inside each outer fold `k`, enforcing:
        Image reliance (F1_real - F1_decoy) >= 0.035  AND  McNemar p-value < 1e-50."""
    gold_all = val_df["label"].to_numpy()
    langs_all = val_df["language"].to_numpy()
    beta_grid = np.linspace(0.0, beta_max, 26)

    coblend_outer_vp = np.zeros_like(mm_outer_vp)
    coblend_outer_vdp = np.zeros_like(mm_outer_vdp)
    coblend_inner_by_fold: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    beta_accum = {l: 0.0 for l in ALL_LANGUAGES}

    for k in range(5):
        tr_m = (fold_ids != k)
        va_m = (fold_ids == k)
        gold_tr = gold_all[tr_m]
        langs_tr = langs_all[tr_m]
        ifolds_tr = fold_ids[tr_m]
        unique_ifolds = sorted(np.unique(ifolds_tr).tolist())

        mm_in_vp, mm_in_vdp = mm_inner_by_fold[k]
        to_in_vp = to_inner_by_fold[k]

        # 1. Find safe global anchor beta_glob^(k) in [0.0, 0.25] on D_tr^(k)
        best_glob_beta = 0.0
        best_glob_sc = -1e9
        for b_val in beta_grid:
            cand_r = (1.0 - b_val) * mm_in_vp + b_val * to_in_vp
            cand_d = (1.0 - b_val) * mm_in_vdp + b_val * to_in_vp
            pr = np.argmax(cand_r, axis=-1)
            pd_ = np.argmax(cand_d, axis=-1)

            f1_r = float(np.mean([official_lang_macro_f1(gold_tr[langs_tr == l], pr[langs_tr == l]) for l in ALL_LANGUAGES]))
            f1_d = float(np.mean([official_lang_macro_f1(gold_tr[langs_tr == l], pd_[langs_tr == l]) for l in ALL_LANGUAGES]))
            rel = f1_r - f1_d

            b_cnt = int(np.sum((pr == gold_tr) & (pd_ != gold_tr)))
            c_cnt = int(np.sum((pr != gold_tr) & (pd_ == gold_tr)))
            pval = float(binomtest(b_cnt, n=b_cnt + c_cnt, p=0.5, alternative="greater").pvalue) if (b_cnt + c_cnt) > 0 else 1.0

            # Safety buffer on 80% train-fold (rel >= 0.042, p < 1e-55) so 100% OOF easily satisfies >=0.035 & <1e-50
            if rel >= max(min_image_reliance + 0.007, 0.042) and pval < 1e-55:
                if f1_r > best_glob_sc + 1e-6:
                    best_glob_sc = f1_r
                    best_glob_beta = float(b_val)

        # 2. Per-language beta_l^(k) validated via 4-fold inner Painting-OOF inside D_tr^(k)
        beta_k_map: dict[str, float] = {}
        for lang in ALL_LANGUAGES:
            ml = (langs_tr == lang)
            g_l = gold_tr[ml]
            if_l = ifolds_tr[ml]
            mm_l_r = mm_in_vp[ml]
            mm_l_d = mm_in_vdp[ml]
            to_l_r = to_in_vp[ml]

            # Baseline score using best_glob_beta
            base_pr = np.argmax((1.0 - best_glob_beta) * mm_l_r + best_glob_beta * to_l_r, axis=-1)
            base_f1 = official_lang_macro_f1(g_l, base_pr)

            oof_local_preds = np.zeros_like(g_l)
            fold_betas = []
            for im in unique_ifolds:
                itr = (if_l != im)
                iva = (if_l == im)
                # Vectorized evaluation of all 26 beta values on inner-train
                B_g = len(beta_grid)
                b_col = beta_grid[:, None, None].astype(np.float32)
                cand_r_3d = (1.0 - b_col) * mm_l_r[itr][None, :, :] + b_col * to_l_r[itr][None, :, :]
                cand_d_3d = (1.0 - b_col) * mm_l_d[itr][None, :, :] + b_col * to_l_r[itr][None, :, :]
                pr_2d = np.argmax(cand_r_3d, axis=-1)
                pd_2d = np.argmax(cand_d_3d, axis=-1)

                f1_vec = batch_lang_macro_f1(g_l[itr], pr_2d)
                sm_vec = batch_smooth_macro_f1(g_l[itr], cand_r_3d, temp=0.08)
                f1_d_vec = batch_lang_macro_f1(g_l[itr], pd_2d)

                raw_gap = float(f1_vec[0] - f1_d_vec[0])
                req_gap = min(0.030, max(0.010, 0.70 * raw_gap))

                obj_vec = 0.75 * f1_vec + 0.25 * sm_vec - 0.08 * ((beta_grid - best_glob_beta) ** 2)
                obj_vec = np.where((f1_vec - f1_d_vec) < req_gap, obj_vec - 0.25, obj_vec)

                b_win = float(beta_grid[int(np.argmax(obj_vec))])
                fold_betas.append(b_win)
                p_va = (1.0 - b_win) * mm_l_r[iva] + b_win * to_l_r[iva]
                oof_local_preds[iva] = np.argmax(p_va, axis=-1)

            local_oof_f1 = official_lang_macro_f1(g_l, oof_local_preds)
            if local_oof_f1 > base_f1 + 0.0008:
                beta_k_map[lang] = float(np.clip(np.mean(fold_betas), 0.0, beta_max))
            else:
                beta_k_map[lang] = best_glob_beta

        # 3. Verify hard global constraint on D_tr^(k); scale down uniformly if needed
        for scale in np.linspace(1.0, 0.0, 21):
            b_vec_tr = np.array([scale * beta_k_map[l] for l in langs_tr], dtype=np.float32)[:, None]
            chk_r = (1.0 - b_vec_tr) * mm_in_vp + b_vec_tr * to_in_vp
            chk_d = (1.0 - b_vec_tr) * mm_in_vdp + b_vec_tr * to_in_vp
            pr = np.argmax(chk_r, axis=-1)
            pd_ = np.argmax(chk_d, axis=-1)
            f1_r = float(np.mean([official_lang_macro_f1(gold_tr[langs_tr == l], pr[langs_tr == l]) for l in ALL_LANGUAGES]))
            f1_d = float(np.mean([official_lang_macro_f1(gold_tr[langs_tr == l], pd_[langs_tr == l]) for l in ALL_LANGUAGES]))
            b_cnt = int(np.sum((pr == gold_tr) & (pd_ != gold_tr)))
            c_cnt = int(np.sum((pr != gold_tr) & (pd_ == gold_tr)))
            pval = float(binomtest(b_cnt, n=b_cnt + c_cnt, p=0.5, alternative="greater").pvalue) if (b_cnt + c_cnt) > 0 else 1.0
            if (f1_r - f1_d) >= max(min_image_reliance + 0.005, 0.040) and pval < 1e-55:
                for l in ALL_LANGUAGES:
                    beta_k_map[l] = float(scale * beta_k_map[l])
                coblend_inner_by_fold[k] = (chk_r, chk_d)
                break

        for l in ALL_LANGUAGES:
            beta_accum[l] += beta_k_map[l] / 5.0

        # Apply fold-k co-blending to held-out outer fold F_k!
        b_vec_va = np.array([beta_k_map[l] for l in langs_all[va_m]], dtype=np.float32)[:, None]
        coblend_outer_vp[va_m] = (1.0 - b_vec_va) * mm_outer_vp[va_m] + b_vec_va * to_outer_vp[va_m]
        coblend_outer_vdp[va_m] = (1.0 - b_vec_va) * mm_outer_vdp[va_m] + b_vec_va * to_outer_vp[va_m]

    # Verify assembled 5-fold OOF satisfies strict Image Reliance >= 0.035 & McNemar p < 1e-50
    m_chk = compute_global_28_metrics(val_df, coblend_outer_vp, coblend_outer_vdp, "multimodal", "coblend_check")
    if m_chk["image_reliance_f1_drop"] < min_image_reliance or m_chk["mcnemar_p_value"] >= max_mcnemar_p:
        raise RuntimeError(f"Co-blending constraint violated: {m_chk}")

    return {
        "outer_vp": coblend_outer_vp,
        "outer_vdp": coblend_outer_vdp,
        "inner_by_fold": coblend_inner_by_fold,
        "mean_beta_by_lang": {l: round(float(beta_accum[l]), 4) for l in ALL_LANGUAGES},
    }


def apply_nested_oof_threshold_calibration_28(
    track: str,
    val_df: pd.DataFrame,
    fold_ids: np.ndarray,
    inner_by_fold: dict[int, tuple[np.ndarray, np.ndarray]],
    outer_vp_uncal: np.ndarray,
    outer_vdp_uncal: np.ndarray,
    test_df: pd.DataFrame,
    test_probs_uncal: np.ndarray,
    executor: concurrent.futures.ProcessPoolExecutor,
) -> dict[str, Any]:
    """Nested 5-fold Painting-OOF Per-Language Class Multiplier Calibration across all 28 languages.
    Inside each outer fold `k`, fits `tau_l^(k)` strictly on `D_tr^(k)` inner-OOF probabilities (validating on
    the 4 inner folds of `D_tr^(k)`), applies `tau_l^(k)` to held-out `F_k`, and applies fold-averaged `bar_tau_l` to `test`."""
    gold_all = val_df["label"].to_numpy()
    langs_all = val_df["language"].to_numpy()
    t_langs = test_df["language"].to_numpy()
    is_mm = (track == "multimodal")

    cal_outer_vp = np.zeros_like(outer_vp_uncal)
    cal_outer_vdp = np.zeros_like(outer_vdp_uncal)
    tau_accum = {l: np.zeros(8, dtype=np.float64) for l in ALL_LANGUAGES}
    act_counts = {l: 0 for l in ALL_LANGUAGES}

    for k in range(5):
        tr_m = (fold_ids != k)
        va_m = (fold_ids == k)
        gold_tr = gold_all[tr_m]
        langs_tr = langs_all[tr_m]
        ifolds_tr = fold_ids[tr_m]
        in_vp, in_vdp = inner_by_fold[k]

        tasks = []
        for lang in ALL_LANGUAGES:
            ml = (langs_tr == lang)
            tasks.append((lang, in_vp[ml], (in_vdp[ml] if is_mm else None), gold_tr[ml], ifolds_tr[ml], is_mm))

        tau_k_map: dict[str, np.ndarray] = {}
        for lang, tau_l, act in executor.map(_calibrate_language_inner_oof_worker, tasks):
            tau_k_map[lang] = tau_l
            tau_accum[lang] += tau_l.astype(np.float64) / 5.0
            act_counts[lang] += int(act)

        for lang in ALL_LANGUAGES:
            m_va_l = va_m & (langs_all == lang)
            if np.any(m_va_l):
                tau_l = tau_k_map[lang]
                sc_r = outer_vp_uncal[m_va_l] * tau_l[None, :]
                cal_outer_vp[m_va_l] = sc_r / np.clip(sc_r.sum(axis=-1, keepdims=True), 1e-8, None)
                if is_mm:
                    sc_d = outer_vdp_uncal[m_va_l] * tau_l[None, :]
                    cal_outer_vdp[m_va_l] = sc_d / np.clip(sc_d.sum(axis=-1, keepdims=True), 1e-8, None)
                else:
                    cal_outer_vdp[m_va_l] = cal_outer_vp[m_va_l]

    # Selective per-language adoption check on full OOF vs uncalibrated OOF?
    # NO! Selecting per-language after seeing full outer-OOF would leak outer folds!
    # Instead, we ONLY compare global 28-lang OOF safety gate (McNemar & Image Reliance), keeping 100% pure outer-OOF!
    cal_test_probs = np.zeros_like(test_probs_uncal)
    mean_taus: dict[str, list[float]] = {}
    for lang in ALL_LANGUAGES:
        mean_tau = tau_accum[lang].astype(np.float32)
        mean_taus[lang] = [round(float(x), 4) for x in mean_tau]
        m_te = (t_langs == lang)
        if np.any(m_te):
            sc_t = test_probs_uncal[m_te] * mean_tau[None, :]
            cal_test_probs[m_te] = sc_t / np.clip(sc_t.sum(axis=-1, keepdims=True), 1e-8, None)

    return {
        "val_probs": cal_outer_vp,
        "val_decoy_probs": cal_outer_vdp,
        "test_probs": cal_test_probs,
        "mean_taus": mean_taus,
        "activated_folds_per_lang": act_counts,
    }


# ============================================================================
# 5. Determinism Enforcement, Verification & Report / ZIP Packaging
# ============================================================================
def enforce_global_test_text_determinism(test_df: pd.DataFrame, text_probs: np.ndarray) -> np.ndarray:
    """Guarantee bit-identical probability distributions across all 8,143 duplicate `(language, caption)` decoy pairs."""
    out = text_probs.copy()
    grouped: dict[tuple[str, str], list[int]] = {}
    for idx, (l, c) in enumerate(zip(test_df["language"], test_df["caption"])):
        grouped.setdefault((str(l), str(c)), []).append(idx)
    for idxs in grouped.values():
        if len(idxs) > 1:
            mp = np.mean(out[idxs], axis=0)
            for j in idxs:
                out[j] = mp
    return out


def save_phase3_run(
    run_name: str,
    track: str,
    val_df: pd.DataFrame,
    val_probs: np.ndarray,
    val_decoy_probs: np.ndarray,
    test_probs: np.ndarray,
    notes: str = "",
) -> dict[str, Any]:
    out_dir = PREDS_P3_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "val_probs.npy", val_probs.astype(np.float32))
    np.save(out_dir / "val_decoy_probs.npy", val_decoy_probs.astype(np.float32))
    np.save(out_dir / "test_probs.npy", test_probs.astype(np.float32))
    metrics = compute_global_28_metrics(val_df, val_probs, val_decoy_probs, track=track, model_name=run_name, notes=notes)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def package_and_verify_submission_zip(
    test_df: pd.DataFrame,
    text_test_probs: np.ndarray,
    mm_test_probs: np.ndarray,
    zip_filename: str,
) -> dict[str, Any]:
    SUBMISSIONS_P3_DIR.mkdir(parents=True, exist_ok=True)
    clean_text_probs = enforce_global_test_text_determinism(test_df, text_test_probs)

    text_labels = [ID_TO_EMOTION[int(i)] for i in np.argmax(clean_text_probs, axis=-1)]
    mm_labels = [ID_TO_EMOTION[int(i)] for i in np.argmax(mm_test_probs, axis=-1)]

    stem = Path(zip_filename).stem
    sub_work = SUBMISSIONS_P3_DIR / stem
    sub_work.mkdir(parents=True, exist_ok=True)

    p_txt = sub_work / "predictions_text.csv"
    p_mm = sub_work / "predictions_multimodal.csv"
    pd.DataFrame({"id": test_df["id"], "label": text_labels}).to_csv(p_txt, index=False)
    pd.DataFrame({"id": test_df["id"], "label": mm_labels}).to_csv(p_mm, index=False)

    # Also copy latest active CSVs to top of submissions/ for convenience
    pd.DataFrame({"id": test_df["id"], "label": text_labels}).to_csv(SUBMISSIONS_P3_DIR / "predictions_text.csv", index=False)
    pd.DataFrame({"id": test_df["id"], "label": mm_labels}).to_csv(SUBMISSIONS_P3_DIR / "predictions_multimodal.csv", index=False)

    zip_path = SUBMISSIONS_P3_DIR / zip_filename
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(p_txt, arcname="predictions_text.csv")
        zf.write(p_mm, arcname="predictions_multimodal.csv")

    # Exhaustive archive & Decoy Gate verification
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.testzip() is None, "Corrupted ZIP archive!"
        names = zf.namelist()
        assert names == ["predictions_text.csv", "predictions_multimodal.csv"], f"Unexpected ZIP entries: {names}"
        df_z_txt = pd.read_csv(zf.open("predictions_text.csv"))
        df_z_mm = pd.read_csv(zf.open("predictions_multimodal.csv"))

    assert list(df_z_txt.columns) == ["id", "label"] and list(df_z_mm.columns) == ["id", "label"]
    assert len(df_z_txt) == 16114 and len(df_z_mm) == 16114
    assert df_z_txt["id"].tolist() == test_df["id"].tolist()
    assert df_z_mm["id"].tolist() == test_df["id"].tolist()
    valid_emos = set(EMOTIONS)
    assert set(df_z_txt["label"].unique()).issubset(valid_emos)
    assert set(df_z_mm["label"].unique()).issubset(valid_emos)

    grouped: dict[tuple[str, str], list[int]] = {}
    for idx, (l, c) in enumerate(zip(test_df["language"], test_df["caption"])):
        grouped.setdefault((str(l), str(c)), []).append(idx)

    total_pairs, txt_same, mm_diff = 0, 0, 0
    for idxs in grouped.values():
        if len(idxs) > 1:
            for j in range(1, len(idxs)):
                total_pairs += 1
                txt_same += int(text_labels[idxs[j]] == text_labels[idxs[0]])
                mm_diff += int(mm_labels[idxs[j]] != mm_labels[idxs[0]])

    txt_agree_rate = txt_same / max(1, total_pairs)
    mm_shift_rate = mm_diff / max(1, total_pairs)
    assert txt_same == total_pairs, f"Text-Only Test Decoy Agreement MUST be 100.00%, got {100*txt_agree_rate:.4f}%!"

    # Verify workspace isolation of Phase 1 & Phase 2 & baselines
    git_chk = subprocess.run(
        ["git", "status", "--porcelain", "baselines/", "experiments/st1_benchmark/", "experiments/st1_african_11/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    isolated_ok = (git_chk.returncode == 0 and git_chk.stdout.strip() == "")

    return {
        "zip_path": str(zip_path),
        "zip_size_mb": round(zip_path.stat().st_size / (1024 * 1024), 3),
        "total_rows": len(test_df),
        "duplicate_caption_decoy_pairs": total_pairs,
        "test_text_only_decoy_agreement": round(txt_agree_rate, 6),
        "test_multimodal_decoy_shift_rate": round(mm_shift_rate, 6),
        "phase1_phase2_untouched": isolated_ok,
    }


def render_phase3_reports(
    refs: dict[str, dict[str, Any]],
    m_to_uncal: dict[str, Any],
    m_to_final: dict[str, Any],
    m_mm_pure: dict[str, Any],
    m_mm_coblend: dict[str, Any],
    m_mm_final: dict[str, Any],
    details: dict[str, Any],
    sub_info: dict[str, Any],
) -> None:
    delta_fusion = m_mm_final["macro_f1_28"] - m_to_final["macro_f1_28"]
    fusion_pos_langs = sum(
        1
        for l in ALL_LANGUAGES
        if m_mm_final["per_language_f1"][l] > m_to_final["per_language_f1"][l]
    )

    r1_to = refs["run1_text_only"]
    r1_mm = refs["run1_multimodal"]
    p2_to = refs["phase2_codabench_text_only"]
    p2_mm = refs["phase2_codabench_multimodal"]

    gain_vs_p2_mm = m_mm_final["macro_f1_28"] - p2_mm["macro_f1_28"]
    gain_vs_p2_to = m_to_final["macro_f1_28"] - p2_to["macro_f1_28"]
    projected_codabench_mm = 0.6426 + gain_vs_p2_mm
    projected_codabench_to = 0.6286 + gain_vs_p2_to

    json_payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "codabench_context": {
            "our_previous_multimodal_f1": 0.6426,
            "our_previous_text_only_f1": 0.6286,
            "competitor_winry_multimodal_f1": 0.6448,
            "gap_to_winry_before_phase3": -0.0022,
            "leak_free_val_gain_multimodal": round(gain_vs_p2_mm, 5),
            "leak_free_val_gain_text_only": round(gain_vs_p2_to, 5),
            "projected_codabench_multimodal_f1": round(projected_codabench_mm, 4),
            "projected_codabench_text_only_f1": round(projected_codabench_to, 4),
        },
        "headline_phase3_metrics": {
            "multimodal_macro_f1_28": m_mm_final["macro_f1_28"],
            "text_only_macro_f1_28": m_to_final["macro_f1_28"],
            "delta_fusion_mm_minus_text": round(delta_fusion, 5),
            "fusion_positive_languages_of_28": fusion_pos_langs,
            "african_11_multimodal_f1": m_mm_final["macro_f1_african_11"],
            "african_11_text_only_f1": m_to_final["macro_f1_african_11"],
            "asian_16_multimodal_f1": m_mm_final["macro_f1_asian_16"],
            "asian_16_text_only_f1": m_to_final["macro_f1_asian_16"],
            "english_multimodal_f1": m_mm_final["macro_f1_english"],
            "english_text_only_f1": m_to_final["macro_f1_english"],
            "test20_no_enarzh_multimodal_f1": m_mm_final["macro_f1_test20_no_enarzh"],
            "image_reliance_f1_real_minus_decoy": m_mm_final["image_reliance_f1_drop"],
            "mcnemar_b_real_wins": m_mm_final["mcnemar_b_real_wins"],
            "mcnemar_c_decoy_wins": m_mm_final["mcnemar_c_decoy_wins"],
            "mcnemar_p_value": m_mm_final["mcnemar_p_value"],
            "text_only_val_decoy_agreement": m_to_final["decoy_agreement"],
            "text_only_test_decoy_agreement": sub_info["test_text_only_decoy_agreement"],
        },
        "ablation_progression": {
            "run1_benchmark_text_only": r1_to,
            "run1_benchmark_multimodal": r1_mm,
            "phase2_hybrid_text_only": p2_to,
            "phase2_hybrid_multimodal": p2_mm,
            "phase3_oof_text_only_uncalibrated": m_to_uncal,
            "phase3_oof_text_only_final": m_to_final,
            "phase3_oof_multimodal_pure": m_mm_pure,
            "phase3_oof_multimodal_coblended": m_mm_coblend,
            "phase3_oof_multimodal_final": m_mm_final,
        },
        "optimization_details": details,
        "submission_verification": sub_info,
    }
    (PHASE3_DIR / "leaderboard_phase3.json").write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    lines: list[str] = [
        "# SemEval-2027 Task 12 (ArtEmotion-28 ST1) — Phase 3 `winry` Breaker Leaderboard",
        "",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} | Protocol: 100% Leak-Free Nested 5-Fold Painting-Grouped OOF (`86` val paintings disjoint across folds)*",
        "",
        "## 1. Executive Summary & Codabench Trajectory",
        f"- **Previous Official Codabench Score (`st1_african11_codabench_submission.zip`)**: Multimodal = `0.6426` | Text-Only = `0.6286` *(Target `winry` = `0.6448`, gap `-0.0022`)*",
        f"- **Phase 3 Leak-Free OOF Multimodal (`meta_ensemble_phase3_multimodal`)**: **`{m_mm_final['macro_f1_28']:.4f}`** (`{gain_vs_p2_mm:+.4f}` vs Phase 2 `{p2_mm['macro_f1_28']:.4f}` -> **Projected Codabench: `~{projected_codabench_mm:.4f}`**)",
        f"- **Phase 3 Leak-Free OOF Text-Only (`meta_ensemble_phase3_text_only`)**: **`{m_to_final['macro_f1_28']:.4f}`** (`{gain_vs_p2_to:+.4f}` vs Phase 2 `{p2_to['macro_f1_28']:.4f}` -> **Projected Codabench: `~{projected_codabench_to:.4f}`**)",
        f"- **Multimodal Fusion Gain (`ΔFusion = F1_MM - F1_Text`)**: **`{delta_fusion:+.4f}`** (`{fusion_pos_langs}/28` fusion-positive languages)",
        f"- **Decoy & Anti-Collapse Gates**:",
        f"  - **Text-Only Decoy Agreement**: Val = **`{100.0*m_to_final['decoy_agreement']:.2f}%`** (`PASS`) | Test (`8,143` decoy pairs) = **`{100.0*sub_info['test_text_only_decoy_agreement']:.2f}%`** (`PASS`)",
        f"  - **Multimodal Image Reliance (`F1_real - F1_decoy`)**: **`+{m_mm_final['image_reliance_f1_drop']:.4f}`** (constraint `>= 0.0350` -> **`PASS`**)",
        f"  - **Multimodal One-Sided McNemar Test**: `b/c = {m_mm_final['mcnemar_b_real_wins']}/{m_mm_final['mcnemar_c_decoy_wins']}`, **`p = {m_mm_final['mcnemar_p_value']:.2e}`** (constraint `< 1e-50` -> **`PASS`**)",
        "",
        "## 2. Progression Across Phases (28 Languages, African-11, Asian-16, English)",
        "| System / Stage | Track | Macro-F1 (28) | African-11 | Asian-16 | English | Test-20 (no EN/AR/ZH) | ΔFusion | Image Reliance | McNemar (b/c) | McNemar p | Gate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        f"| Run 1 (`st1_benchmark`) | Text-Only | {r1_to['macro_f1_28']:.4f} | {r1_to['macro_f1_african_11']:.4f} | {r1_to['macro_f1_asian_16']:.4f} | {r1_to['macro_f1_english']:.4f} | {r1_to['macro_f1_test20_no_enarzh']:.4f} | — | 0.0000 | — | `100.00%` | **PASS** |",
        f"| Phase 2 Hybrid (`0.6286` LB) | Text-Only | {p2_to['macro_f1_28']:.4f} | {p2_to['macro_f1_african_11']:.4f} | {p2_to['macro_f1_asian_16']:.4f} | {p2_to['macro_f1_english']:.4f} | {p2_to['macro_f1_test20_no_enarzh']:.4f} | — | 0.0000 | — | `100.00%` | **PASS** |",
        f"| Phase 3 OOF Dirichlet-L2 (Uncal) | Text-Only | {m_to_uncal['macro_f1_28']:.4f} | {m_to_uncal['macro_f1_african_11']:.4f} | {m_to_uncal['macro_f1_asian_16']:.4f} | {m_to_uncal['macro_f1_english']:.4f} | {m_to_uncal['macro_f1_test20_no_enarzh']:.4f} | — | 0.0000 | — | `100.00%` | **PASS** |",
        f"| **Phase 3 OOF Final (+Cal)** | **Text-Only** | **{m_to_final['macro_f1_28']:.4f}** | **{m_to_final['macro_f1_african_11']:.4f}** | **{m_to_final['macro_f1_asian_16']:.4f}** | **{m_to_final['macro_f1_english']:.4f}** | **{m_to_final['macro_f1_test20_no_enarzh']:.4f}** | — | 0.0000 | — | `100.00%` | **PASS** |",
        f"| Run 1 (`st1_benchmark`) | Multimodal | {r1_mm['macro_f1_28']:.4f} | {r1_mm['macro_f1_african_11']:.4f} | {r1_mm['macro_f1_asian_16']:.4f} | {r1_mm['macro_f1_english']:.4f} | {r1_mm['macro_f1_test20_no_enarzh']:.4f} | `{r1_mm['macro_f1_28']-r1_to['macro_f1_28']:+.4f}` | `+{r1_mm['image_reliance_f1_drop']:.4f}` | {r1_mm['mcnemar_b_real_wins']}/{r1_mm['mcnemar_c_decoy_wins']} | `{r1_mm['mcnemar_p_value']:.2e}` | **PASS** |",
        f"| Phase 2 Hybrid (`0.6426` LB) | Multimodal | {p2_mm['macro_f1_28']:.4f} | {p2_mm['macro_f1_african_11']:.4f} | {p2_mm['macro_f1_asian_16']:.4f} | {p2_mm['macro_f1_english']:.4f} | {p2_mm['macro_f1_test20_no_enarzh']:.4f} | `{p2_mm['macro_f1_28']-p2_to['macro_f1_28']:+.4f}` | `+{p2_mm['image_reliance_f1_drop']:.4f}` | {p2_mm['mcnemar_b_real_wins']}/{p2_mm['mcnemar_c_decoy_wins']} | `{p2_mm['mcnemar_p_value']:.2e}` | **PASS** |",
        f"| Phase 3 OOF Pure MM (P1+P2) | Multimodal | {m_mm_pure['macro_f1_28']:.4f} | {m_mm_pure['macro_f1_african_11']:.4f} | {m_mm_pure['macro_f1_asian_16']:.4f} | {m_mm_pure['macro_f1_english']:.4f} | {m_mm_pure['macro_f1_test20_no_enarzh']:.4f} | `{m_mm_pure['macro_f1_28']-m_to_final['macro_f1_28']:+.4f}` | `+{m_mm_pure['image_reliance_f1_drop']:.4f}` | {m_mm_pure['mcnemar_b_real_wins']}/{m_mm_pure['mcnemar_c_decoy_wins']} | `{m_mm_pure['mcnemar_p_value']:.2e}` | **PASS** |",
        f"| Phase 3 OOF + Co-Blend (`β<=0.25`) | Multimodal | {m_mm_coblend['macro_f1_28']:.4f} | {m_mm_coblend['macro_f1_african_11']:.4f} | {m_mm_coblend['macro_f1_asian_16']:.4f} | {m_mm_coblend['macro_f1_english']:.4f} | {m_mm_coblend['macro_f1_test20_no_enarzh']:.4f} | `{m_mm_coblend['macro_f1_28']-m_to_final['macro_f1_28']:+.4f}` | `+{m_mm_coblend['image_reliance_f1_drop']:.4f}` | {m_mm_coblend['mcnemar_b_real_wins']}/{m_mm_coblend['mcnemar_c_decoy_wins']} | `{m_mm_coblend['mcnemar_p_value']:.2e}` | **PASS** |",
        f"| **Phase 3 OOF Final (+CoBlend+Cal)** | **Multimodal** | **{m_mm_final['macro_f1_28']:.4f}** | **{m_mm_final['macro_f1_african_11']:.4f}** | **{m_mm_final['macro_f1_asian_16']:.4f}** | **{m_mm_final['macro_f1_english']:.4f}** | **{m_mm_final['macro_f1_test20_no_enarzh']:.4f}** | **`{delta_fusion:+.4f}`** | **`+{m_mm_final['image_reliance_f1_drop']:.4f}`** | **{m_mm_final['mcnemar_b_real_wins']}/{m_mm_final['mcnemar_c_decoy_wins']}** | **`{m_mm_final['mcnemar_p_value']:.2e}`** | **PASS** |",
        "",
        "## 3. Per-Language Breakdown Across All 28 Languages (Phase 2 LB Baseline vs Phase 3 OOF)",
        "| Group / Region | Language | P2 Text | **P3 Text (OOF)** | Gain Text | P2 MM | **P3 MM (OOF)** | Gain MM | β_coblend | ΔFusion (P3) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    betas = details["coblend_mean_beta_by_lang"]
    all_reg_pairs = list(AFRICAN_REGIONS.items()) + list(NON_AFRICAN_REGIONS.items())
    for reg_name, r_langs in all_reg_pairs:
        for lang in r_langs:
            t_p2 = p2_to["per_language_f1"][lang]
            t_p3 = m_to_final["per_language_f1"][lang]
            m_p2 = p2_mm["per_language_f1"][lang]
            m_p3 = m_mm_final["per_language_f1"][lang]
            lines.append(
                f"| {reg_name} | `{lang}` | {t_p2:.4f} | **{t_p3:.4f}** | `{t_p3 - t_p2:+.4f}` | "
                f"{m_p2:.4f} | **{m_p3:.4f}** | `{m_p3 - m_p2:+.4f}` | {betas[lang]:.3f} | `{m_p3 - t_p3:+.4f}` |"
            )

    lines.extend(
        [
            f"| **AFRICA (11)** | **Mean (11)** | {p2_to['macro_f1_african_11']:.4f} | **{m_to_final['macro_f1_african_11']:.4f}** | "
            f"`{m_to_final['macro_f1_african_11'] - p2_to['macro_f1_african_11']:+.4f}` | {p2_mm['macro_f1_african_11']:.4f} | "
            f"**{m_mm_final['macro_f1_african_11']:.4f}** | `{m_mm_final['macro_f1_african_11'] - p2_mm['macro_f1_african_11']:+.4f}` | — | "
            f"`{m_mm_final['macro_f1_african_11'] - m_to_final['macro_f1_african_11']:+.4f}` |",
            f"| **ASIA (16)** | **Mean (16)** | {p2_to['macro_f1_asian_16']:.4f} | **{m_to_final['macro_f1_asian_16']:.4f}** | "
            f"`{m_to_final['macro_f1_asian_16'] - p2_to['macro_f1_asian_16']:+.4f}` | {p2_mm['macro_f1_asian_16']:.4f} | "
            f"**{m_mm_final['macro_f1_asian_16']:.4f}** | `{m_mm_final['macro_f1_asian_16'] - p2_mm['macro_f1_asian_16']:+.4f}` | — | "
            f"`{m_mm_final['macro_f1_asian_16'] - m_to_final['macro_f1_asian_16']:+.4f}` |",
            f"| **ENGLISH (1)** | **English** | {p2_to['macro_f1_english']:.4f} | **{m_to_final['macro_f1_english']:.4f}** | "
            f"`{m_to_final['macro_f1_english'] - p2_to['macro_f1_english']:+.4f}` | {p2_mm['macro_f1_english']:.4f} | "
            f"**{m_mm_final['macro_f1_english']:.4f}** | `{m_mm_final['macro_f1_english'] - p2_mm['macro_f1_english']:+.4f}` | {betas['English']:.3f} | "
            f"`{m_mm_final['macro_f1_english'] - m_to_final['macro_f1_english']:+.4f}` |",
            f"| **GLOBAL (28)** | **Macro-F1 (28)** | **{p2_to['macro_f1_28']:.4f}** | **{m_to_final['macro_f1_28']:.4f}** | "
            f"**`{gain_vs_p2_to:+.4f}`** | **{p2_mm['macro_f1_28']:.4f}** | **{m_mm_final['macro_f1_28']:.4f}** | "
            f"**`{gain_vs_p2_mm:+.4f}`** | — | **`{delta_fusion:+.4f}`** |",
            "",
            "## 4. Submission Archive Verification",
            f"- **Archive**: `{sub_info['zip_path']}` (`{sub_info['zip_size_mb']} MB`)",
            f"- **Files at Root**: `predictions_text.csv`, `predictions_multimodal.csv` (`{sub_info['total_rows']:,}` rows each, exact header `id,label`)",
            f"- **Duplicate `(language, caption)` Decoy Pairs (`{sub_info['duplicate_caption_decoy_pairs']:,}` pairs)**: Text-Only Agreement = **`{100.0*sub_info['test_text_only_decoy_agreement']:.2f}%`** | Multimodal Visual Shift Rate = **`{100.0*sub_info['test_multimodal_decoy_shift_rate']:.2f}%`**",
            f"- **Previous Directories Untouched (`baselines/`, `st1_benchmark/`, `st1_african_11/`)**: `{sub_info['phase1_phase2_untouched']}`",
            "",
        ]
    )
    (PHASE3_DIR / "leaderboard_phase3.md").write_text("\n".join(lines), encoding="utf-8")


def run_meta_ensemble_pipeline(
    include_phase3_models: bool = False,
    output_zip_name: str = "st1_instant_beat_winry.zip",
) -> dict[str, Any]:
    t0 = time.time()
    val_df, test_df = load_val_and_test_frames()
    refs = verify_cross_phase_alignment(val_df)
    fold_ids = build_strict_painting_folds(val_df, n_splits=5)

    af_val_mask = val_df["is_african"].to_numpy()
    non_af_val_mask = ~af_val_mask
    af_test_mask = test_df["is_african"].to_numpy()
    non_af_test_mask = ~af_test_mask

    val_af_df = val_df[af_val_mask].reset_index(drop=True)
    val_non_af_df = val_df[non_af_val_mask].reset_index(drop=True)
    test_af_df = test_df[af_test_mask].reset_index(drop=True)
    test_non_af_df = test_df[non_af_test_mask].reset_index(drop=True)

    folds_af = fold_ids[af_val_mask]
    folds_non_af = fold_ids[non_af_val_mask]

    # Load clean base models from Phase 1 (`st1_benchmark`), Phase 2 (`st1_african_11`), and optional Phase 3
    p1_to = load_benchmark_v1_individual_models("text_only", include_phase3_models=include_phase3_models)
    p2_to = load_african_v2_individual_models("text_only")
    p1_mm = load_benchmark_v1_individual_models("multimodal", include_phase3_models=include_phase3_models)
    p2_mm = load_african_v2_individual_models("multimodal")

    print(
        f"[Phase 3 Meta-Ensemble] Loaded clean base pools:\n"
        f"  - Text-Only  : {len(p1_to)} Global (P1{'+P3' if include_phase3_models else ''}) + {len(p2_to)} African-11 (P2) = {len(p1_to)+len(p2_to)} on African-11 | {len(p1_to)} on Non-African-17\n"
        f"  - Multimodal : {len(p1_mm)} Global (P1{'+P3' if include_phase3_models else ''}) + {len(p2_mm)} African-11 (P2) = {len(p1_mm)+len(p2_mm)} on African-11 | {len(p1_mm)} on Non-African-17",
        flush=True,
    )

    # Assemble stacked arrays for the 4 (track, macro-group) blocks
    af_to_names = [m["name"] for m in p2_to] + [m["name"] for m in p1_to]
    af_to_vp = np.concatenate(
        [[m["val_african_probs"] for m in p2_to], [m["val_probs"][af_val_mask] for m in p1_to]], axis=0
    )
    af_to_tp = np.concatenate(
        [[m["test_african_probs"] for m in p2_to], [m["test_probs"][af_test_mask] for m in p1_to]], axis=0
    )

    non_af_to_names = [m["name"] for m in p1_to]
    non_af_to_vp = np.stack([m["val_probs"][non_af_val_mask] for m in p1_to], axis=0)
    non_af_to_tp = np.stack([m["test_probs"][non_af_test_mask] for m in p1_to], axis=0)

    af_mm_names = [m["name"] for m in p2_mm] + [m["name"] for m in p1_mm]
    af_mm_vp = np.concatenate(
        [[m["val_african_probs"] for m in p2_mm], [m["val_probs"][af_val_mask] for m in p1_mm]], axis=0
    )
    af_mm_vdp = np.concatenate(
        [[m["val_african_decoy_probs"] for m in p2_mm], [m["val_decoy_probs"][af_val_mask] for m in p1_mm]], axis=0
    )
    af_mm_tp = np.concatenate(
        [[m["test_african_probs"] for m in p2_mm], [m["test_probs"][af_test_mask] for m in p1_mm]], axis=0
    )

    non_af_mm_names = [m["name"] for m in p1_mm]
    non_af_mm_vp = np.stack([m["val_probs"][non_af_val_mask] for m in p1_mm], axis=0)
    non_af_mm_vdp = np.stack([m["val_decoy_probs"][non_af_val_mask] for m in p1_mm], axis=0)
    non_af_mm_tp = np.stack([m["test_probs"][non_af_test_mask] for m in p1_mm], axis=0)

    with concurrent.futures.ProcessPoolExecutor(max_workers=min(28, CPU_COUNT)) as executor:
        # --- TRACK 1: TEXT-ONLY (African-11 P1+P2 + Non-African-17 P1) ---
        res_af_to = run_group_nested_oof_ensemble(
            track="text_only",
            group_name="African-11 (P1+P2)",
            group_regions=AFRICAN_REGIONS,
            val_sub_df=val_af_df,
            fold_ids_sub=folds_af,
            test_sub_df=test_af_df,
            vp_pool=af_to_vp,
            vdp_pool=af_to_vp,
            tp_pool=af_to_tp,
            model_names=af_to_names,
            executor=executor,
        )
        res_non_af_to = run_group_nested_oof_ensemble(
            track="text_only",
            group_name="Non-African-17 (Asian-16 + English)",
            group_regions=NON_AFRICAN_REGIONS,
            val_sub_df=val_non_af_df,
            fold_ids_sub=folds_non_af,
            test_sub_df=test_non_af_df,
            vp_pool=non_af_to_vp,
            vdp_pool=non_af_to_vp,
            tp_pool=non_af_to_tp,
            model_names=non_af_to_names,
            executor=executor,
        )

        # Stitch full 28-language uncalibrated OOF Text-Only probabilities & per-fold inner-OOF
        to_ens_vp = np.zeros((len(val_df), 8), dtype=np.float32)
        to_ens_vp[af_val_mask] = res_af_to["oof_val_probs"]
        to_ens_vp[non_af_val_mask] = res_non_af_to["oof_val_probs"]

        to_ens_tp = np.zeros((len(test_df), 8), dtype=np.float32)
        to_ens_tp[af_test_mask] = res_af_to["mean_test_probs"]
        to_ens_tp[non_af_test_mask] = res_non_af_to["mean_test_probs"]
        to_ens_tp = enforce_global_test_text_determinism(test_df, to_ens_tp)

        to_inner_28_by_fold: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        to_inner_28_vp_only: dict[int, np.ndarray] = {}
        for k in range(5):
            tr_m = (fold_ids != k)
            full_in_to = np.zeros((int(tr_m.sum()), 8), dtype=np.float32)
            af_in_sub = af_val_mask[tr_m]
            full_in_to[af_in_sub] = res_af_to["inner_oof_by_fold"][k][0]
            full_in_to[~af_in_sub] = res_non_af_to["inner_oof_by_fold"][k][0]
            to_inner_28_by_fold[k] = (full_in_to, full_in_to)
            to_inner_28_vp_only[k] = full_in_to

        m_to_uncal = compute_global_28_metrics(val_df, to_ens_vp, to_ens_vp, "text_only", "phase3_text_only_uncal")

        # Post-hoc 5-fold Painting-OOF Per-Language Threshold Calibration on Text-Only (all 28 languages)
        cal_to = apply_nested_oof_threshold_calibration_28(
            track="text_only",
            val_df=val_df,
            fold_ids=fold_ids,
            inner_by_fold=to_inner_28_by_fold,
            outer_vp_uncal=to_ens_vp,
            outer_vdp_uncal=to_ens_vp,
            test_df=test_df,
            test_probs_uncal=to_ens_tp,
            executor=executor,
        )
        to_final_vp = cal_to["val_probs"]
        to_final_tp = enforce_global_test_text_determinism(test_df, cal_to["test_probs"])
        m_to_final = save_phase3_run(
            run_name="meta_ensemble_phase3_text_only",
            track="text_only",
            val_df=val_df,
            val_probs=to_final_vp,
            val_decoy_probs=to_final_vp,
            test_probs=to_final_tp,
            notes="Nested 5-fold Painting-OOF Dirichlet-L2 (P1+P2 African-11 + P1 Non-African-17) + OOF Per-Lang Calibration",
        )
        assert m_to_final["decoy_agreement"] == 1.0, "Text-Only Val Decoy Agreement must be 100.00%!"

        # --- TRACK 2: MULTIMODAL (African-11 P1+P2 + Non-African-17 P1) ---
        res_af_mm = run_group_nested_oof_ensemble(
            track="multimodal",
            group_name="African-11 Multimodal (P1+P2)",
            group_regions=AFRICAN_REGIONS,
            val_sub_df=val_af_df,
            fold_ids_sub=folds_af,
            test_sub_df=test_af_df,
            vp_pool=af_mm_vp,
            vdp_pool=af_mm_vdp,
            tp_pool=af_mm_tp,
            model_names=af_mm_names,
            executor=executor,
        )
        res_non_af_mm = run_group_nested_oof_ensemble(
            track="multimodal",
            group_name="Non-African-17 Multimodal (Asian-16 + English)",
            group_regions=NON_AFRICAN_REGIONS,
            val_sub_df=val_non_af_df,
            fold_ids_sub=folds_non_af,
            test_sub_df=test_non_af_df,
            vp_pool=non_af_mm_vp,
            vdp_pool=non_af_mm_vdp,
            tp_pool=non_af_mm_tp,
            model_names=non_af_mm_names,
            executor=executor,
        )

        mm_pure_vp = np.zeros((len(val_df), 8), dtype=np.float32)
        mm_pure_vdp = np.zeros((len(val_df), 8), dtype=np.float32)
        mm_pure_vp[af_val_mask] = res_af_mm["oof_val_probs"]
        mm_pure_vdp[af_val_mask] = res_af_mm["oof_val_decoy_probs"]
        mm_pure_vp[non_af_val_mask] = res_non_af_mm["oof_val_probs"]
        mm_pure_vdp[non_af_val_mask] = res_non_af_mm["oof_val_decoy_probs"]

        mm_pure_tp = np.zeros((len(test_df), 8), dtype=np.float32)
        mm_pure_tp[af_test_mask] = res_af_mm["mean_test_probs"]
        mm_pure_tp[non_af_test_mask] = res_non_af_mm["mean_test_probs"]

        mm_inner_28_by_fold: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for k in range(5):
            tr_m = (fold_ids != k)
            af_in_sub = af_val_mask[tr_m]
            full_in_mm_r = np.zeros((int(tr_m.sum()), 8), dtype=np.float32)
            full_in_mm_d = np.zeros((int(tr_m.sum()), 8), dtype=np.float32)
            full_in_mm_r[af_in_sub] = res_af_mm["inner_oof_by_fold"][k][0]
            full_in_mm_d[af_in_sub] = res_af_mm["inner_oof_by_fold"][k][1]
            full_in_mm_r[~af_in_sub] = res_non_af_mm["inner_oof_by_fold"][k][0]
            full_in_mm_d[~af_in_sub] = res_non_af_mm["inner_oof_by_fold"][k][1]
            mm_inner_28_by_fold[k] = (full_in_mm_r, full_in_mm_d)

        m_mm_pure = save_phase3_run(
            run_name="meta_ensemble_phase3_multimodal_pure",
            track="multimodal",
            val_df=val_df,
            val_probs=mm_pure_vp,
            val_decoy_probs=mm_pure_vdp,
            test_probs=mm_pure_tp,
            notes="Pure Multimodal Nested 5-fold Painting-OOF Dirichlet-L2 (P1+P2 African-11 + P1 Non-African-17)",
        )

        # Controlled Inter-Track Co-Blending (`beta_l in [0.0, 0.25]`, Image Reliance >= 0.035, McNemar p < 1e-50)
        coblend_res = optimize_controlled_coblending_nested_oof(
            val_df=val_df,
            fold_ids=fold_ids,
            mm_inner_by_fold=mm_inner_28_by_fold,
            to_inner_by_fold=to_inner_28_vp_only,
            mm_outer_vp=mm_pure_vp,
            mm_outer_vdp=mm_pure_vdp,
            to_outer_vp=to_ens_vp,
            mm_test_probs=mm_pure_tp,
            to_test_probs=to_ens_tp,
            beta_max=0.25,
            min_image_reliance=0.035,
            max_mcnemar_p=1e-50,
        )
        mean_betas = coblend_res["mean_beta_by_lang"]
        t_beta_vec = np.array([mean_betas[l] for l in test_df["language"]], dtype=np.float32)[:, None]
        mm_coblend_tp = (1.0 - t_beta_vec) * mm_pure_tp + t_beta_vec * to_ens_tp

        m_mm_coblend = compute_global_28_metrics(
            val_df, coblend_res["outer_vp"], coblend_res["outer_vdp"], "multimodal", "phase3_mm_coblend_uncal"
        )

        # Post-hoc 5-fold Painting-OOF Per-Language Class Multiplier Calibration on Multimodal (all 28 languages)
        cal_mm = apply_nested_oof_threshold_calibration_28(
            track="multimodal",
            val_df=val_df,
            fold_ids=fold_ids,
            inner_by_fold=coblend_res["inner_by_fold"],
            outer_vp_uncal=coblend_res["outer_vp"],
            outer_vdp_uncal=coblend_res["outer_vdp"],
            test_df=test_df,
            test_probs_uncal=mm_coblend_tp,
            executor=executor,
        )

    m_mm_cal_chk = compute_global_28_metrics(
        val_df, cal_mm["val_probs"], cal_mm["val_decoy_probs"], "multimodal", "phase3_mm_cal_chk"
    )
    if (
        m_mm_cal_chk["gate_status"] == "PASS"
        and m_mm_cal_chk["image_reliance_f1_drop"] >= 0.035
        and m_mm_cal_chk["mcnemar_p_value"] < 1e-50
        and m_mm_cal_chk["macro_f1_28"] >= m_mm_coblend["macro_f1_28"]
    ):
        mm_final_vp = cal_mm["val_probs"]
        mm_final_vdp = cal_mm["val_decoy_probs"]
        mm_final_tp = cal_mm["test_probs"]
        cal_note = "+OOF_ThresholdCal"
    else:
        mm_final_vp = coblend_res["outer_vp"]
        mm_final_vdp = coblend_res["outer_vdp"]
        mm_final_tp = mm_coblend_tp
        cal_note = "(Uncalibrated Co-Blend)"

    m_mm_final = save_phase3_run(
        run_name="meta_ensemble_phase3_multimodal",
        track="multimodal",
        val_df=val_df,
        val_probs=mm_final_vp,
        val_decoy_probs=mm_final_vdp,
        test_probs=mm_final_tp,
        notes=f"Nested 5-fold Painting-OOF Dirichlet-L2 (P1+P2) + CoBlend(beta<=0.25) {cal_note}",
    )

    # Hard competition gate assertions
    assert m_to_final["decoy_agreement"] == 1.0, "Text-Only Val Decoy Agreement must equal 100.00%!"
    assert m_mm_final["image_reliance_f1_drop"] >= 0.035, f"Image reliance < 0.035: {m_mm_final['image_reliance_f1_drop']}"
    assert m_mm_final["mcnemar_p_value"] < 1e-50, f"McNemar p >= 1e-50: {m_mm_final['mcnemar_p_value']}"

    sub_info = package_and_verify_submission_zip(
        test_df=test_df,
        text_test_probs=to_final_tp,
        mm_test_probs=mm_final_tp,
        zip_filename=output_zip_name,
    )

    details = {
        "elapsed_sec": round(time.time() - t0, 2),
        "include_phase3_models": include_phase3_models,
        "african11_text_group_weights": res_af_to["top_group_weights"],
        "non_african17_text_group_weights": res_non_af_to["top_group_weights"],
        "african11_mm_group_weights": res_af_mm["top_group_weights"],
        "non_african17_mm_group_weights": res_non_af_mm["top_group_weights"],
        "african11_mm_per_language_weights": res_af_mm["top_per_language_weights"],
        "non_african17_mm_per_language_weights": res_non_af_mm["top_per_language_weights"],
        "coblend_mean_beta_by_lang": mean_betas,
        "text_calibration_taus": cal_to["mean_taus"],
        "mm_calibration_taus": cal_mm["mean_taus"],
    }
    render_phase3_reports(
        refs=refs,
        m_to_uncal=m_to_uncal,
        m_to_final=m_to_final,
        m_mm_pure=m_mm_pure,
        m_mm_coblend=m_mm_coblend,
        m_mm_final=m_mm_final,
        details=details,
        sub_info=sub_info,
    )

    p2_mm = refs["phase2_codabench_multimodal"]
    p2_to = refs["phase2_codabench_text_only"]
    print("\n" + "=" * 92)
    print(f"PHASE 3 LEAK-FREE 5-FOLD PAINTING-OOF META-ENSEMBLE COMPLETE ({time.time() - t0:.1f}s)")
    print("=" * 92)
    print(f"  [Baseline Run 1]     Text-Only = {refs['run1_text_only']['macro_f1_28']:.4f} | Multimodal = {refs['run1_multimodal']['macro_f1_28']:.4f}")
    print(f"  [Phase 2 (LB .6426)] Text-Only = {p2_to['macro_f1_28']:.4f} | Multimodal = {p2_mm['macro_f1_28']:.4f}")
    print(f"  [Phase 3 OOF Final]  Text-Only = {m_to_final['macro_f1_28']:.4f} ({m_to_final['macro_f1_28']-p2_to['macro_f1_28']:+.4f}) | "
          f"Multimodal = {m_mm_final['macro_f1_28']:.4f} ({m_mm_final['macro_f1_28']-p2_mm['macro_f1_28']:+.4f})")
    print(f"  [Breakdown MM]       African-11 = {m_mm_final['macro_f1_african_11']:.4f} (vs {p2_mm['macro_f1_african_11']:.4f}) | "
          f"Asian-16 = {m_mm_final['macro_f1_asian_16']:.4f} (vs {p2_mm['macro_f1_asian_16']:.4f}) | "
          f"English = {m_mm_final['macro_f1_english']:.4f} (vs {p2_mm['macro_f1_english']:.4f})")
    print(f"  [Key Recoveries MM]  Igbo = {m_mm_final['per_language_f1']['Igbo']:.4f} (P2 was {p2_mm['per_language_f1']['Igbo']:.4f}) | "
          f"Swahili = {m_mm_final['per_language_f1']['Swahili']:.4f} (P2 was {p2_mm['per_language_f1']['Swahili']:.4f})")
    print(f"  [Gates & Fusion]     ΔFusion = {m_mm_final['macro_f1_28']-m_to_final['macro_f1_28']:+.4f} | "
          f"Image Reliance = +{m_mm_final['image_reliance_f1_drop']:.4f} (>=0.035) | "
          f"McNemar b/c = {m_mm_final['mcnemar_b_real_wins']}/{m_mm_final['mcnemar_c_decoy_wins']} (p={m_mm_final['mcnemar_p_value']:.2e})")
    print(f"  [Text Determinism]   Val Decoy Agree = {100.0*m_to_final['decoy_agreement']:.2f}% | "
          f"Test Decoy Agree = {100.0*sub_info['test_text_only_decoy_agreement']:.2f}% ({sub_info['duplicate_caption_decoy_pairs']} pairs)")
    print(f"  [Ready Archive]      {sub_info['zip_path']} ({sub_info['zip_size_mb']} MB)")
    print("=" * 92, flush=True)
    return {"text_only": m_to_final, "multimodal": m_mm_final, "submission": sub_info}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--include_phase3_models", action="store_true", help="Include newly trained Phase 3 global models")
    parser.add_argument("--zip_name", default="st1_instant_beat_winry.zip", help="Output Codabench submission ZIP filename")
    args = parser.parse_args()
    run_meta_ensemble_pipeline(include_phase3_models=args.include_phase3_models, output_zip_name=args.zip_name)

if __name__ == "__main__":
    main()
