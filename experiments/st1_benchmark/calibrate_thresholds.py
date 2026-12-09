"""Part II.D.2 — Post-Hoc Per-Language Class Multiplier Calibration via Regularized Coordinate Ascent / Powell.

Optimizes per-language class multipliers tau_l in R^8 such that:
    y_hat = argmax_c (tau_{l, c} * P(c | x))
maximizes per-language Macro-F1 with L2 regularization toward 1.

Uses 5-Fold Painting-Grouped Out-Of-Fold Cross-Validation on `val` so reported calibrated validation
scores are strictly leak-free (honest OOF generalization), and averages the 5 fold multipliers for `test`!
Parallelized across all 28 languages using ProcessPoolExecutor.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from config import CPU_COUNT, EMOTIONS, PREDS_DIR, SEED
from data_utils import load_st1_data
from evaluate_st1_gate import official_lang_macro_f1, save_run_outputs_and_register


def _fit_language_multipliers_coordinate_powell(
    probs: np.ndarray,
    gold: np.ndarray,
    l2_reg: float = 0.04,
    bounds: tuple[float, float] = (0.55, 1.85),
    n_rounds: int = 3,
) -> np.ndarray:
    """Optimize tau in R^8 for one language via Coordinate Ascent + Regularized Powell refinement."""
    num_classes = probs.shape[1]
    tau = np.ones(num_classes, dtype=np.float64)
    grid = np.linspace(bounds[0], bounds[1], 27)

    def objective(t_vec: np.ndarray) -> float:
        scaled = probs * t_vec[None, :]
        pred = np.argmax(scaled, axis=-1)
        f1 = official_lang_macro_f1(gold, pred, num_classes=num_classes)
        penalty = l2_reg * float(np.mean((t_vec - 1.0) ** 2))
        return f1 - penalty

    best_obj = objective(tau)

    # Phase 1: Exact discrete Coordinate Ascent over non-differentiable Macro-F1
    for _ in range(n_rounds):
        improved = False
        for c in range(num_classes):
            if not np.any(gold == c):
                continue
            cur_best_val = tau[c]
            for cand in grid:
                trial = tau.copy()
                trial[c] = cand
                sc = objective(trial)
                if sc > best_obj + 1e-6:
                    best_obj = sc
                    cur_best_val = cand
                    improved = True
            tau[c] = cur_best_val
        if not improved:
            break

    # Phase 2: Powell derivative-free refinement on temperature-smoothed surrogate + exact check
    def smooth_neg_obj(t_vec: np.ndarray) -> float:
        t_clipped = np.clip(t_vec, bounds[0], bounds[1])
        logits = np.log(np.clip(probs, 1e-7, 1.0)) + np.log(t_clipped)[None, :]
        # Sharp softmax temperature T=0.05 smooth surrogate for Macro-F1
        z = (logits - logits.max(axis=-1, keepdims=True)) / 0.05
        e_z = np.exp(z)
        soft_p = e_z / e_z.sum(axis=-1, keepdims=True)

        f1s = []
        for c in range(num_classes):
            g_c = (gold == c).astype(np.float64)
            if g_c.sum() == 0:
                continue
            p_c = soft_p[:, c]
            tp = np.sum(g_c * p_c)
            fp = np.sum((1.0 - g_c) * p_c)
            fn = np.sum(g_c * (1.0 - p_c))
            f1s.append((2.0 * tp) / max(1e-8, 2.0 * tp + fp + fn))
        smooth_f1 = float(np.mean(f1s)) if f1s else 0.0
        penalty = l2_reg * float(np.mean((t_clipped - 1.0) ** 2))
        return -(smooth_f1 - penalty)

    try:
        res = minimize(smooth_neg_obj, tau, method="Powell", options={"maxiter": 250, "ftol": 1e-4})
        cand_tau = np.clip(res.x, bounds[0], bounds[1])
        if objective(cand_tau) > best_obj:
            tau = cand_tau
    except Exception:
        pass

    return tau.astype(np.float32)


def _calibrate_single_language_worker(
    args: tuple[str, np.ndarray, np.ndarray, np.ndarray, float],
) -> tuple[str, np.ndarray, np.ndarray]:
    """Worker for one language: 5-fold painting-grouped OOF calibration + averaged test tau_l."""
    lang, lang_probs, lang_gold, lang_fold_ids, l2_reg = args
    n_samples, num_classes = lang_probs.shape
    oof_scaled_probs = np.zeros_like(lang_probs, dtype=np.float32)
    unique_folds = sorted(np.unique(lang_fold_ids))

    if len(unique_folds) < 2 or n_samples < 30:
        return lang, lang_probs.copy(), np.ones(num_classes, dtype=np.float32)

    fold_taus: list[np.ndarray] = []
    for f in unique_folds:
        tr_m = (lang_fold_ids != f)
        va_m = (lang_fold_ids == f)
        tau_f = _fit_language_multipliers_coordinate_powell(lang_probs[tr_m], lang_gold[tr_m], l2_reg=l2_reg)
        fold_taus.append(tau_f)
        scaled = lang_probs[va_m] * tau_f[None, :]
        oof_scaled_probs[va_m] = scaled / np.clip(scaled.sum(axis=-1, keepdims=True), 1e-8, None)

    mean_tau = np.mean(np.stack(fold_taus, axis=0), axis=0).astype(np.float32)
    return lang, oof_scaled_probs, mean_tau


def calibrate_predictions_by_language(
    val_df: pd.DataFrame,
    val_probs: np.ndarray,
    val_decoy_probs: np.ndarray | None = None,
    test_df: pd.DataFrame | None = None,
    test_probs: np.ndarray | None = None,
    n_folds: int = 5,
    l2_reg: float = 0.04,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, list[float]]]:
    """Perform leak-free 5-fold Painting-Grouped OOF per-language calibration on val,
    and apply fold-averaged per-language multipliers tau_l to val_decoy_probs & test_probs."""
    # Assign deterministic painting-level folds on val so paintings never straddle calibration folds
    unique_paintings = sorted(val_df["painting"].unique())
    rng = np.random.default_rng(SEED)
    perm_paintings = rng.permutation(unique_paintings)
    painting_to_fold = {p: (i % n_folds) for i, p in enumerate(perm_paintings)}
    fold_ids = np.array([painting_to_fold[p] for p in val_df["painting"]], dtype=np.int64)

    langs = val_df["language"].to_numpy()
    gold = val_df["label"].to_numpy()
    unique_langs = sorted(np.unique(langs))

    tasks = []
    for lang in unique_langs:
        m = (langs == lang)
        tasks.append((lang, val_probs[m], gold[m], fold_ids[m], l2_reg))

    oof_val_probs = np.zeros_like(val_probs, dtype=np.float32)
    tau_by_lang: dict[str, np.ndarray] = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=min(28, CPU_COUNT)) as pool:
        for lang, lang_oof, mean_tau in pool.map(_calibrate_single_language_worker, tasks):
            m = (langs == lang)
            oof_val_probs[m] = lang_oof
            tau_by_lang[lang] = mean_tau

    # Apply same per-language multipliers deterministically to val_decoy_probs and test_probs
    cal_decoy_probs = None
    if val_decoy_probs is not None:
        cal_decoy_probs = np.zeros_like(val_decoy_probs, dtype=np.float32)
        for lang, tau in tau_by_lang.items():
            m = (langs == lang)
            sc = val_decoy_probs[m] * tau[None, :]
            cal_decoy_probs[m] = sc / np.clip(sc.sum(axis=-1, keepdims=True), 1e-8, None)

    cal_test_probs = None
    if test_probs is not None and test_df is not None:
        cal_test_probs = np.zeros_like(test_probs, dtype=np.float32)
        te_langs = test_df["language"].to_numpy()
        for lang in np.unique(te_langs):
            m = (te_langs == lang)
            tau = tau_by_lang.get(lang, np.ones(len(EMOTIONS), dtype=np.float32))
            sc = test_probs[m] * tau[None, :]
            cal_test_probs[m] = sc / np.clip(sc.sum(axis=-1, keepdims=True), 1e-8, None)

    tau_json = {k: [round(float(x), 4) for x in v.tolist()] for k, v in tau_by_lang.items()}
    return oof_val_probs, cal_decoy_probs, cal_test_probs, tau_json


def calibrate_saved_run(source_run_name: str, out_run_name: str | None = None, l2_reg: float = 0.04) -> dict[str, Any]:
    from data_utils import load_test_data

    t0 = time.time()
    _, val_df, _ = load_st1_data()
    test_df = load_test_data()

    src_dir = PREDS_DIR / source_run_name
    src_meta = json.loads((src_dir / "metrics.json").read_text(encoding="utf-8"))
    val_probs = np.load(src_dir / "val_probs.npy")
    val_decoy_probs = np.load(src_dir / "val_decoy_probs.npy") if (src_dir / "val_decoy_probs.npy").is_file() else val_probs
    test_probs = np.load(src_dir / "test_probs.npy") if (src_dir / "test_probs.npy").is_file() else None

    oof_val, cal_decoy, cal_test, tau_json = calibrate_predictions_by_language(
        val_df=val_df,
        val_probs=val_probs,
        val_decoy_probs=val_decoy_probs if src_meta["track"] == "multimodal" else None,
        test_df=test_df,
        test_probs=test_probs,
        l2_reg=l2_reg,
    )
    if src_meta["track"] == "text_only":
        cal_decoy = oof_val

    target_name = out_run_name or f"{source_run_name}_calibrated"
    metrics = save_run_outputs_and_register(
        model_name=target_name,
        track=src_meta["track"],
        family=f"{src_meta.get('family', '')} + Per-Lang Calibration",
        val_df=val_df,
        val_probs=oof_val,
        val_decoy_probs=cal_decoy,
        test_probs=cal_test,
        train_time_sec=src_meta.get("train_time_sec", 0.0) + (time.time() - t0),
        notes=f"5-fold Painting-OOF Coordinate+Powell calibration (l2={l2_reg}) on {source_run_name}",
    )
    (PREDS_DIR / target_name / "language_multipliers.json").write_text(json.dumps(tau_json, indent=2), encoding="utf-8")
    print(
        f"[Calibration] {source_run_name} ({src_meta['macro_f1_28']:.4f}) -> "
        f"{target_name} ({metrics['macro_f1_28']:.4f}) | Gate={metrics['gate_status']}"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--out_name", default=None)
    parser.add_argument("--l2_reg", type=float, default=0.04)
    args = parser.parse_args()
    calibrate_saved_run(args.run_name, out_run_name=args.out_name, l2_reg=args.l2_reg)


if __name__ == "__main__":
    main()
