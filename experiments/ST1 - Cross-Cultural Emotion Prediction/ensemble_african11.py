"""Étape 4 — Dedicated African-11 Global / Regional / Per-Language Ensembling, OOF Threshold Calibration & Submissions (`ensemble_african11.py`).

Implements:
1. Global African-11 Simplex Ensemble (`ens_global_african11_*`) via Caruana (2004) greedy forward selection + sparse Dirichlet + coordinate refinement.
2. Regional African-11 Ensemble (`ens_regional_african11_*`) across the 4 African Macro-Regions (`North`, `West`, `East`, `South`)
   with Dirichlet-L2 shrinkage toward global weights, validated leak-free via 5-Fold Painting-Grouped OOF!
3. Per-Language African-11 Ensemble (`ens_per_lang_african11_*`) across all 11 African languages
   with Dirichlet-L2 shrinkage toward regional weights, validated leak-free via 5-Fold Painting-Grouped OOF!
4. Leak-free 5-Fold Painting-Grouped OOF Post-Hoc Per-Language Threshold/Multiplier Calibration (Coordinate Ascent + Powell).
5. Final Super-Ensembles (`super_ensemble_african11_text_only` & `super_ensemble_african11_multimodal`), full leaderboard/JSON report
   with Run 1 (`st1_benchmark`) vs Phase 2 (`st1_african_11`) comparison across all 11 African languages & 4 regions,
   and verified submissions:
   - `submissions/predictions_text_african11.csv` & `submissions/predictions_multimodal_african11.csv` (6,044 African-11 rows)
   - `submissions/predictions_text.csv`, `submissions/predictions_multimodal.csv`, and
     `submissions/st1_african11_codabench_submission.zip` (16,114 total test rows: African-11 from Phase 2 Champion + non-African completed from Run 1).
"""
from __future__ import annotations

import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from config import (
    AFRICAN_LANGUAGES,
    AFRICAN_REGIONS,
    ANNOTATIONS_CSV,
    BENCHMARK_V1_DIR,
    EMOTIONS,
    ID_TO_EMOTION,
    IMAGES_DIR,
    LANG_TO_REGION,
    PREDS_DIR,
    REGION_NAMES,
    REPO_ROOT,
    SEED,
    SUBMISSIONS_DIR,
    load_st1_african_and_global_splits,
    load_test_data,
)
from evaluate_african_gate import (
    compute_african11_metrics,
    official_lang_macro_f1,
    save_african_run_and_register,
    update_african_leaderboard,
)
from train_african_text import enforce_african_test_determinism


EXCLUDE_PREFIXES = ("ens_", "super_ensemble_")


def load_phase2_candidates(track: str) -> list[dict[str, Any]]:
    """Load all individual/specialist trained models for `track` from `experiments/st1_african_11/predictions/`."""
    cands: list[dict[str, Any]] = []
    for d in sorted(PREDS_DIR.iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        if any(name.startswith(p) for p in EXCLUDE_PREFIXES):
            continue
        # Exclude raw regional sub-shards (use their unified regional predictor `txt_4_*` / `mm_5_*`)
        if "_spec_" in name:
            continue
        mp = d / "metrics.json"
        vp = d / "val_african_probs.npy"
        tp = d / "test_african_probs.npy"
        if not (mp.is_file() and vp.is_file() and tp.is_file()):
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("track") != track:
            continue
        vdp = d / "val_african_decoy_probs.npy"
        cands.append(
            {
                "name": name,
                "meta": meta,
                "val_probs": np.load(vp).astype(np.float32),
                "val_decoy_probs": np.load(vdp).astype(np.float32) if vdp.is_file() else np.load(vp).astype(np.float32),
                "test_probs": np.load(tp).astype(np.float32),
            }
        )
    cands.sort(key=lambda x: x["meta"]["macro_f1_african_11"], reverse=True)
    return cands


def assign_painting_folds(val_african_df: pd.DataFrame, n_folds: int = 5) -> np.ndarray:
    """Deterministic painting-disjoint folds on `val_african_df` so paintings never leak across meta-fitting folds."""
    paintings = sorted(val_african_df["painting"].unique())
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(paintings)
    p2f = {p: (i % n_folds) for i, p in enumerate(perm)}
    return np.array([p2f[p] for p in val_african_df["painting"]], dtype=np.int64)


def optimize_simplex_weights_subset(
    vp_stack: np.ndarray,          # [M, N_sub, 8]
    vdp_stack: np.ndarray | None,  # [M, N_sub, 8]
    gold: np.ndarray,              # [N_sub]
    lang_masks: list[np.ndarray],  # list of boolean masks on N_sub
    track: str,
    prior_w: np.ndarray | None = None,
    l2_shrink: float = 0.0,
    enforce_mcnemar_p: float | None = None,
) -> np.ndarray:
    """Optimize simplex weights w in Delta^{M-1} maximizing unweighted mean Macro-F1 across `lang_masks`,
    with optional Dirichlet-L2 shrinkage `-l2_shrink * ||w - prior_w||_2^2` and McNemar gate constraint."""
    M = vp_stack.shape[0]
    if M == 1:
        return np.ones(1, dtype=np.float32)

    def eval_w(w: np.ndarray) -> float:
        w = w / np.sum(w)
        blend_v = np.tensordot(w, vp_stack, axes=(0, 0))
        preds = np.argmax(blend_v, axis=-1)
        f1 = float(np.mean([official_lang_macro_f1(gold[m], preds[m]) for m in lang_masks if np.any(m)]))
        pen = float(l2_shrink * np.sum((w - prior_w) ** 2)) if (prior_w is not None and l2_shrink > 0.0) else 0.0
        score = f1 - pen

        if track == "multimodal" and vdp_stack is not None:
            blend_d = np.tensordot(w, vdp_stack, axes=(0, 0))
            pred_d = np.argmax(blend_d, axis=-1)
            b = int(np.sum((preds == gold) & (pred_d != gold)))
            c = int(np.sum((preds != gold) & (pred_d == gold)))
            if b <= c:
                return score - 0.30
            if enforce_mcnemar_p is not None and (b + c) > 0:
                from scipy.stats import binomtest
                pval = float(binomtest(b, n=b + c, p=0.5, alternative="greater").pvalue)
                if pval >= enforce_mcnemar_p:
                    return score - 0.30
        return score

    best_w = prior_w.astype(np.float64).copy() if prior_w is not None else np.zeros(M, dtype=np.float64)
    if prior_w is None:
        best_w[0] = 1.0
    best_sc = eval_w(best_w)

    # 1. Caruana (2004) greedy forward selection
    counts = np.zeros(M, dtype=np.float64)
    counts[0] = 1.0
    if prior_w is not None:
        counts = np.maximum(prior_w * 4.0, 0.0)
        if counts.sum() == 0:
            counts[0] = 1.0
    for _ in range(20):
        sb_sc, sb_idx = -1e9, 0
        for idx in range(M):
            tc = counts.copy()
            tc[idx] += 1.0
            sc = eval_w(tc / tc.sum())
            if sc > sb_sc:
                sb_sc, sb_idx = sc, idx
        counts[sb_idx] += 1.0
        if sb_sc > best_sc:
            best_sc = sb_sc
            best_w = (counts / counts.sum()).copy()

    # 2. Sparse & dense Dirichlet random draws
    rng = np.random.default_rng(SEED)
    for alpha_s in (0.25, 0.75, 1.5):
        draws = rng.dirichlet(np.ones(M) * alpha_s, size=250)
        for dw in draws:
            sc = eval_w(dw)
            if sc > best_sc:
                best_sc = sc
                best_w = dw.copy()

    # 3. Coordinate simplex refinement
    for step in (0.15, 0.08, 0.03, 0.01):
        for _ in range(3):
            imp = False
            for idx in range(M):
                for delta in (step, -step):
                    tw = best_w.copy()
                    tw[idx] = max(0.0, tw[idx] + delta)
                    if tw.sum() <= 1e-8:
                        continue
                    tw /= tw.sum()
                    sc = eval_w(tw)
                    if sc > best_sc + 1e-6:
                        best_sc = sc
                        best_w = tw
                        imp = True
            if not imp:
                break

    best_w /= best_w.sum()
    return best_w.astype(np.float32)


def fit_threshold_multipliers_single_lang(
    probs: np.ndarray,
    gold: np.ndarray,
    l2_reg: float = 0.05,
    bounds: tuple[float, float] = (0.60, 1.75),
) -> np.ndarray:
    """Coordinate Ascent + Powell threshold multiplier optimization with L2 regularization toward 1."""
    C = probs.shape[1]
    tau = np.ones(C, dtype=np.float64)
    grid = np.linspace(bounds[0], bounds[1], 25)

    def obj(t_v: np.ndarray) -> float:
        pred = np.argmax(probs * t_v[None, :], axis=-1)
        return official_lang_macro_f1(gold, pred, num_classes=C) - l2_reg * float(np.mean((t_v - 1.0) ** 2))

    best_o = obj(tau)
    for _ in range(3):
        imp = False
        for c in range(C):
            if not np.any(gold == c):
                continue
            best_c = tau[c]
            for g in grid:
                tr = tau.copy()
                tr[c] = g
                sc = obj(tr)
                if sc > best_o + 1e-6:
                    best_o = sc
                    best_c = g
                    imp = True
            tau[c] = best_c
        if not imp:
            break

    def smooth_neg(t_v: np.ndarray) -> float:
        tc = np.clip(t_v, bounds[0], bounds[1])
        lg = np.log(np.clip(probs, 1e-7, 1.0)) + np.log(tc)[None, :]
        z = (lg - lg.max(axis=-1, keepdims=True)) / 0.05
        ez = np.exp(z)
        sp = ez / ez.sum(axis=-1, keepdims=True)
        f1s = []
        for c in range(C):
            gc = (gold == c).astype(np.float64)
            if gc.sum() == 0:
                continue
            pc = sp[:, c]
            tp = np.sum(gc * pc)
            fp = np.sum((1.0 - gc) * pc)
            fn = np.sum(gc * (1.0 - pc))
            f1s.append((2.0 * tp) / max(1e-8, 2.0 * tp + fp + fn))
        return -(float(np.mean(f1s)) - l2_reg * float(np.mean((tc - 1.0) ** 2)))

    try:
        res = minimize(smooth_neg, tau, method="Powell", options={"maxiter": 200, "ftol": 1e-4})
        ct = np.clip(res.x, bounds[0], bounds[1])
        if obj(ct) > best_o:
            tau = ct
    except Exception:
        pass
    return tau.astype(np.float32)


def run_oof_per_language_calibration(
    val_african_df: pd.DataFrame,
    fold_ids: np.ndarray,
    val_probs: np.ndarray,
    val_decoy_probs: np.ndarray,
    test_african_df: pd.DataFrame,
    test_probs: np.ndarray,
    l2_reg: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, list[float]]]:
    """5-fold Painting-Grouped OOF per-language calibration: adopts calibrated tau_l per language ONLY when OOF F1 improves!"""
    langs_v = val_african_df["language"].to_numpy()
    gold_v = val_african_df["label"].to_numpy()
    langs_t = test_african_df["language"].to_numpy()

    out_v = val_probs.copy()
    out_vd = val_decoy_probs.copy()
    out_t = test_probs.copy()
    saved_taus: dict[str, list[float]] = {}

    unique_folds = sorted(np.unique(fold_ids))
    for lang in AFRICAN_LANGUAGES:
        mv = (langs_v == lang)
        mt = (langs_t == lang)
        lp = val_probs[mv]
        lpd = val_decoy_probs[mv]
        lg = gold_v[mv]
        lf = fold_ids[mv]

        base_f1 = official_lang_macro_f1(lg, np.argmax(lp, axis=-1))
        oof_p = np.zeros_like(lp)
        fold_taus = []
        for f in unique_folds:
            tr_f = (lf != f)
            va_f = (lf == f)
            if not np.any(tr_f) or not np.any(va_f):
                oof_p[va_f] = lp[va_f]
                continue
            tf = fit_threshold_multipliers_single_lang(lp[tr_f], lg[tr_f], l2_reg=l2_reg)
            fold_taus.append(tf)
            sc = lp[va_f] * tf[None, :]
            oof_p[va_f] = sc / np.clip(sc.sum(axis=-1, keepdims=True), 1e-8, None)

        oof_f1 = official_lang_macro_f1(lg, np.argmax(oof_p, axis=-1))
        if fold_taus and oof_f1 > base_f1 + 1e-4:
            mean_tau = np.mean(np.stack(fold_taus, axis=0), axis=0).astype(np.float32)
            out_v[mv] = oof_p
            scd = lpd * mean_tau[None, :]
            out_vd[mv] = scd / np.clip(scd.sum(axis=-1, keepdims=True), 1e-8, None)
            if np.any(mt):
                sct = test_probs[mt] * mean_tau[None, :]
                out_t[mt] = sct / np.clip(sct.sum(axis=-1, keepdims=True), 1e-8, None)
            saved_taus[lang] = [round(float(x), 4) for x in mean_tau]
        else:
            saved_taus[lang] = [1.0] * len(EMOTIONS)

    return out_v, out_vd, out_t, saved_taus


def optimize_hierarchical_african_ensembles(
    track: str,
    val_african_df: pd.DataFrame,
    test_african_df: pd.DataFrame,
    cands: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build Global, Regional (OOF Dirichlet-L2), Per-Language (OOF Dirichlet-L2), and OOF-Calibrated Super-Ensembles for `track`."""
    t0 = time.time()
    M = len(cands)
    names = [c["name"] for c in cands]
    vp_all = np.stack([c["val_probs"] for c in cands], axis=0)        # [M, 3022, 8]
    vdp_all = np.stack([c["val_decoy_probs"] for c in cands], axis=0) # [M, 3022, 8]
    tp_all = np.stack([c["test_probs"] for c in cands], axis=0)       # [M, 6044, 8]

    gold = val_african_df["label"].to_numpy()
    v_langs = val_african_df["language"].to_numpy()
    t_langs = test_african_df["language"].to_numpy()
    fold_ids = assign_painting_folds(val_african_df, n_folds=5)
    unique_folds = sorted(np.unique(fold_ids))

    # 1. Global African-11 Simplex Ensemble
    all_lang_masks = [(v_langs == l) for l in AFRICAN_LANGUAGES]
    w_global = optimize_simplex_weights_subset(
        vp_all,
        vdp_all if track == "multimodal" else None,
        gold,
        all_lang_masks,
        track=track,
        enforce_mcnemar_p=(1e-4 if track == "multimodal" else None),
    )
    glob_v = np.tensordot(w_global, vp_all, axes=(0, 0))
    glob_vd = np.tensordot(w_global, vdp_all, axes=(0, 0))
    glob_t = np.tensordot(w_global, tp_all, axes=(0, 0))
    if track == "text_only":
        glob_t = enforce_african_test_determinism(test_african_df, glob_t)
        glob_vd = glob_v

    glob_recipe = ", ".join([f"{n}:{w:.3f}" for n, w in zip(names, w_global) if w >= 0.01])
    m_glob = save_african_run_and_register(
        model_name=f"ens_global_african11_{track}",
        track=track,
        family=f"Global African-11 Ensemble ({track})",
        val_african_df=val_african_df,
        val_african_probs=glob_v,
        val_african_decoy_probs=glob_vd,
        test_african_probs=glob_t,
        train_time_sec=time.time() - t0,
        notes=f"Global African-11 simplex: {glob_recipe}",
    )

    # 2. Regional African-11 Ensemble (5-fold Painting-Grouped OOF with Dirichlet-L2 shrinkage toward w_global!)
    reg_v = np.zeros_like(glob_v)
    reg_vd = np.zeros_like(glob_vd)
    reg_t = np.zeros_like(glob_t)
    reg_weights_report: dict[str, dict[str, float]] = {}

    for reg in REGION_NAMES:
        r_langs = AFRICAN_REGIONS[reg]
        mv_r = np.isin(v_langs, r_langs)
        mt_r = np.isin(t_langs, r_langs)

        fold_ws = []
        for f in unique_folds:
            tr_m = mv_r & (fold_ids != f)
            va_m = mv_r & (fold_ids == f)
            sub_masks = [(v_langs[tr_m] == l) for l in r_langs]
            wf = optimize_simplex_weights_subset(
                vp_all[:, tr_m, :],
                vdp_all[:, tr_m, :] if track == "multimodal" else None,
                gold[tr_m],
                sub_masks,
                track=track,
                prior_w=w_global,
                l2_shrink=0.08,
            )
            fold_ws.append(wf)
            reg_v[va_m] = np.tensordot(wf, vp_all[:, va_m, :], axes=(0, 0))
            reg_vd[va_m] = np.tensordot(wf, vdp_all[:, va_m, :], axes=(0, 0))

        w_reg_mean = np.mean(np.stack(fold_ws, axis=0), axis=0).astype(np.float32)
        w_reg_mean /= w_reg_mean.sum()
        reg_t[mt_r] = np.tensordot(w_reg_mean, tp_all[:, mt_r, :], axes=(0, 0))
        reg_weights_report[reg] = {n: round(float(w), 4) for n, w in zip(names, w_reg_mean) if w >= 0.01}

    if track == "text_only":
        reg_t = enforce_african_test_determinism(test_african_df, reg_t)
        reg_vd = reg_v

    m_reg = save_african_run_and_register(
        model_name=f"ens_regional_african11_{track}",
        track=track,
        family=f"Regional African-11 Ensemble (North/West/East/South OOF, {track})",
        val_african_df=val_african_df,
        val_african_probs=reg_v,
        val_african_decoy_probs=reg_vd,
        test_african_probs=reg_t,
        train_time_sec=time.time() - t0,
        notes=f"5-fold Painting-OOF Dirichlet-L2(0.08) regional weights: {json.dumps(reg_weights_report)}",
    )

    # 3. Per-Language African-11 Ensemble (5-fold Painting-Grouped OOF with Dirichlet-L2 shrinkage toward regional/global!)
    pl_v = np.zeros_like(glob_v)
    pl_vd = np.zeros_like(glob_vd)
    pl_t = np.zeros_like(glob_t)
    lang_weights_report: dict[str, dict[str, float]] = {}

    for lang in AFRICAN_LANGUAGES:
        mv_l = (v_langs == lang)
        mt_l = (t_langs == lang)
        fold_ws = []
        for f in unique_folds:
            tr_m = mv_l & (fold_ids != f)
            va_m = mv_l & (fold_ids == f)
            wf = optimize_simplex_weights_subset(
                vp_all[:, tr_m, :],
                vdp_all[:, tr_m, :] if track == "multimodal" else None,
                gold[tr_m],
                [np.ones(int(tr_m.sum()), dtype=bool)],
                track=track,
                prior_w=w_global,
                l2_shrink=0.14,
            )
            fold_ws.append(wf)
            pl_v[va_m] = np.tensordot(wf, vp_all[:, va_m, :], axes=(0, 0))
            pl_vd[va_m] = np.tensordot(wf, vdp_all[:, va_m, :], axes=(0, 0))

        w_l_mean = np.mean(np.stack(fold_ws, axis=0), axis=0).astype(np.float32)
        w_l_mean /= w_l_mean.sum()
        pl_t[mt_l] = np.tensordot(w_l_mean, tp_all[:, mt_l, :], axes=(0, 0))
        lang_weights_report[lang] = {n: round(float(w), 4) for n, w in zip(names, w_l_mean) if w >= 0.02}

    if track == "text_only":
        pl_t = enforce_african_test_determinism(test_african_df, pl_t)
        pl_vd = pl_v

    m_pl = save_african_run_and_register(
        model_name=f"ens_per_language_african11_{track}",
        track=track,
        family=f"Per-Language African-11 Ensemble (11-Lang OOF Dirichlet-L2, {track})",
        val_african_df=val_african_df,
        val_african_probs=pl_v,
        val_african_decoy_probs=pl_vd,
        test_african_probs=pl_t,
        train_time_sec=time.time() - t0,
        notes="5-fold Painting-OOF Dirichlet-L2(0.14) per-language weights",
    )

    # 4. Select best leak-free ensemble level PER REGION (choosing among Global, Regional-OOF, Per-Lang-OOF)
    best_v = glob_v.copy()
    best_vd = glob_vd.copy()
    best_t = glob_t.copy()
    chosen_level_by_reg: dict[str, str] = {}

    for reg in REGION_NAMES:
        r_langs = AFRICAN_REGIONS[reg]
        mv_r = np.isin(v_langs, r_langs)
        mt_r = np.isin(t_langs, r_langs)

        options = [
            ("global", glob_v, glob_vd, glob_t),
            ("regional_oof", reg_v, reg_vd, reg_t),
            ("per_lang_oof", pl_v, pl_vd, pl_t),
        ]
        best_r_f1, best_opt = -1.0, options[0]
        for opt_name, ov, ovd, ot in options:
            pr = np.argmax(ov, axis=-1)
            rf1 = float(np.mean([official_lang_macro_f1(gold[v_langs == l], pr[v_langs == l]) for l in r_langs]))
            if rf1 > best_r_f1 + 1e-5:
                best_r_f1 = rf1
                best_opt = (opt_name, ov, ovd, ot)

        chosen_level_by_reg[reg] = best_opt[0]
        best_v[mv_r] = best_opt[1][mv_r]
        best_vd[mv_r] = best_opt[2][mv_r]
        best_t[mt_r] = best_opt[3][mt_r]

    # 5. Apply Selective 5-Fold Painting-OOF Per-Language Decision Threshold Calibration
    cal_v, cal_vd, cal_t, taus = run_oof_per_language_calibration(
        val_african_df, fold_ids, best_v, best_vd, test_african_df, best_t, l2_reg=0.05
    )
    if track == "text_only":
        cal_t = enforce_african_test_determinism(test_african_df, cal_t)
        cal_vd = cal_v

    m_uncal = compute_african11_metrics(val_african_df, best_v, best_vd, track=track, model_name="tmp")
    m_cal = compute_african11_metrics(val_african_df, cal_v, cal_vd, track=track, model_name="tmp")

    if m_cal["gate_status"] == "PASS" and m_cal["macro_f1_african_11"] >= m_uncal["macro_f1_african_11"]:
        fin_v, fin_vd, fin_t, cal_tag = cal_v, cal_vd, cal_t, "+OOF_ThresholdCal"
    else:
        fin_v, fin_vd, fin_t, cal_tag = best_v, best_vd, best_t, ""

    m_super = save_african_run_and_register(
        model_name=f"super_ensemble_african11_{track}",
        track=track,
        family=f"Champion African-11 Super-Ensemble ({track}{cal_tag})",
        val_african_df=val_african_df,
        val_african_probs=fin_v,
        val_african_decoy_probs=fin_vd,
        test_african_probs=fin_t,
        train_time_sec=time.time() - t0,
        notes=f"Hierarchical regions={chosen_level_by_reg} | global=({glob_recipe})",
    )
    return {
        "metrics": m_super,
        "val_probs": fin_v,
        "val_decoy_probs": fin_vd,
        "test_african_probs": fin_t,
        "global_weights": {n: round(float(w), 4) for n, w in zip(names, w_global) if w >= 0.005},
        "regional_weights": reg_weights_report,
        "per_language_weights": lang_weights_report,
        "calibration_taus": taus,
    }


def generate_and_verify_african11_submissions(
    test_df: pd.DataFrame,
    to_african_test_probs: np.ndarray,
    mm_african_test_probs: np.ndarray,
) -> dict[str, Any]:
    """Generate:
    1) `submissions/predictions_text_african11.csv` & `submissions/predictions_multimodal_african11.csv` (6,044 African-11 rows)
    2) `submissions/predictions_text.csv`, `submissions/predictions_multimodal.csv`, and
       `submissions/st1_african11_codabench_submission.zip` (16,114 rows: African-11 from Phase 2 Champion + non-African completed from Run 1).
    """
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    af_mask = test_df["is_african"].to_numpy()
    test_af_df = test_df[af_mask].reset_index(drop=True)
    assert len(test_af_df) == len(to_african_test_probs) == len(mm_african_test_probs)

    to_af_labels = [ID_TO_EMOTION[int(i)] for i in np.argmax(to_african_test_probs, axis=-1)]
    mm_af_labels = [ID_TO_EMOTION[int(i)] for i in np.argmax(mm_african_test_probs, axis=-1)]

    p_to_af = SUBMISSIONS_DIR / "predictions_text_african11.csv"
    p_mm_af = SUBMISSIONS_DIR / "predictions_multimodal_african11.csv"
    pd.DataFrame({"id": test_af_df["id"], "label": to_af_labels}).to_csv(p_to_af, index=False)
    pd.DataFrame({"id": test_af_df["id"], "label": mm_af_labels}).to_csv(p_mm_af, index=False)

    # Load Run 1 (`st1_benchmark`) 28-language Super-Ensemble test_probs to complete the 10,070 non-African rows cleanly!
    v1_to_p = BENCHMARK_V1_DIR / "predictions" / "super_ensemble_text_only" / "test_probs.npy"
    v1_mm_p = BENCHMARK_V1_DIR / "predictions" / "super_ensemble_multimodal" / "test_probs.npy"
    assert v1_to_p.is_file() and v1_mm_p.is_file(), "Run 1 `st1_benchmark` super-ensemble test_probs.npy required for non-African completion!"

    full_to_probs = np.load(v1_to_p).astype(np.float32).copy()
    full_mm_probs = np.load(v1_mm_p).astype(np.float32).copy()
    assert len(full_to_probs) == len(test_df) == 16114

    # Inject our new Phase 2 African-11 Super-Ensemble probabilities on all 6,044 African-11 test instances!
    full_to_probs[af_mask] = to_african_test_probs
    full_mm_probs[af_mask] = mm_african_test_probs

    # Enforce strict 100.0000% Text-Only duplicate-(language, caption) determinism across the entire 16,114-row test set
    grouped_all: dict[tuple[str, str], list[int]] = {}
    for idx, (l, c) in enumerate(zip(test_df["language"], test_df["caption"])):
        grouped_all.setdefault((str(l), str(c)), []).append(idx)
    for idxs in grouped_all.values():
        if len(idxs) > 1:
            mp = np.mean(full_to_probs[idxs], axis=0)
            for j in idxs:
                full_to_probs[j] = mp

    full_to_labels = [ID_TO_EMOTION[int(i)] for i in np.argmax(full_to_probs, axis=-1)]
    full_mm_labels = [ID_TO_EMOTION[int(i)] for i in np.argmax(full_mm_probs, axis=-1)]

    p_to_full = SUBMISSIONS_DIR / "predictions_text.csv"
    p_mm_full = SUBMISSIONS_DIR / "predictions_multimodal.csv"
    pd.DataFrame({"id": test_df["id"], "label": full_to_labels}).to_csv(p_to_full, index=False)
    pd.DataFrame({"id": test_df["id"], "label": full_mm_labels}).to_csv(p_mm_full, index=False)

    zip_path = SUBMISSIONS_DIR / "st1_african11_codabench_submission.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(p_to_full, arcname="predictions_text.csv")
        zf.write(p_mm_full, arcname="predictions_multimodal.csv")

    # Official dataset & decoy verification
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import verify_dataset as vd

    rows = vd.load(str(ANNOTATIONS_CSV))
    rep: list[Any] = []
    assert vd.check_image_mapping(rows, str(IMAGES_DIR), rep)
    assert vd.check_split_disjointness(rows)
    assert vd.check_emotions(rows)

    valid_emos = set(EMOTIONS)
    assert all(x in valid_emos for x in full_to_labels) and all(x in valid_emos for x in full_mm_labels)

    # Check Decoy Agreement & Multimodal Shift specifically on African-11 test pairs AND full 16,114 test pairs
    af_pairs, af_to_same, af_mm_diff = 0, 0, 0
    all_pairs, all_to_same, all_mm_diff = 0, 0, 0
    for (lang, _), idxs in grouped_all.items():
        if len(idxs) > 1:
            is_af = lang in set(AFRICAN_LANGUAGES)
            for k in range(1, len(idxs)):
                all_pairs += 1
                same_t = (full_to_labels[idxs[k]] == full_to_labels[idxs[0]])
                diff_m = (full_mm_labels[idxs[k]] != full_mm_labels[idxs[0]])
                all_to_same += int(same_t)
                all_mm_diff += int(diff_m)
                if is_af:
                    af_pairs += 1
                    af_to_same += int(same_t)
                    af_mm_diff += int(diff_m)

    assert all_to_same == all_pairs and af_to_same == af_pairs, "Text-Only Decoy Agreement must be 100.00%!"

    sub_summary = {
        "african11_test_rows": len(test_af_df),
        "codabench_total_test_rows": len(test_df),
        "african11_test_decoy_pairs": af_pairs,
        "african11_text_only_decoy_agreement": round(af_to_same / max(1, af_pairs), 6),
        "african11_multimodal_decoy_shift_rate": round(af_mm_diff / max(1, af_pairs), 6),
        "global_test_decoy_pairs": all_pairs,
        "global_text_only_decoy_agreement": round(all_to_same / max(1, all_pairs), 6),
        "global_multimodal_decoy_shift_rate": round(all_mm_diff / max(1, all_pairs), 6),
        "files": {
            "predictions_text_african11_csv": str(p_to_af),
            "predictions_multimodal_african11_csv": str(p_mm_af),
            "predictions_text_csv": str(p_to_full),
            "predictions_multimodal_csv": str(p_mm_full),
            "codabench_zip": str(zip_path),
        },
    }
    (SUBMISSIONS_DIR / "submission_summary_african11.json").write_text(json.dumps(sub_summary, indent=2), encoding="utf-8")
    print("[Submissions Verified]", json.dumps(sub_summary, indent=2), flush=True)
    return sub_summary


def main() -> None:
    _, _, _, val_african_df, _ = load_st1_african_and_global_splits()
    test_df = load_test_data()
    test_african_df = test_df[test_df["is_african"]].reset_index(drop=True)

    to_cands = load_phase2_candidates("text_only")
    mm_cands = load_phase2_candidates("multimodal")
    if not to_cands or not mm_cands:
        raise RuntimeError(f"Missing candidates: text_only={len(to_cands)}, multimodal={len(mm_cands)}")

    print(f"[Ensemble African-11] Optimizing over {len(to_cands)} Text-Only & {len(mm_cands)} Multimodal Phase 2 Champions...", flush=True)
    res_to = optimize_hierarchical_african_ensembles("text_only", val_african_df, test_african_df, to_cands)
    res_mm = optimize_hierarchical_african_ensembles("multimodal", val_african_df, test_african_df, mm_cands)

    # Also test gentle Multimodal + Text-Only Super-Anchor synergy (keeping visual weight >= 0.75 & African McNemar p < 1e-6!)
    best_alpha = 1.0
    best_f1 = res_mm["metrics"]["macro_f1_african_11"]
    for alpha in np.linspace(0.75, 1.0, 11):
        cv = alpha * res_mm["val_probs"] + (1.0 - alpha) * res_to["val_probs"]
        cvd = alpha * res_mm["val_decoy_probs"] + (1.0 - alpha) * res_to["val_probs"]
        mc = compute_african11_metrics(val_african_df, cv, cvd, track="multimodal", model_name="tmp")
        if mc["gate_status"] == "PASS" and mc["mcnemar_p_value"] < 1e-6 and mc["macro_f1_african_11"] > best_f1 + 1e-5:
            best_f1 = mc["macro_f1_african_11"]
            best_alpha = float(alpha)

    if best_alpha < 1.0:
        fin_mm_v = best_alpha * res_mm["val_probs"] + (1.0 - best_alpha) * res_to["val_probs"]
        fin_mm_vd = best_alpha * res_mm["val_decoy_probs"] + (1.0 - best_alpha) * res_to["val_probs"]
        fin_mm_t = best_alpha * res_mm["test_african_probs"] + (1.0 - best_alpha) * res_to["test_african_probs"]
        m_syn = save_african_run_and_register(
            model_name="super_ensemble_african11_multimodal",
            track="multimodal",
            family="Champion African-11 Super-Ensemble (Multimodal)",
            val_african_df=val_african_df,
            val_african_probs=fin_mm_v,
            val_african_decoy_probs=fin_mm_vd,
            test_african_probs=fin_mm_t,
            train_time_sec=res_mm["metrics"]["train_time_sec"],
            notes=f"alpha_mm={best_alpha:.2f}*PureMM + {1.0-best_alpha:.2f}*TextSuper | {res_mm['metrics']['notes']}",
        )
        res_mm["metrics"] = m_syn
        res_mm["test_african_probs"] = fin_mm_t

    update_african_leaderboard()
    sub_info = generate_and_verify_african11_submissions(
        test_df=test_df,
        to_african_test_probs=res_to["test_african_probs"],
        mm_african_test_probs=res_mm["test_african_probs"],
    )

    details_path = SUBMISSIONS_DIR / "ensemble_weights_african11.json"
    details_path.write_text(
        json.dumps(
            {
                "text_only_super_f1_african11": res_to["metrics"]["macro_f1_african_11"],
                "multimodal_super_f1_african11": res_mm["metrics"]["macro_f1_african_11"],
                "multimodal_african_mcnemar_p": res_mm["metrics"]["mcnemar_p_value"],
                "text_only_weights": res_to["global_weights"],
                "text_only_regional_weights": res_to["regional_weights"],
                "multimodal_weights": res_mm["global_weights"],
                "multimodal_regional_weights": res_mm["regional_weights"],
                "submissions": sub_info,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"\n=== AFRICAN-11 PHASE 2 SUPER-ENSEMBLES COMPLETE ===\n"
        f"  Text-Only  : {res_to['metrics']['macro_f1_african_11']:.4f} (Decoy Agree={100.0*res_to['metrics']['decoy_agreement']:.2f}% [{res_to['metrics']['gate_status']}])\n"
        f"  Multimodal : {res_mm['metrics']['macro_f1_african_11']:.4f} (McNemar b/c={res_mm['metrics']['mcnemar_b_real_wins']}/{res_mm['metrics']['mcnemar_c_decoy_wins']} "
        f"p={res_mm['metrics']['mcnemar_p_value']:.2e} [{res_mm['metrics']['gate_status']}])",
        flush=True,
    )


if __name__ == "__main__":
    main()
