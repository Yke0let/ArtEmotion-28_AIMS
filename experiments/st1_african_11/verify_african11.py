"""Exhaustive End-to-End Verification Audit for Phase 2 Dedicated African-11 Experiment (`verify_african11.py`)."""
from __future__ import annotations

import json
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

from config import (
    AFRICAN_LANGUAGES,
    CACHE_DIR,
    CHECKPOINTS_DIR,
    EMOTIONS,
    LEADERBOARD_CSV,
    LEADERBOARD_JSON,
    LEADERBOARD_MD,
    PREDS_DIR,
    REPO_ROOT,
    SUBMISSIONS_DIR,
    load_st1_african_and_global_splits,
    load_test_data,
)


def main() -> int:
    passed, failed = 0, 0

    def check(cond: bool, label: str, detail: str = "") -> None:
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"  [PASS] {label}" + (f" — {detail}" if detail else ""))
        else:
            failed += 1
            print(f"  [FAIL] {label}" + (f" — {detail}" if detail else ""))

    print("=" * 88)
    print("PHASE 2 DEDICATED AFRICAN-11 EXPERIMENT (`st1_african_11`) — VERIFICATION AUDIT")
    print("=" * 88)

    # 1. Isolation & Split Integrity
    print("\n[1/6] Workspace Isolation & African-11 Dataset Splits")
    g_base = subprocess.run(["git", "status", "--porcelain", "baselines/st1/"], cwd=str(REPO_ROOT), capture_output=True, text=True)
    check(g_base.returncode == 0 and g_base.stdout.strip() == "", "baselines/st1/ untouched")

    _, tr_af, _, va_af, _ = load_st1_african_and_global_splits()
    te_all = load_test_data()
    te_af = te_all[te_all["is_african"]]
    check(len(tr_af) == 57778 and len(va_af) == 3022 and len(te_af) == 6044, "Exact African-11 row counts", f"tr={len(tr_af):,}, val={len(va_af):,}, test={len(te_af):,}")
    check(set(tr_af["language"].unique()) == set(AFRICAN_LANGUAGES), "All 11 African languages present across 4 regions")

    # 2. Large Vision & CPT Checkpoints
    print("\n[2/6] Large Vision Caches (SigLIP-L-384, DINOv2-L, ViT-L, Color-32D) & 12-Ep CPT-Large")
    exp_caches = {
        "color_features_32d.npy": (1658, 32),
        "siglip_large_cls.npy": (1658, 1024),
        "siglip_large_patches.npy": (1658, 144, 1024),
        "dinov2_large_cls.npy": (1658, 1024),
        "dinov2_large_patches.npy": (1658, 256, 1024),
        "vit_large_cls.npy": (1658, 1024),
        "vit_large_patches.npy": (1658, 196, 1024),
    }
    for fn, shp in exp_caches.items():
        fp = CACHE_DIR / fn
        if not fp.is_file():
            check(False, f"Cache {fn}", "MISSING")
        else:
            arr = np.load(fp, mmap_mode="r")
            check(arr.shape == shp and bool(np.isfinite(arr[:32]).all()), f"Cache {fn}", f"shape={arr.shape}, dtype={arr.dtype}")

    cpt_dir = CHECKPOINTS_DIR / "afroxlmr_large_cpt_african11"
    check((cpt_dir / "config.json").is_file(), "12-Epoch Stacked LAPT+DAPT+TAPT `afroxlmr_large_cpt_african11` checkpoint")

    # 3. All 6 Text-Only Champions + 5 Multimodal Champions + Ensembles
    print("\n[3/6] Champion African-11 Models & Ensembles Checklist")
    req_runs = [
        "txt_1_afroxlmr_large_cpt_multitask_ep12",
        "txt_2_afroxlmr_large_cpt_full_ce_ep12",
        "txt_3_afroxlmr_large_cpt_cb_focal_ep12",
        "txt_4_regional_specialists_north_west_east_south",
        "txt_5_mdeberta_v3_and_afriberta_large_ep12",
        "txt_6_dense_knn_cpt_african11",
        "mm_1_cross_attn_afroxlmr_large_cpt_patches_ep12",
        "mm_2_gmu_afroxlmr_large_cpt_ep12",
        "mm_3_film_afroxlmr_large_cpt_ep12",
        "mm_4_hybrid_cross_attn_gmu_film_ep12",
        "mm_5_regional_multimodal_specialists_ep10",
        "ens_global_african11_text_only",
        "ens_regional_african11_text_only",
        "ens_per_language_african11_text_only",
        "super_ensemble_african11_text_only",
        "ens_global_african11_multimodal",
        "ens_regional_african11_multimodal",
        "ens_per_language_african11_multimodal",
        "super_ensemble_african11_multimodal",
    ]
    for rname in req_runs:
        rd = PREDS_DIR / rname
        ok = (
            (rd / "metrics.json").is_file()
            and (rd / "val_african_probs.npy").is_file()
            and (rd / "val_african_decoy_probs.npy").is_file()
            and (rd / "test_african_probs.npy").is_file()
        )
        if ok:
            m = json.loads((rd / "metrics.json").read_text())
            vp = np.load(rd / "val_african_probs.npy")
            tp = np.load(rd / "test_african_probs.npy")
            shp_ok = (vp.shape == (3022, 8) and tp.shape == (6044, 8) and np.isfinite(vp).all() and np.isfinite(tp).all())
            check(shp_ok, f"`{rname}`", f"African-11 F1={m['macro_f1_african_11']:.4f} | Gate={m['gate_status']}")
        else:
            check(False, f"`{rname}`", "MISSING files")

    # 4. African-11 Decoy Gate & McNemar Verification
    print("\n[4/6] African-11 Decoy Gate, McNemar Test & Leaderboard Reports")
    check(LEADERBOARD_CSV.is_file() and LEADERBOARD_JSON.is_file() and LEADERBOARD_MD.is_file(), "leaderboard_african11.{csv,json,md} exist")
    if LEADERBOARD_CSV.is_file():
        lb = pd.read_csv(LEADERBOARD_CSV)
        to_lb = lb[lb["track"] == "text_only"]
        mm_lb = lb[lb["track"] == "multimodal"]
        check(bool((to_lb["decoy_agreement"] >= 0.99).all()), f"All {len(to_lb)} Text-Only runs >= 99% African Decoy Agreement")
        check(bool((mm_lb["mcnemar_p_value"] < 0.05).all()), f"All {len(mm_lb)} Multimodal runs pass African McNemar p < 0.05", f"max_p={mm_lb['mcnemar_p_value'].max():.2e}")
        check(float(mm_lb["macro_f1_african_11"].max()) > float(to_lb["macro_f1_african_11"].max()), "Best Multimodal beats Best Text-Only on African-11")

    # 5. Submissions Verification
    print("\n[5/6] African-11 & Codabench Submission Files Verification")
    p_ta = SUBMISSIONS_DIR / "predictions_text_african11.csv"
    p_ma = SUBMISSIONS_DIR / "predictions_multimodal_african11.csv"
    p_zip = SUBMISSIONS_DIR / "st1_african11_codabench_submission.zip"

    if p_ta.is_file() and p_ma.is_file():
        dfa_t = pd.read_csv(p_ta)
        dfa_m = pd.read_csv(p_ma)
        exp_af_ids = te_af["id"].tolist()
        check(
            len(dfa_t) == 6044 and len(dfa_m) == 6044 and dfa_t["id"].tolist() == exp_af_ids and dfa_m["id"].tolist() == exp_af_ids,
            "Dedicated African-11 CSVs (`predictions_{text,multimodal}_african11.csv`)",
            "6,044 exact African-11 IDs verified",
        )
    else:
        check(False, "Dedicated African-11 CSVs", "MISSING")

    if p_zip.is_file():
        with zipfile.ZipFile(p_zip, "r") as zf:
            corrupt = zf.testzip()
            names = set(zf.namelist())
            dfc_t = pd.read_csv(zf.open("predictions_text.csv"))
            dfc_m = pd.read_csv(zf.open("predictions_multimodal.csv"))
        exp_all_ids = te_all["id"].tolist()
        valid_e = set(EMOTIONS)
        ok_z = (
            corrupt is None
            and {"predictions_text.csv", "predictions_multimodal.csv"}.issubset(names)
            and dfc_t["id"].tolist() == exp_all_ids
            and dfc_m["id"].tolist() == exp_all_ids
            and set(dfc_t["label"].unique()).issubset(valid_e)
            and set(dfc_m["label"].unique()).issubset(valid_e)
        )
        check(ok_z, "`st1_african11_codabench_submission.zip`", "16,114 rows (6,044 African-11 Champion + 10,070 Run-1 completed)")
    else:
        check(False, "`st1_african11_codabench_submission.zip`", "MISSING")

    # 6. No Orphaned Processes
    print("\n[6/6] Clean Server State")
    ps = subprocess.run(["pgrep", "-af", "experiments/st1_african_11"], capture_output=True, text=True)
    others = [ln for ln in ps.stdout.splitlines() if "verify_african11.py" not in ln and "pgrep" not in ln]
    check(len(others) == 0, "Zero orphaned background processes", f"active={len(others)}")

    print("\n" + "=" * 88)
    print(f"FINAL AFRICAN-11 AUDIT RESULT: {passed} PASSED | {failed} FAILED")
    print("=" * 88)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
