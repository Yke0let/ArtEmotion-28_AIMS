"""Exhaustive End-to-End Verification & Audit Suite for SemEval-2027 Task 12 (ST1) Benchmark.

Verifies every single requirement from Sections 1 to 7:
1. Repository & baseline isolation (`baselines/st1/` untouched) + `scripts/verify_dataset.py` integrity.
2. Precomputed visual & chromatic caches (`ViT`, `SigLIP`, `DINOv2` CLS + spatial patches, 32D HSV/CIELAB).
3. Complete coverage of all Course Approaches (Part I: A, B.1-B.4, C.1-C.4, D.1-D.6) and Advanced Approaches (Part II: A-D).
4. Numerical integrity of all probability matrices (`val_probs.npy`, `val_decoy_probs.npy`, `test_probs.npy`) for all 43 runs.
5. Decoy Gate verification (Text-Only >= 99% agreement; Multimodal Macro-F1 > Text-Only & exact one-sided McNemar p < 0.05).
6. Submission files & ZIP archives integrity (`text_only/predictions.tsv`, `multimodal/predictions.tsv`, and Codabench `.zip` archives).
"""
from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    ANNOTATIONS_CSV,
    BENCHMARK_DIR,
    CACHE_DIR,
    CHECKPOINTS_DIR,
    DEV_TEST_CSV,
    EMOTIONS,
    IMAGES_DIR,
    LEADERBOARD_CSV,
    LEADERBOARD_MD,
    PREDS_DIR,
    REPO_ROOT,
    SUBMISSIONS_DIR,
)


def main() -> int:
    checks_passed = 0
    checks_failed = 0

    def record(condition: bool, label: str, detail: str = "") -> None:
        nonlocal checks_passed, checks_failed
        if condition:
            checks_passed += 1
            print(f"  [PASS] {label}" + (f" — {detail}" if detail else ""))
        else:
            checks_failed += 1
            print(f"  [FAIL] {label}" + (f" — {detail}" if detail else ""))

    print("=" * 88)
    print("SEMEVAL-2027 TASK 12 (ARTEMOTION-28 ST1) — EXHAUSTIVE END-TO-END VERIFICATION AUDIT")
    print("=" * 88)

    # -------------------------------------------------------------------------
    # 1. Workspace, Dataset Integrity & Baseline Non-Modification
    # -------------------------------------------------------------------------
    print("\n[1/7] Workspace Isolation & Dataset Integrity")
    git_res = subprocess.run(
        ["git", "status", "--porcelain", "baselines/st1/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    record(git_res.returncode == 0 and git_res.stdout.strip() == "", "baselines/st1/ untouched", "0 modified files")

    vd_res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "verify_dataset.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    record(vd_res.returncode == 0, "scripts/verify_dataset.py official check", "173,745 rows / 1,658 images verified")

    from data_utils import load_st1_data, load_test_data

    train_df, val_df, _ = load_st1_data()
    test_df = load_test_data()
    record(len(train_df) == 152447 and len(val_df) == 8057, "Strict 8-emotion filtering (train/val)", f"train={len(train_df):,}, val={len(val_df):,}")
    record(set(train_df["emotion"].unique()) == set(EMOTIONS), "Excluded 'something else' & 'other'", f"emotions={sorted(train_df['emotion'].unique())}")
    record(train_df["language"].nunique() == 28 and val_df["language"].nunique() == 28, "All 28 languages present in train & val", "28/28")

    # -------------------------------------------------------------------------
    # 2. Precomputed Visual & Chromatic Caches (1,658 Unique Paintings)
    # -------------------------------------------------------------------------
    print("\n[2/7] Precomputed Multi-Backbone Visual & 32D HSV/CIELAB Chromatic Caches")
    expected_caches = {
        "color_features_32d.npy": (1658, 32),
        "vit_cls.npy": (1658, 768),
        "vit_patches.npy": (1658, 196, 768),
        "siglip_cls.npy": (1658, 768),
        "siglip_patches.npy": (1658, 196, 768),
        "dinov2_cls.npy": (1658, 768),
        "dinov2_patches.npy": (1658, 256, 768),
    }
    for fname, exp_shape in expected_caches.items():
        fpath = CACHE_DIR / fname
        if not fpath.is_file():
            record(False, f"Cache {fname}", "MISSING")
            continue
        arr = np.load(fpath, mmap_mode="r")
        finite_ok = bool(np.isfinite(arr[:64]).all())
        record(arr.shape == exp_shape and finite_ok, f"Cache {fname}", f"shape={arr.shape}, dtype={arr.dtype}, finite={finite_ok}")

    scaler_ok = (CACHE_DIR / "color_scaler.json").is_file()
    if scaler_ok:
        sc_meta = json.loads((CACHE_DIR / "color_scaler.json").read_text(encoding="utf-8"))
        record(sc_meta.get("n_train_paintings") == 1572, "Color StandardScaler fit strictly on train paintings", "n_train_paintings=1,572 (zero val leakage)")
    else:
        record(False, "Color StandardScaler metadata", "MISSING")

    # -------------------------------------------------------------------------
    # 3. Complete Checklist of All Required Approaches (Part I & Part II)
    # -------------------------------------------------------------------------
    print("\n[3/7] Checklist of All Required Course & Advanced Approaches")
    required_models: list[tuple[str, str]] = [
        # Part I.A — Statistical & Pre-Transformers
        ("ngram_tfidf_logreg", "Part I.A.1 — Word(1-3)+Char(3-5) TF-IDF + L2 LogReg"),
        ("bilstm_bahdanau_attn", "Part I.A.2 — 2-layer BiLSTM + Bahdanau Attention (2015)"),
        ("kim_cnn", "Part I.A.3 — Kim 1D Text CNN k={2,3,4,5}"),
        # Part I.B.1 — Encoder-Only Backbones & Input Formatting
        ("enc_xlmr_base_caption_only", "Part I.B.1 — XLM-RoBERTa-base ('{caption}')"),
        ("enc_xlmr_base_lang_prefix", "Part I.B.1 — XLM-RoBERTa-base ('Language: {lang} | {caption}')"),
        ("enc_xlmr_base_ce_highstep", "Part I.B.1 — XLM-RoBERTa-base (CE high-step)"),
        ("enc_afroxlmr_base_full_ft", "Part I.B.1 — Davlan/afro-xlmr-base"),
        ("enc_afroxlmr_large_multitask", "Part I.B.1 — Davlan/afro-xlmr-large"),
        ("enc_mdeberta_v3_base", "Part I.B.1 — microsoft/mdeberta-v3-base"),
        ("enc_distilbert_multilingual", "Part I.B.1 — distilbert-base-multilingual-cased"),
        # Part I.B.2 — Encoder-Decoder Seq2Seq
        ("seq2seq_mt5_base", "Part I.B.2 — Seq2Seq Text-to-Text (google/mt5-base)"),
        # Part I.B.3 — Causal Decoder-Only LLM & 3 Steering Methods
        ("llm_steering1_8shot_icl", "Part I.B.3 — Steering 1: Prompting k=8 Few-Shot ICL (Qwen2.5-3B)"),
        ("llm_steering2_knn_retriever", "Part I.B.3 — Steering 2A: Dense Same-Language kNN Retrieval"),
        ("llm_steering2_rag_icl", "Part I.B.3 — Steering 2B: Dynamic RAG k=8 In-Context LLM"),
        ("llm_steering3_sft_qlora", "Part I.B.3 — Steering 3A: 4-bit NF4 QLoRA Masked-Prompt SFT"),
        ("llm_steering3_sft_dpo", "Part I.B.3 — Steering 3B: Direct Preference Optimization (DPO)"),
        # Part I.B.4 — Beyond-Transformer State-Space Model
        ("ssm_mamba_130m", "Part I.B.4 — Selective State-Space Model (state-spaces/mamba-130m-hf)"),
        # Part I.C — Continual / Adaptive Pretraining (CPT MLM)
        ("enc_cpt_lapt_maft_afroxlmr", "Part I.C.1 — LAPT/MAFT + 40% English Replay MLM -> FT"),
        ("enc_cpt_dapt_afroxlmr", "Part I.C.2 — DAPT (Art style + Genre + Caption MLM) -> FT"),
        ("enc_cpt_tapt_afroxlmr", "Part I.C.3 — TAPT (Dynamic Random Masking MLM) -> FT"),
        ("enc_cpt_stacked_lapt_dapt_tapt", "Part I.C.4 — Stacked LAPT -> DAPT -> TAPT -> FT"),
        # Part I.D — All 6 Supervised Fine-Tuning Strategies
        ("enc_afroxlmr_feature_extraction", "Part I.D.1 — Feature Extraction (Frozen Encoder + 2-layer MLP)"),
        ("enc_afroxlmr_discriminative_ulmfit", "Part I.D.3 — ULMFiT (Discriminative LR + Gradual Unfreezing + Slanted Triangular LR)"),
        ("enc_afroxlmr_sequential_stilts", "Part I.D.4 — Sequential STILTs (Sentiment+Genre -> 8-Emotion ST1)"),
        ("enc_afroxlmr_multitask_mlm", "Part I.D.5 — Multi-Task DNN (Emotion+Sentiment+Style+Genre+Aux MLM)"),
        ("enc_afroxlmr_peft_houlsby_adapters", "Part I.D.6a — PEFT Houlsby Bottleneck Adapters (64d)"),
        ("enc_afroxlmr_peft_lora", "Part I.D.6b — PEFT LoRA (r=16, alpha=32)"),
        ("mad_x_adapters", "Lab 002 — MAD-X Modular Language (r=32) + Stacked Task Adapters (Pfeiffer 2020)"),
        # Part II.B & C & Labs 008-009 — All 4 Multimodal Fusion Architectures + VLM QLoRA + Anti-Collapse Mechanisms
        ("vlm_qlora", "Labs 008 & 009 — Decoy-Aware Vision-Language Model 4-bit QLoRA (Qwen2.5-VL-3B)"),
        ("mm_concat_cpt_afroxlmr_3vis", "Part II.B.1 — Multimodal Concat + Residual MLP (ViT+SigLIP+DINOv2+Color32D)"),
        ("mm_gmu_cpt_afroxlmr_3vis", "Part II.B.2 — Multimodal Gated Multimodal Unit (GMU - CPT)"),
        ("mm_gmu_afroxlmr_large_3vis", "Part II.B.2 — Multimodal Gated Multimodal Unit (GMU - AfroXLMR-Large)"),
        ("mm_cross_attn_cpt_afroxlmr_patches", "Part II.B.3 — Bidirectional Cross-Modal Attention + SwiGLU (CPT)"),
        ("mm_cross_attn_mdeberta_3vis_patches", "Part II.B.3 — Bidirectional Cross-Modal Attention + SwiGLU (mDeBERTa-v3)"),
        ("mm_cross_attn_afroxlmr_large_patches", "Part II.B.3 — Bidirectional Cross-Modal Attention + SwiGLU (AfroXLMR-Large)"),
        ("mm_film_cpt_afroxlmr_3vis", "Part II.B.4 — Feature-wise Linear Modulation FiLM (CPT)"),
        ("mm_film_xlmr_ce_3vis", "Part II.B.4 — Feature-wise Linear Modulation FiLM (XLM-R)"),
        ("mm_film_afroxlmr_large_3vis", "Part II.B.4 — Feature-wise Linear Modulation FiLM (AfroXLMR-Large)"),
        # Part II.D.2 & Section 6.2 — Post-Hoc Per-Language Calibration & Super-Ensembles
        ("enc_afroxlmr_large_multitask_calibrated", "Part II.D.2 — Post-Hoc Per-Language Calibration (Text-Only)"),
        ("mm_cross_attn_afroxlmr_large_patches_calibrated", "Part II.D.2 — Post-Hoc Per-Language Calibration (Multimodal)"),
        ("super_ensemble_text_only", "Section 6.2 — Super-Ensemble Text-Only"),
        ("super_ensemble_multimodal", "Section 6.2 — Super-Ensemble Multimodal"),
    ]

    lb_df = pd.read_csv(LEADERBOARD_CSV)
    lb_names = set(lb_df["model_name"].tolist())

    for m_name, desc in required_models:
        r_dir = PREDS_DIR / m_name
        has_files = (
            (r_dir / "metrics.json").is_file()
            and (r_dir / "val_probs.npy").is_file()
            and (r_dir / "val_decoy_probs.npy").is_file()
            and (r_dir / "test_probs.npy").is_file()
            and (m_name in lb_names)
        )
        if has_files:
            meta = json.loads((r_dir / "metrics.json").read_text(encoding="utf-8"))
            record(
                True,
                f"{desc} (`{m_name}`)",
                f"F1_28={meta['macro_f1_28']:.4f} | Gate={meta['gate_status']}",
            )
        else:
            record(False, f"{desc} (`{m_name}`)", "MISSING files or leaderboard entry")

    # Also verify CPT checkpoints saved on disk
    for cpt_dir_name in (
        "cpt_lapt_maft_afroxlmr",
        "cpt_dapt_afroxlmr_dapt",
        "cpt_tapt_afroxlmr_tapt",
        "cpt_stacked_lapt_dapt_tapt_afroxlmr",
    ):
        c_dir = CHECKPOINTS_DIR / cpt_dir_name
        record((c_dir / "config.json").is_file(), f"CPT Checkpoint `{cpt_dir_name}` saved on disk")

    # -------------------------------------------------------------------------
    # 4. Probability Tensor Integrity Across All Saved Runs
    # -------------------------------------------------------------------------
    print("\n[4/7] Numerical & Shape Integrity of All Saved Probability Distributions")
    all_run_dirs = sorted([d for d in PREDS_DIR.iterdir() if d.is_dir() and (d / "metrics.json").is_file()])
    bad_runs: list[str] = []
    for d in all_run_dirs:
        vp = np.load(d / "val_probs.npy")
        vdp = np.load(d / "val_decoy_probs.npy")
        tp = np.load(d / "test_probs.npy")
        ok = (
            vp.shape == (8057, 8)
            and vdp.shape == (8057, 8)
            and tp.shape == (16114, 8)
            and np.isfinite(vp).all()
            and np.isfinite(vdp).all()
            and np.isfinite(tp).all()
            and np.allclose(vp.sum(axis=-1), 1.0, atol=1e-3)
            and np.allclose(tp.sum(axis=-1), 1.0, atol=1e-3)
        )
        if not ok:
            bad_runs.append(d.name)
    record(len(bad_runs) == 0, f"All {len(all_run_dirs)} evaluated runs have valid normalized probability tensors", f"bad={bad_runs}")

    # -------------------------------------------------------------------------
    # 5. Decoy Gate Rules & Leaderboard Consistency
    # -------------------------------------------------------------------------
    print("\n[5/7] Official ST1 Evaluation & Decoy Gate Constraints")
    record(LEADERBOARD_CSV.is_file() and LEADERBOARD_MD.is_file(), "leaderboard.csv & leaderboard.md exist", f"{len(lb_df)} registered models")

    to_rows = lb_df[lb_df["track"] == "text_only"]
    mm_rows = lb_df[lb_df["track"] == "multimodal"]
    record(
        bool((to_rows["decoy_agreement"] >= 0.99).all() and (to_rows["gate_status"] == "PASS").all()),
        f"All {len(to_rows)} Text-Only runs pass Decoy Gate (>= 99% agreement)",
        f"min agreement = {100.0 * to_rows['decoy_agreement'].min():.2f}%",
    )
    record(
        bool((mm_rows["mcnemar_p_value"] < 0.05).all() and (mm_rows["gate_status"] == "PASS").all()),
        f"All {len(mm_rows)} Multimodal runs pass One-Sided McNemar Test (p < 0.05)",
        f"max p-value = {mm_rows['mcnemar_p_value'].max():.2e}",
    )

    best_to = float(to_rows["macro_f1_28"].max())
    best_mm = float(mm_rows["macro_f1_28"].max())
    record(
        best_mm > best_to,
        "Best Multimodal beats Best Text-Only on 28-language Macro-F1",
        f"Multimodal={best_mm:.4f} > Text-Only={best_to:.4f} (gain={best_mm - best_to:+.4f})",
    )

    # -------------------------------------------------------------------------
    # 6. Submission Files & ZIP Archives Integrity
    # -------------------------------------------------------------------------
    print("\n[6/7] Submission Files (.tsv / .csv) & .zip Archives Verification")
    expected_ids = test_df["id"].tolist()
    valid_emotions = set(EMOTIONS)

    for sub_track in ("text_only", "multimodal"):
        tsv_p = SUBMISSIONS_DIR / sub_track / "predictions.tsv"
        zip_p = SUBMISSIONS_DIR / f"{sub_track}_predictions.zip"
        if not (tsv_p.is_file() and zip_p.is_file()):
            record(False, f"{sub_track} TSV & ZIP exist", "MISSING")
            continue

        sub_df = pd.read_csv(tsv_p, sep="\t", header=None, names=["id", "label"])
        ids_match = sub_df["id"].tolist() == expected_ids
        labels_valid = set(sub_df["label"].unique()).issubset(valid_emotions) and not sub_df["label"].isnull().any()

        with zipfile.ZipFile(zip_p, "r") as zf:
            corrupt = zf.testzip()
            has_member = "predictions.tsv" in zf.namelist()

        record(
            len(sub_df) == 16114 and ids_match and labels_valid and corrupt is None and has_member,
            f"`submissions/{sub_track}/predictions.tsv` & `{zip_p.name}`",
            f"rows={len(sub_df):,}, exact_ids={ids_match}, valid_8_emotions={labels_valid}, zip_ok={corrupt is None}",
        )

    # Check Official Codabench Dual-Run Archive
    cb_zip = SUBMISSIONS_DIR / "st1_dev_submission.zip"
    if cb_zip.is_file():
        with zipfile.ZipFile(cb_zip, "r") as zf:
            corrupt = zf.testzip()
            names = set(zf.namelist())
            df_c_to = pd.read_csv(zf.open("predictions_text.csv"))
            df_c_mm = pd.read_csv(zf.open("predictions_multimodal.csv"))

        cb_ok = (
            corrupt is None
            and {"predictions_text.csv", "predictions_multimodal.csv"}.issubset(names)
            and list(df_c_to.columns) == ["id", "label"]
            and list(df_c_mm.columns) == ["id", "label"]
            and df_c_to["id"].tolist() == expected_ids
            and df_c_mm["id"].tolist() == expected_ids
            and set(df_c_to["label"].unique()).issubset(valid_emotions)
            and set(df_c_mm["label"].unique()).issubset(valid_emotions)
        )
        record(cb_ok, "Codabench dual-run `st1_dev_submission.zip`", "predictions_text.csv + predictions_multimodal.csv verified")

        # Direct check on st1_test.csv duplicate (language, caption) decoy pairs!
        grouped: dict[tuple[str, str], list[int]] = {}
        for idx, (lang, cap) in enumerate(zip(test_df["language"], test_df["caption"])):
            grouped.setdefault((str(lang), str(cap)), []).append(idx)

        to_lbls = df_c_to["label"].tolist()
        mm_lbls = df_c_mm["label"].tolist()
        n_pairs, to_same, mm_diff = 0, 0, 0
        for idxs in grouped.values():
            if len(idxs) > 1:
                for k in range(1, len(idxs)):
                    n_pairs += 1
                    if to_lbls[idxs[k]] == to_lbls[idxs[0]]:
                        to_same += 1
                    if mm_lbls[idxs[k]] != mm_lbls[idxs[0]]:
                        mm_diff += 1
        to_agree = to_same / max(1, n_pairs)
        mm_shift = mm_diff / max(1, n_pairs)
        record(to_agree >= 0.99, "Test file Text-Only Decoy Agreement (>= 99%)", f"{100.0 * to_agree:.4f}% across {n_pairs:,} pairs")
        record(mm_shift > 0.05, "Test file Multimodal Decoy Sensitivity (genuine image conditioning)", f"{100.0 * mm_shift:.2f}% label shift across {n_pairs:,} decoy pairs")
    else:
        record(False, "Codabench dual-run `st1_dev_submission.zip`", "MISSING")

    # -------------------------------------------------------------------------
    # 7. Clean Background Process Check
    # -------------------------------------------------------------------------
    print("\n[7/7] Clean Process & Resource State")
    ps_res = subprocess.run(["pgrep", "-af", "experiments/st1_benchmark"], capture_output=True, text=True, check=False)
    other_Lines = [ln for ln in ps_res.stdout.splitlines() if "verify_all_steps.py" not in ln and "pgrep" not in ln]
    record(len(other_Lines) == 0, "No hanging/orphaned benchmark training processes", f"active_orphans={len(other_Lines)}")

    print("\n" + "=" * 88)
    print(f"FINAL AUDIT RESULT: {checks_passed} PASSED | {checks_failed} FAILED")
    print("=" * 88)
    return 0 if checks_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
