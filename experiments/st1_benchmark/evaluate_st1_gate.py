"""Official ST1 Scorer, Synthetic Decoy Gate Simulator, Exact McNemar Test & Thread-Safe Leaderboard."""
from __future__ import annotations

import argparse
import fcntl
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from config import (
    AFRICAN_LANGUAGES,
    ASIAN_LANGUAGES,
    EMOTIONS,
    ENGLISH_LANGUAGES,
    LEADERBOARD_CSV,
    LEADERBOARD_MD,
    PREDS_DIR,
)
from data_utils import load_st1_data


def official_lang_macro_f1(gold: np.ndarray, pred: np.ndarray, num_classes: int = 8) -> float:
    """Exact Codabench ST1 per-language Macro-F1: average F1 over classes present in gold."""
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


def compute_st1_metrics(
    val_df: pd.DataFrame,
    val_probs: np.ndarray,
    val_decoy_probs: np.ndarray | None,
    track: str,
    model_name: str,
    family: str = "",
    train_time_sec: float = 0.0,
    notes: str = "",
) -> dict[str, Any]:
    """Evaluate predictions on validation and synthetic validation decoys.

    track: 'text_only' or 'multimodal'
    """
    assert track in ("text_only", "multimodal", "image_only")
    gold = val_df["label"].to_numpy()
    langs = val_df["language"].to_numpy()

    pred_real = np.argmax(val_probs, axis=-1)
    if val_decoy_probs is None:
        # Deterministic text-only model has identical probs when caption+language unchanged
        val_decoy_probs = val_probs
    pred_decoy = np.argmax(val_decoy_probs, axis=-1)

    per_lang_f1: dict[str, float] = {}
    per_lang_decoy_f1: dict[str, float] = {}
    for lang in sorted(np.unique(langs)):
        mask = (langs == lang)
        per_lang_f1[lang] = official_lang_macro_f1(gold[mask], pred_real[mask])
        per_lang_decoy_f1[lang] = official_lang_macro_f1(gold[mask], pred_decoy[mask])

    macro_f1_all = float(np.mean(list(per_lang_f1.values())))
    macro_f1_decoy = float(np.mean(list(per_lang_decoy_f1.values())))
    macro_f1_african = float(np.mean([per_lang_f1[l] for l in AFRICAN_LANGUAGES if l in per_lang_f1]))
    macro_f1_asian = float(np.mean([per_lang_f1[l] for l in ASIAN_LANGUAGES if l in per_lang_f1]))
    macro_f1_english = float(np.mean([per_lang_f1[l] for l in ENGLISH_LANGUAGES if l in per_lang_f1]))

    acc_real = float(np.mean(pred_real == gold))
    acc_decoy = float(np.mean(pred_decoy == gold))
    decoy_agreement = float(np.mean(pred_real == pred_decoy))

    # Discordant pairs for Exact One-Sided McNemar Test:
    # b = right on real & wrong on decoy; c = wrong on real & right on decoy
    real_ok = (pred_real == gold)
    decoy_ok = (pred_decoy == gold)
    b = int(np.sum(real_ok & (~decoy_ok)))
    c = int(np.sum((~real_ok) & decoy_ok))
    if b + c > 0:
        mcnemar_p = float(binomtest(b, n=b + c, p=0.5, alternative="greater").pvalue)
    else:
        mcnemar_p = 1.0

    text_gate_status = "PASS" if decoy_agreement >= 0.99 else "FAIL"
    mm_gate_status = "PASS" if (mcnemar_p < 0.05 and b > c) else "FAIL"
    active_gate_status = text_gate_status if track == "text_only" else mm_gate_status

    return {
        "model_name": model_name,
        "track": track,
        "family": family,
        "macro_f1_28": round(macro_f1_all, 5),
        "macro_f1_african_11": round(macro_f1_african, 5),
        "macro_f1_asian_16": round(macro_f1_asian, 5),
        "macro_f1_english": round(macro_f1_english, 5),
        "macro_f1_decoy_28": round(macro_f1_decoy, 5),
        "acc_real": round(acc_real, 5),
        "acc_decoy": round(acc_decoy, 5),
        "decoy_agreement": round(decoy_agreement, 5),
        "mcnemar_b_real_wins": b,
        "mcnemar_c_decoy_wins": c,
        "mcnemar_p_value": mcnemar_p,
        "gate_status": active_gate_status,
        "train_time_sec": round(train_time_sec, 1),
        "notes": notes,
        "per_language_f1": per_lang_f1,
    }


def save_run_outputs_and_register(
    model_name: str,
    track: str,
    family: str,
    val_df: pd.DataFrame,
    val_probs: np.ndarray,
    val_decoy_probs: np.ndarray | None = None,
    test_probs: np.ndarray | None = None,
    train_time_sec: float = 0.0,
    notes: str = "",
) -> dict[str, Any]:
    """Save val/decoy/test probability matrices (.npy), metrics.json, and update leaderboard."""
    run_dir = PREDS_DIR / model_name
    run_dir.mkdir(parents=True, exist_ok=True)

    np.save(run_dir / "val_probs.npy", val_probs.astype(np.float32))
    if val_decoy_probs is not None:
        np.save(run_dir / "val_decoy_probs.npy", val_decoy_probs.astype(np.float32))
    else:
        np.save(run_dir / "val_decoy_probs.npy", val_probs.astype(np.float32))
    if test_probs is not None:
        np.save(run_dir / "test_probs.npy", test_probs.astype(np.float32))

    metrics = compute_st1_metrics(
        val_df=val_df,
        val_probs=val_probs,
        val_decoy_probs=val_decoy_probs,
        track=track,
        model_name=model_name,
        family=family,
        train_time_sec=train_time_sec,
        notes=notes,
    )
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    update_leaderboard(metrics)
    return metrics


def update_leaderboard(metrics: dict[str, Any]) -> None:
    """Process-safe update of leaderboard.csv and leaderboard.md using file locking."""
    lock_path = LEADERBOARD_CSV.with_suffix(".lock")
    row = {k: v for k, v in metrics.items() if k != "per_language_f1"}
    row["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    with open(lock_path, "w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            if LEADERBOARD_CSV.is_file():
                df = pd.read_csv(LEADERBOARD_CSV)
                df = df[df["model_name"] != row["model_name"]]
                df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            else:
                df = pd.DataFrame([row])

            df = df.sort_values(by=["track", "macro_f1_28"], ascending=[True, False]).reset_index(drop=True)
            df.to_csv(LEADERBOARD_CSV, index=False)
            _render_markdown_leaderboard(df)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _render_markdown_leaderboard(df: pd.DataFrame) -> None:
    lines: list[str] = [
        "# SemEval-2027 Task 12 (ArtEmotion-28) — Subtask 1 Unified Benchmark Leaderboard",
        "",
        f"*Last updated: {time.strftime('%Y-%m-%d %H:%M:%S')} | Metric: Official Unweighted Mean of Per-Language Macro-F1 across 28 Languages*",
        "",
    ]

    # Summary comparison
    best_text = df[df["track"] == "text_only"]["macro_f1_28"].max() if (df["track"] == "text_only").any() else None
    best_mm = df[(df["track"] == "multimodal") & (df["gate_status"] == "PASS")]["macro_f1_28"].max() if ((df["track"] == "multimodal") & (df["gate_status"] == "PASS")).any() else None

    lines.append("## Executive Summary")
    lines.append("- **Official Reference Baselines (`baselines/st1/README.md`)**: Text-Only `xlm-roberta-base` = `0.5500` | Multimodal `XLM-R + ViT` = `0.5350`")
    if best_text is not None:
        lines.append(f"- **Best Text-Only Run**: `{best_text:.4f}`")
    if best_mm is not None:
        delta_str = f" (`{best_mm - best_text:+.4f}` vs Best Text-Only)" if best_text is not None else ""
        lines.append(f"- **Best Gate-Verified Multimodal Run**: `{best_mm:.4f}`{delta_str}")
    lines.append("")

    # Table 1: Multimodal
    mm_df = df[df["track"] == "multimodal"].sort_values("macro_f1_28", ascending=False)
    lines.append("## 1. Multimodal Approaches (`image + caption + language`)")
    lines.append("| Rank | Model | Family | Macro-F1 (28) | African (11) | Asian (16) | English | Acc Real | Acc Decoy | McNemar (b/c) | McNemar p-val | Decoy Gate | Time (s) |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|")
    for idx, r in enumerate(mm_df.itertuples(index=False), start=1):
        p_str = f"{r.mcnemar_p_value:.2e}" if r.mcnemar_p_value < 0.001 else f"{r.mcnemar_p_value:.4f}"
        gate_badge = f"PASS (p={p_str})" if r.gate_status == "PASS" else f"FAIL (p={p_str})"
        lines.append(
            f"| {idx} | `{r.model_name}` | {r.family} | **{r.macro_f1_28:.4f}** | {r.macro_f1_african_11:.4f} | "
            f"{r.macro_f1_asian_16:.4f} | {r.macro_f1_english:.4f} | {r.acc_real:.4f} | {r.acc_decoy:.4f} | "
            f"{int(r.mcnemar_b_real_wins)}/{int(r.mcnemar_c_decoy_wins)} | `{p_str}` | **{gate_badge}** | {r.train_time_sec:.0f} |"
        )
    if mm_df.empty:
        lines.append("| - | *(no multimodal runs yet)* | - | - | - | - | - | - | - | - | - | - | - |")
    lines.append("")

    # Table 2: Text-Only
    to_df = df[df["track"] == "text_only"].sort_values("macro_f1_28", ascending=False)
    lines.append("## 2. Text-Only Approaches (`caption + language`)")
    lines.append("| Rank | Model | Family | Macro-F1 (28) | African (11) | Asian (16) | English | Val Acc | Decoy Agreement | Decoy Gate | Time (s) |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|")
    for idx, r in enumerate(to_df.itertuples(index=False), start=1):
        agree_pct = 100.0 * float(r.decoy_agreement)
        gate_badge = f"PASS ({agree_pct:.2f}%)" if r.gate_status == "PASS" else f"FAIL ({agree_pct:.2f}%)"
        lines.append(
            f"| {idx} | `{r.model_name}` | {r.family} | **{r.macro_f1_28:.4f}** | {r.macro_f1_african_11:.4f} | "
            f"{r.macro_f1_asian_16:.4f} | {r.macro_f1_english:.4f} | {r.acc_real:.4f} | {agree_pct:.2f}% | "
            f"**{gate_badge}** | {r.train_time_sec:.0f} |"
        )
    if to_df.empty:
        lines.append("| - | *(no text-only runs yet)* | - | - | - | - | - | - | - | - | - |")
    lines.append("")

    LEADERBOARD_MD.write_text("\n".join(lines), encoding="utf-8")


def rebuild_leaderboard_from_predictions() -> None:
    """Re-evaluate all saved runs in predictions/ and rebuild leaderboard.csv + leaderboard.md."""
    _, val_df, _ = load_st1_data()
    rows: list[dict[str, Any]] = []
    for run_dir in sorted(PREDS_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        meta_path = run_dir / "metrics.json"
        vp_path = run_dir / "val_probs.npy"
        if not (meta_path.is_file() and vp_path.is_file()):
            continue
        old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        val_probs = np.load(vp_path)
        vdp_path = run_dir / "val_decoy_probs.npy"
        val_decoy_probs = np.load(vdp_path) if vdp_path.is_file() else None
        metrics = compute_st1_metrics(
            val_df=val_df,
            val_probs=val_probs,
            val_decoy_probs=val_decoy_probs,
            track=old_meta["track"],
            model_name=old_meta["model_name"],
            family=old_meta.get("family", ""),
            train_time_sec=old_meta.get("train_time_sec", 0.0),
            notes=old_meta.get("notes", ""),
        )
        meta_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        row = {k: v for k, v in metrics.items() if k != "per_language_f1"}
        row["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        rows.append(row)

    if rows:
        df = pd.DataFrame(rows).sort_values(by=["track", "macro_f1_28"], ascending=[True, False]).reset_index(drop=True)
        df.to_csv(LEADERBOARD_CSV, index=False)
        _render_markdown_leaderboard(df)
        print(f"Rebuilt leaderboard with {len(df)} models -> {LEADERBOARD_MD}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="Re-evaluate all runs in predictions/")
    args = parser.parse_args()
    if args.rebuild:
        rebuild_leaderboard_from_predictions()
