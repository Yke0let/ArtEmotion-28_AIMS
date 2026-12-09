"""Dedicated African-11 Scorer, Regional Breakdown, Run 1 vs Run 2 Comparison & Decoy Gate Evaluator (`evaluate_african_gate.py`).

Computes and registers in `leaderboard_african11.csv`, `leaderboard_african11.json`, and `leaderboard_african11.md`:
1. Mean Macro-F1 across the 11 African languages (`macro_f1_african_11`).
2. Regional Macro-F1 across all 4 African Macro-Regions:
   - North Africa (1) : Darija
   - West Africa  (3) : Hausa, Igbo, Yoruba
   - East Africa  (3) : Swahili, Kinyarwanda, Emakhuwa
   - South Africa (4) : IsiZulu, IsiXhosa, Setswana, IsiNdebele
3. Exact Before vs After comparison against Run 1 (`experiments/st1_benchmark/`) per language & per region.
4. Decoy Gate verification computed SPECIFICALLY on the 3,022 African-11 validation pairs:
   - Text-Only: Decoy Agreement >= 99% (100.00%).
   - Multimodal: Acc_real vs Acc_decoy & Exact One-Sided McNemar Test (p < 0.05) on African-11 pairs.
"""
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
    AFRICAN_REGIONS,
    BENCHMARK_V1_DIR,
    LEADERBOARD_CSV,
    LEADERBOARD_JSON,
    LEADERBOARD_MD,
    PREDS_DIR,
    REGION_NAMES,
    load_st1_african_and_global_splits,
)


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


def load_run1_african_reference() -> dict[str, dict[str, Any]]:
    """Load Run 1 (`experiments/st1_benchmark/`) best Text-Only & Multimodal reference scores on the 11 African languages."""
    refs: dict[str, dict[str, Any]] = {}
    mapping = {
        "text_only": ("super_ensemble_text_only", "enc_afroxlmr_large_ce_ep6"),
        "multimodal": ("super_ensemble_multimodal", "mm_gmu_afroxlmr_large_ce_3vis_ep6"),
    }
    for track, (ens_name, single_name) in mapping.items():
        ens_p = BENCHMARK_V1_DIR / "predictions" / ens_name / "metrics.json"
        sng_p = BENCHMARK_V1_DIR / "predictions" / single_name / "metrics.json"
        entry: dict[str, Any] = {}
        if ens_p.is_file():
            d = json.loads(ens_p.read_text(encoding="utf-8"))
            per_l = {l: float(d["per_language_f1"][l]) for l in AFRICAN_LANGUAGES if l in d.get("per_language_f1", {})}
            reg_f1 = {
                reg: float(np.mean([per_l[l] for l in langs if l in per_l]))
                for reg, langs in AFRICAN_REGIONS.items()
            }
            entry["ensemble_name"] = ens_name
            entry["ensemble_african11"] = float(np.mean(list(per_l.values()))) if per_l else 0.0
            entry["ensemble_per_lang"] = per_l
            entry["ensemble_per_region"] = reg_f1
        if sng_p.is_file():
            ds = json.loads(sng_p.read_text(encoding="utf-8"))
            s_per_l = {l: float(ds["per_language_f1"][l]) for l in AFRICAN_LANGUAGES if l in ds.get("per_language_f1", {})}
            entry["best_single_name"] = single_name
            entry["best_single_african11"] = float(np.mean(list(s_per_l.values()))) if s_per_l else 0.0
            entry["best_single_per_lang"] = s_per_l
        refs[track] = entry
    return refs


def compute_african11_metrics(
    val_african_df: pd.DataFrame,
    val_probs: np.ndarray,
    val_decoy_probs: np.ndarray | None,
    track: str,
    model_name: str,
    family: str = "",
    train_time_sec: float = 0.0,
    notes: str = "",
) -> dict[str, Any]:
    """Compute African-11 Macro-F1, 4 Regional Macro-F1s, 11 per-language F1s, and African-11 Decoy Gate & McNemar p-value."""
    assert track in ("text_only", "multimodal")
    assert len(val_african_df) == len(val_probs), f"Expected {len(val_african_df)} rows, got {len(val_probs)}"

    gold = val_african_df["label"].to_numpy()
    langs = val_african_df["language"].to_numpy()

    pred_real = np.argmax(val_probs, axis=-1)
    if val_decoy_probs is None:
        val_decoy_probs = val_probs
    pred_decoy = np.argmax(val_decoy_probs, axis=-1)

    per_lang_f1: dict[str, float] = {}
    per_lang_decoy_f1: dict[str, float] = {}
    for lang in AFRICAN_LANGUAGES:
        m = (langs == lang)
        per_lang_f1[lang] = official_lang_macro_f1(gold[m], pred_real[m])
        per_lang_decoy_f1[lang] = official_lang_macro_f1(gold[m], pred_decoy[m])

    regional_f1: dict[str, float] = {}
    for reg, reg_langs in AFRICAN_REGIONS.items():
        regional_f1[reg] = float(np.mean([per_lang_f1[l] for l in reg_langs]))

    macro_f1_af11 = float(np.mean(list(per_lang_f1.values())))
    macro_f1_decoy_af11 = float(np.mean(list(per_lang_decoy_f1.values())))

    acc_real = float(np.mean(pred_real == gold))
    acc_decoy = float(np.mean(pred_decoy == gold))
    decoy_agreement = float(np.mean(pred_real == pred_decoy))

    # Exact One-Sided McNemar Test specifically on the 3,022 African-11 validation pairs!
    real_ok = (pred_real == gold)
    decoy_ok = (pred_decoy == gold)
    b = int(np.sum(real_ok & (~decoy_ok)))
    c = int(np.sum((~real_ok) & decoy_ok))
    mcnemar_p = float(binomtest(b, n=b + c, p=0.5, alternative="greater").pvalue) if (b + c) > 0 else 1.0

    gate_status = (
        ("PASS" if decoy_agreement >= 0.99 else "FAIL")
        if track == "text_only"
        else ("PASS" if (mcnemar_p < 0.05 and b > c) else "FAIL")
    )

    return {
        "model_name": model_name,
        "track": track,
        "family": family,
        "macro_f1_african_11": round(macro_f1_af11, 5),
        "north_africa_f1": round(regional_f1["North Africa"], 5),
        "west_africa_f1": round(regional_f1["West Africa"], 5),
        "east_africa_f1": round(regional_f1["East Africa"], 5),
        "south_africa_f1": round(regional_f1["South Africa"], 5),
        "macro_f1_decoy_african_11": round(macro_f1_decoy_af11, 5),
        "acc_real": round(acc_real, 5),
        "acc_decoy": round(acc_decoy, 5),
        "decoy_agreement": round(decoy_agreement, 5),
        "mcnemar_b_real_wins": b,
        "mcnemar_c_decoy_wins": c,
        "mcnemar_p_value": mcnemar_p,
        "gate_status": gate_status,
        "train_time_sec": round(train_time_sec, 1),
        "notes": notes,
        "regional_f1": {k: round(v, 5) for k, v in regional_f1.items()},
        "per_language_f1": {k: round(v, 5) for k, v in per_lang_f1.items()},
    }


def save_african_run_and_register(
    model_name: str,
    track: str,
    family: str,
    val_african_df: pd.DataFrame,
    val_african_probs: np.ndarray,
    val_african_decoy_probs: np.ndarray | None = None,
    test_african_probs: np.ndarray | None = None,
    train_time_sec: float = 0.0,
    notes: str = "",
) -> dict[str, Any]:
    """Save probability tensors (`val_african_probs.npy` [3022, 8], `val_african_decoy_probs.npy` [3022, 8],
    `test_african_probs.npy` [6044, 8]), write `metrics.json`, and update thread-safe African-11 leaderboards."""
    run_dir = PREDS_DIR / model_name
    run_dir.mkdir(parents=True, exist_ok=True)

    np.save(run_dir / "val_african_probs.npy", val_african_probs.astype(np.float32))
    if val_african_decoy_probs is not None:
        np.save(run_dir / "val_african_decoy_probs.npy", val_african_decoy_probs.astype(np.float32))
    else:
        np.save(run_dir / "val_african_decoy_probs.npy", val_african_probs.astype(np.float32))
    if test_african_probs is not None:
        np.save(run_dir / "test_african_probs.npy", test_african_probs.astype(np.float32))

    metrics = compute_african11_metrics(
        val_african_df=val_african_df,
        val_probs=val_african_probs,
        val_decoy_probs=val_african_decoy_probs,
        track=track,
        model_name=model_name,
        family=family,
        train_time_sec=train_time_sec,
        notes=notes,
    )
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    update_african_leaderboard()
    return metrics


def update_african_leaderboard() -> None:
    """Process-safe rebuild of `leaderboard_african11.csv`, `.json`, and `.md` from all saved `predictions/*/metrics.json`."""
    lock_path = LEADERBOARD_CSV.with_suffix(".lock")
    with open(lock_path, "w", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            all_metrics: list[dict[str, Any]] = []
            for run_dir in sorted(PREDS_DIR.iterdir()):
                mp = run_dir / "metrics.json"
                if run_dir.is_dir() and mp.is_file():
                    all_metrics.append(json.loads(mp.read_text(encoding="utf-8")))

            if not all_metrics:
                return

            all_metrics.sort(key=lambda m: (m["track"], -m["macro_f1_african_11"]))
            flat_rows = []
            for m in all_metrics:
                row = {k: v for k, v in m.items() if k not in ("regional_f1", "per_language_f1")}
                for l in AFRICAN_LANGUAGES:
                    row[f"f1_{l}"] = m["per_language_f1"].get(l, 0.0)
                flat_rows.append(row)

            df = pd.DataFrame(flat_rows)
            df.to_csv(LEADERBOARD_CSV, index=False)

            refs = load_run1_african_reference()
            json_payload = {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "run1_benchmark_reference": refs,
                "models": all_metrics,
            }
            LEADERBOARD_JSON.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
            _render_african_markdown(all_metrics, refs)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _render_african_markdown(all_metrics: list[dict[str, Any]], refs: dict[str, dict[str, Any]]) -> None:
    mm_runs = sorted([m for m in all_metrics if m["track"] == "multimodal"], key=lambda x: -x["macro_f1_african_11"])
    to_runs = sorted([m for m in all_metrics if m["track"] == "text_only"], key=lambda x: -x["macro_f1_african_11"])

    best_to = to_runs[0] if to_runs else None
    best_mm = next((m for m in mm_runs if m["gate_status"] == "PASS"), None)

    r1_to = refs.get("text_only", {}).get("ensemble_african11", 0.5854)
    r1_mm = refs.get("multimodal", {}).get("ensemble_african11", 0.6098)

    lines: list[str] = [
        "# SemEval-2027 Task 12 (ArtEmotion-28 ST1) — Phase 2 Dedicated African-11 Leaderboard",
        "",
        f"*Last updated: {time.strftime('%Y-%m-%d %H:%M:%S')} | Primary Metric: Unweighted Mean Macro-F1 across the 11 Official African Languages (4 Regions)*",
        "",
        "## Executive Summary (Before vs After on the 11 African Languages)",
        f"- **Run 1 (`st1_benchmark`) Reference Ensembles on African-11**: Text-Only = `{r1_to:.4f}` | Multimodal = `{r1_mm:.4f}`",
    ]
    if best_to:
        lines.append(
            f"- **Phase 2 Best African-11 Text-Only (`{best_to['model_name']}`)**: **`{best_to['macro_f1_african_11']:.4f}`** "
            f"(`{best_to['macro_f1_african_11'] - r1_to:+.4f}` vs Run 1 Text-Only | Decoy Gate: `{best_to['gate_status']}` `{100.0*best_to['decoy_agreement']:.2f}%`)"
        )
    if best_mm:
        vs_to = f" | `{best_mm['macro_f1_african_11'] - best_to['macro_f1_african_11']:+.4f}` vs Phase 2 Text-Only" if best_to else ""
        lines.append(
            f"- **Phase 2 Best African-11 Multimodal (`{best_mm['model_name']}`)**: **`{best_mm['macro_f1_african_11']:.4f}`** "
            f"(`{best_mm['macro_f1_african_11'] - r1_mm:+.4f}` vs Run 1 Multimodal{vs_to} | African McNemar `p={best_mm['mcnemar_p_value']:.2e}` `{best_mm['gate_status']}`)"
        )
    lines.append("")

    # Table 1: Multimodal Champions
    lines.append("## 1. Multimodal African-11 Champions & Ensembles")
    lines.append("| Rank | Model | Family | African-11 F1 | North (1) | West (3) | East (3) | South (4) | Acc Real | Acc Decoy | McNemar (b/c) | McNemar p | Gate | Time (s) |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|")
    for idx, m in enumerate(mm_runs, start=1):
        p_s = f"{m['mcnemar_p_value']:.2e}" if m["mcnemar_p_value"] < 1e-3 else f"{m['mcnemar_p_value']:.4f}"
        lines.append(
            f"| {idx} | `{m['model_name']}` | {m['family']} | **{m['macro_f1_african_11']:.4f}** | "
            f"{m['north_africa_f1']:.4f} | {m['west_africa_f1']:.4f} | {m['east_africa_f1']:.4f} | {m['south_africa_f1']:.4f} | "
            f"{m['acc_real']:.4f} | {m['acc_decoy']:.4f} | {m['mcnemar_b_real_wins']}/{m['mcnemar_c_decoy_wins']} | `{p_s}` | **{m['gate_status']}** | {m['train_time_sec']:.0f} |"
        )
    if not mm_runs:
        lines.append("| - | *(pending)* | - | - | - | - | - | - | - | - | - | - | - | - |")
    lines.append("")

    # Table 2: Text-Only Champions
    lines.append("## 2. Text-Only African-11 Champions & Ensembles")
    lines.append("| Rank | Model | Family | African-11 F1 | North (1) | West (3) | East (3) | South (4) | Val Acc | Decoy Agree | Gate | Time (s) |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|")
    for idx, m in enumerate(to_runs, start=1):
        lines.append(
            f"| {idx} | `{m['model_name']}` | {m['family']} | **{m['macro_f1_african_11']:.4f}** | "
            f"{m['north_africa_f1']:.4f} | {m['west_africa_f1']:.4f} | {m['east_africa_f1']:.4f} | {m['south_africa_f1']:.4f} | "
            f"{m['acc_real']:.4f} | {100.0*m['decoy_agreement']:.2f}% | **{m['gate_status']}** | {m['train_time_sec']:.0f} |"
        )
    if not to_runs:
        lines.append("| - | *(pending)* | - | - | - | - | - | - | - | - | - | - |")
    lines.append("")

    # Table 3: Detailed Per-Region & Per-Language Before (Run 1) vs After (Run 2) Comparison
    lines.append("## 3. Per-Region & Per-Language Before (`st1_benchmark`) vs After (`st1_african_11`)")
    lines.append("| Region | Language | Run 1 Text-Only | Phase 2 Text-Only | Text Gain | Run 1 Multimodal | Phase 2 Multimodal | MM Gain |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")

    r1_to_lang = refs.get("text_only", {}).get("ensemble_per_lang", {})
    r1_mm_lang = refs.get("multimodal", {}).get("ensemble_per_lang", {})

    for reg in REGION_NAMES:
        reg_langs = AFRICAN_REGIONS[reg]
        for lang in reg_langs:
            v1_t = r1_to_lang.get(lang, 0.0)
            v2_t = best_to["per_language_f1"].get(lang, 0.0) if best_to else 0.0
            dt = (v2_t - v1_t) if best_to else 0.0

            v1_m = r1_mm_lang.get(lang, 0.0)
            v2_m = best_mm["per_language_f1"].get(lang, 0.0) if best_mm else 0.0
            dm = (v2_m - v1_m) if best_mm else 0.0

            t_str = f"**{v2_t:.4f}**" if best_to else "-"
            dt_str = f"`{dt:+.4f}`" if best_to else "-"
            m_str = f"**{v2_m:.4f}**" if best_mm else "-"
            dm_str = f"`{dm:+.4f}`" if best_mm else "-"
            lines.append(f"| {reg} | `{lang}` | {v1_t:.4f} | {t_str} | {dt_str} | {v1_m:.4f} | {m_str} | {dm_str} |")

        if len(reg_langs) > 1:
            r1_tr = float(np.mean([r1_to_lang.get(l, 0.0) for l in reg_langs]))
            r2_tr = best_to["regional_f1"][reg] if best_to else 0.0
            r1_mr = float(np.mean([r1_mm_lang.get(l, 0.0) for l in reg_langs]))
            r2_mr = best_mm["regional_f1"][reg] if best_mm else 0.0
            lines.append(
                f"| **{reg} Mean ({len(reg_langs)})** | *Regional Avg* | *{r1_tr:.4f}* | "
                f"*{(f'{r2_tr:.4f}' if best_to else '-')}* | *{(f'`{r2_tr - r1_tr:+.4f}`' if best_to else '-')}* | "
                f"*{r1_mr:.4f}* | *{(f'{r2_mr:.4f}' if best_mm else '-')}* | *{(f'`{r2_mr - r1_mr:+.4f}`' if best_mm else '-')}* |"
            )

    r2_to_mean = best_to["macro_f1_african_11"] if best_to else 0.0
    r2_mm_mean = best_mm["macro_f1_african_11"] if best_mm else 0.0
    lines.append(
        f"| **ALL AFRICA (11)** | **Macro-F1 (11)** | **{r1_to:.4f}** | "
        f"**{(f'{r2_to_mean:.4f}' if best_to else '-')}** | **{(f'`{r2_to_mean - r1_to:+.4f}`' if best_to else '-')}** | "
        f"**{r1_mm:.4f}** | **{(f'{r2_mm_mean:.4f}' if best_mm else '-')}** | **{(f'`{r2_mm_mean - r1_mm:+.4f}`' if best_mm else '-')}** |"
    )
    lines.append("")

    LEADERBOARD_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="Rebuild leaderboard_african11.{csv,json,md}")
    args = parser.parse_args()
    if args.rebuild:
        update_african_leaderboard()
        print(f"Rebuilt {LEADERBOARD_MD}")


if __name__ == "__main__":
    main()
