"""Central configuration & dataset loaders for Phase 2: Dedicated African-11 Languages Experiment (`experiments/st1_african_11/`).

Standalone experiment directory (never modifies `experiments/st1_benchmark/` or `baselines/st1/`).
Focuses specifically on the 11 African languages structured across 4 macro-regions:
- North Africa (1) : Darija
- West Africa  (3) : Hausa, Igbo, Yoruba
- East Africa  (3) : Swahili, Kinyarwanda, Emakhuwa
- South Africa (4) : IsiZulu, IsiXhosa, Setswana, IsiNdebele
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

AFRICAN_EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = AFRICAN_EXP_DIR.parent.parent
BENCHMARK_V1_DIR = AFRICAN_EXP_DIR.parent / "st1_benchmark"

PYTHON_BIN = str(BENCHMARK_V1_DIR / ".venv" / "bin" / "python")

ANNOTATIONS_CSV = REPO_ROOT / "annotations" / "artelingo28_train_val.csv"
IMAGES_DIR = REPO_ROOT / "images"
DEV_TEST_CSV = REPO_ROOT / "phase_inputs" / "dev" / "st1_test.csv"

CACHE_DIR = AFRICAN_EXP_DIR / "cache"
CHECKPOINTS_DIR = AFRICAN_EXP_DIR / "checkpoints"
PREDS_DIR = AFRICAN_EXP_DIR / "predictions"
LOGS_DIR = AFRICAN_EXP_DIR / "logs"
SUBMISSIONS_DIR = AFRICAN_EXP_DIR / "submissions"

LEADERBOARD_CSV = AFRICAN_EXP_DIR / "leaderboard_african11.csv"
LEADERBOARD_JSON = AFRICAN_EXP_DIR / "leaderboard_african11.json"
LEADERBOARD_MD = AFRICAN_EXP_DIR / "leaderboard_african11.md"

for _d in (CACHE_DIR, CHECKPOINTS_DIR, PREDS_DIR, LOGS_DIR, SUBMISSIONS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Strict official 8 emotions (excluding 'something else' and 'other')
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
POSITIVE_EMOTIONS: set[str] = {"amusement", "awe", "contentment", "excitement"}
NEGATIVE_EMOTIONS: set[str] = {"anger", "disgust", "fear", "sadness"}

# 4 African Macro-Regions & 11 Official African Languages
AFRICAN_REGIONS: dict[str, list[str]] = {
    "North Africa": ["Darija"],
    "West Africa": ["Hausa", "Igbo", "Yoruba"],
    "East Africa": ["Swahili", "Kinyarwanda", "Emakhuwa"],
    "South Africa": ["IsiZulu", "IsiXhosa", "Setswana", "IsiNdebele"],
}

REGION_NAMES: list[str] = ["North Africa", "West Africa", "East Africa", "South Africa"]
REGION_TO_ID: dict[str, int] = {r: i for i, r in enumerate(REGION_NAMES)}
ID_TO_REGION: dict[int, str] = {i: r for i, r in enumerate(REGION_NAMES)}

AFRICAN_LANGUAGES: list[str] = [
    lang for reg in REGION_NAMES for lang in AFRICAN_REGIONS[reg]
]
AFRICAN_SET: set[str] = set(AFRICAN_LANGUAGES)

LANG_TO_REGION: dict[str, str] = {
    lang: reg for reg, langs in AFRICAN_REGIONS.items() for lang in langs
}

AFRICAN_LANG_TO_ID: dict[str, int] = {l: i for i, l in enumerate(AFRICAN_LANGUAGES)}

ASIAN_LANGUAGES: list[str] = [
    "Arabic", "Burmese", "Chinese", "Hindi", "Indonesian", "Kazakh",
    "Korean", "Kyrgyz", "Malay", "Tagalog", "Tamil", "Thai",
    "Turkish", "Urdu", "Uzbek", "Vietnamese",
]
ENGLISH_LANGUAGES: list[str] = ["English"]
ALL_LANGUAGES: list[str] = sorted(AFRICAN_LANGUAGES + ASIAN_LANGUAGES + ENGLISH_LANGUAGES)
GLOBAL_LANG_TO_ID: dict[str, int] = {l: i for i, l in enumerate(ALL_LANGUAGES)}

LANG_NORMALIZE: dict[str, str] = {
    "arabic": "Arabic",
    "chinese": "Chinese",
    "english": "English",
}

# Hardware settings
CPU_COUNT: int = os.cpu_count() or 16
DEFAULT_NUM_WORKERS: int = min(12, CPU_COUNT)
DEFAULT_MAX_LENGTH: int = 96
SEED: int = 42


def configure_torch_hpc() -> None:
    import torch

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def set_global_seed(seed: int = SEED) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_african_caption(language: str, caption: str, explicit_region: bool = True) -> str:
    """Format caption with explicit language & African macro-region tag: `[{language} | {region}] {caption}`."""
    region = LANG_TO_REGION.get(language, "Global")
    if explicit_region:
        return f"[{language} | {region}] {caption}"
    return f"Language: {language} | {caption}"


def format_african_series(languages: pd.Series, captions: pd.Series, explicit_region: bool = True) -> list[str]:
    if explicit_region:
        return [f"[{l} | {LANG_TO_REGION.get(str(l), 'Global')}] {c}" for l, c in zip(languages, captions)]
    return [f"Language: {l} | {c}" for l, c in zip(languages, captions)]


def _normalize_split_col(df: pd.DataFrame) -> pd.DataFrame:
    if "split" not in df.columns and "data_split" in df.columns:
        df["split"] = df["data_split"]
    df["split"] = df["split"].astype(str).str.strip()
    df["data_split"] = df["split"]
    return df


def load_unlabeled_train_corpus(csv_path: Path = ANNOTATIONS_CSV) -> pd.DataFrame:
    """Load strictly `split == 'train'` rows WITHOUT emotion labels (zero validation leakage for CPT)."""
    df = pd.read_csv(csv_path)
    df = _normalize_split_col(df)
    df["language"] = df["language"].astype(str).str.strip().replace(LANG_NORMALIZE)
    df["caption"] = df["caption"].astype(str)
    df["art_style"] = df["art_style"].astype(str).str.strip()
    df["genre"] = df["genre"].astype(str).str.strip()
    df["painting"] = df["painting"].astype(str).str.strip()
    df["image_name"] = df["image_name"].astype(str).str.strip()
    df["region"] = df["language"].map(lambda l: LANG_TO_REGION.get(l, "Non-African"))
    return df[df["split"] == "train"].reset_index(drop=True)


def attach_synthetic_val_decoys(val_df: pd.DataFrame) -> pd.DataFrame:
    """Attach deterministic Synthetic Validation Decoys consistent with Run 1 (`st1_benchmark`) for exact apples-to-apples McNemar testing."""
    local_cache = CACHE_DIR / "val_synthetic_decoys.json"
    v1_cache = BENCHMARK_V1_DIR / "cache" / "val_synthetic_decoys.json"

    if not local_cache.is_file() and v1_cache.is_file():
        local_cache.write_text(v1_cache.read_text(encoding="utf-8"), encoding="utf-8")

    if local_cache.is_file():
        payload = json.loads(local_cache.read_text(encoding="utf-8"))
        if len(payload["decoy_painting"]) == len(val_df):
            out = val_df.copy()
            out["decoy_painting"] = payload["decoy_painting"]
            out["decoy_image_name"] = payload["decoy_image_name"]
            if "decoy_maj_label" in payload:
                out["decoy_maj_label"] = payload["decoy_maj_label"]
            return out

    # Fallback deterministic construction if run completely fresh without Run 1 cache
    rng = np.random.default_rng(SEED)
    paint_grp = val_df.groupby("painting")
    paintings = sorted(paint_grp.groups.keys())
    p_to_img: dict[str, str] = {}
    p_to_maj: dict[str, str] = {}
    for p in paintings:
        sub = paint_grp.get_group(p)
        p_to_img[p] = str(sub["image_name"].iloc[0])
        p_to_maj[p] = str(sub["emotion"].value_counts().index[0])

    decoy_p, decoy_img, decoy_emo = [], [], []
    for row in val_df.itertuples(index=False):
        real_p = str(row.painting)
        real_e = str(row.emotion)
        real_pos = real_e in POSITIVE_EMOTIONS
        opp = [p for p in paintings if p != real_p and (p_to_maj[p] in POSITIVE_EMOTIONS) != real_pos]
        if not opp:
            opp = [p for p in paintings if p != real_p and p_to_maj[p] != real_e]
        chosen = str(rng.choice(opp))
        decoy_p.append(chosen)
        decoy_img.append(p_to_img[chosen])
        decoy_emo.append(p_to_maj[chosen])

    payload = {"decoy_painting": decoy_p, "decoy_image_name": decoy_img, "decoy_emotion": decoy_emo}
    local_cache.write_text(json.dumps(payload), encoding="utf-8")
    out = val_df.copy()
    out["decoy_painting"] = decoy_p
    out["decoy_image_name"] = decoy_img
    out["decoy_emotion"] = decoy_emo
    return out


def load_st1_african_and_global_splits(
    csv_path: Path = ANNOTATIONS_CSV,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load strict 8-emotion filtered splits:
    Returns (train_global_df, train_african_df, val_global_df, val_african_df, metadata).
    """
    df = pd.read_csv(csv_path)
    df = _normalize_split_col(df)
    df["emotion"] = df["emotion"].astype(str).str.strip().str.lower()
    df = df[df["emotion"].isin(EMOTION_TO_ID)].copy()

    df["language"] = df["language"].astype(str).str.strip().replace(LANG_NORMALIZE)
    df["caption"] = df["caption"].astype(str)
    df["art_style"] = df["art_style"].astype(str).str.strip()
    df["genre"] = df["genre"].astype(str).str.strip()
    df["painting"] = df["painting"].astype(str).str.strip()
    df["image_name"] = df["image_name"].astype(str).str.strip()

    df["label"] = df["emotion"].map(EMOTION_TO_ID).astype(np.int64)
    df["sentiment_label"] = df["emotion"].isin(POSITIVE_EMOTIONS).astype(np.int64)
    df["global_lang_id"] = df["language"].map(GLOBAL_LANG_TO_ID).astype(np.int64)
    df["region"] = df["language"].map(lambda l: LANG_TO_REGION.get(l, "Non-African"))
    df["region_id"] = df["region"].map(lambda r: REGION_TO_ID.get(r, 4)).astype(np.int64)  # 0..3 African, 4 Non-African
    df["african_lang_id"] = df["language"].map(lambda l: AFRICAN_LANG_TO_ID.get(l, 11)).astype(np.int64)  # 0..10 African, 11 Non-African

    train_global = df[df["split"] == "train"].reset_index(drop=True)
    val_global = df[df["split"] == "val"].reset_index(drop=True)

    # Fit auxiliary categorical mappings strictly on train_global
    art_styles = sorted(train_global["art_style"].unique().tolist())
    genres = sorted(train_global["genre"].unique().tolist())
    style_to_id = {s: i for i, s in enumerate(art_styles)}
    genre_to_id = {g: i for i, g in enumerate(genres)}

    train_global["art_style_label"] = train_global["art_style"].map(style_to_id).fillna(0).astype(np.int64)
    val_global["art_style_label"] = val_global["art_style"].map(style_to_id).fillna(0).astype(np.int64)
    train_global["genre_label"] = train_global["genre"].map(genre_to_id).fillna(0).astype(np.int64)
    val_global["genre_label"] = val_global["genre"].map(genre_to_id).fillna(0).astype(np.int64)

    val_global = attach_synthetic_val_decoys(val_global)
    val_global["global_val_idx"] = np.arange(len(val_global), dtype=np.int64)

    train_african = train_global[train_global["language"].isin(AFRICAN_SET)].reset_index(drop=True)
    val_african = val_global[val_global["language"].isin(AFRICAN_SET)].reset_index(drop=True)

    # Per-language class counts matrix [11, 8] for Per-Language African Class-Balanced Focal Loss
    per_lang_counts = np.zeros((len(AFRICAN_LANGUAGES), len(EMOTIONS)), dtype=np.int64)
    for lid, lang in enumerate(AFRICAN_LANGUAGES):
        sub_lbls = train_african[train_african["language"] == lang]["label"].to_numpy()
        per_lang_counts[lid] = np.bincount(sub_lbls, minlength=len(EMOTIONS))

    meta = {
        "num_emotions": len(EMOTIONS),
        "num_art_styles": len(art_styles),
        "num_genres": len(genres),
        "per_african_lang_class_counts": per_lang_counts.tolist(),
        "african_class_counts": np.bincount(train_african["label"].to_numpy(), minlength=len(EMOTIONS)).tolist(),
    }
    return train_global, train_african, val_global, val_african, meta


def load_test_data(csv_path: Path = DEV_TEST_CSV) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["id"] = df["id"].astype(str).str.strip()
    df["language"] = df["language"].astype(str).str.strip().replace(LANG_NORMALIZE)
    df["caption"] = df["caption"].astype(str)
    if "image_name" not in df.columns and "image" in df.columns:
        df["image_name"] = df["image"].astype(str).str.strip()
    else:
        df["image_name"] = df["image_name"].astype(str).str.strip()
    if "painting" not in df.columns:
        df["painting"] = df["image_name"].apply(lambda p: Path(p).stem)
    else:
        df["painting"] = df["painting"].astype(str).str.strip()
    df["global_lang_id"] = df["language"].map(lambda l: GLOBAL_LANG_TO_ID.get(l, GLOBAL_LANG_TO_ID["English"])).astype(np.int64)
    df["region"] = df["language"].map(lambda l: LANG_TO_REGION.get(l, "Non-African"))
    df["region_id"] = df["region"].map(lambda r: REGION_TO_ID.get(r, 4)).astype(np.int64)
    df["african_lang_id"] = df["language"].map(lambda l: AFRICAN_LANG_TO_ID.get(l, 11)).astype(np.int64)
    df["is_african"] = df["language"].isin(AFRICAN_SET)
    df["test_row_idx"] = np.arange(len(df), dtype=np.int64)
    return df


def build_rebalanced_language_weights(languages: pd.Series, power: float = 0.55) -> np.ndarray:
    """Compute per-sample inverse-power language sampling weights so low-resource African languages
    (Emakhuwa, IsiXhosa, IsiNdebele) receive balanced gradient updates without starving larger languages."""
    counts = languages.value_counts().to_dict()
    mean_c = float(np.mean(list(counts.values())))
    w = np.array([(mean_c / max(1.0, float(counts[l]))) ** power for l in languages], dtype=np.float64)
    return w / np.mean(w)
