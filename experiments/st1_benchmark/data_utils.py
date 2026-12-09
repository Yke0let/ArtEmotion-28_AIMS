"""Dataset loading, strict 8-emotion filtering, auxiliary task encoding, and deterministic decoy generation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    ALL_LANGUAGES,
    ANNOTATIONS_CSV,
    CACHE_DIR,
    DEV_TEST_CSV,
    EMOTIONS,
    EMOTION_TO_ID,
    LANG_TO_ID,
    POSITIVE_EMOTIONS,
    SEED,
)

LANG_NORMALIZE = {
    "arabic": "Arabic",
    "chinese": "Chinese",
    "english": "English",
}


def set_global_seed(seed: int = SEED) -> None:
    import random
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _normalize_split_col(df: pd.DataFrame) -> pd.DataFrame:
    if "split" not in df.columns and "data_split" in df.columns:
        df["split"] = df["data_split"]
    df["split"] = df["split"].astype(str).str.strip()
    df["data_split"] = df["split"]
    return df


def load_unlabeled_train_corpus(csv_path: Path = ANNOTATIONS_CSV) -> pd.DataFrame:
    """Load ALL training split rows WITHOUT using emotion labels (for Continual Pretraining: LAPT/DAPT/TAPT).

    Strictly filters to split == 'train' so zero validation paintings/captions leak into CPT.
    """
    df = pd.read_csv(csv_path)
    df = _normalize_split_col(df)
    df["language"] = df["language"].astype(str).str.strip().replace(LANG_NORMALIZE)
    df["caption"] = df["caption"].astype(str)
    df["art_style"] = df["art_style"].astype(str).str.strip()
    df["genre"] = df["genre"].astype(str).str.strip()
    df["painting"] = df["painting"].astype(str).str.strip()
    df["image_name"] = df["image_name"].astype(str).str.strip()
    train_raw = df[df["split"] == "train"].reset_index(drop=True)
    return train_raw


def load_st1_data(csv_path: Path = ANNOTATIONS_CSV) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load train and val splits strictly filtered to the 8 official ST1 emotions.

    Auxiliary encoders (art_style, genre) are fit strictly on train split only.
    Returns (train_df, val_df, metadata).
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
    df["lang_id"] = df["language"].map(LANG_TO_ID).astype(np.int64)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    # Fit auxiliary categorical mappings strictly on train_df
    art_styles = sorted(train_df["art_style"].unique().tolist())
    genres = sorted(train_df["genre"].unique().tolist())
    style_to_id = {s: i for i, s in enumerate(art_styles)}
    genre_to_id = {g: i for i, g in enumerate(genres)}

    train_df["art_style_label"] = train_df["art_style"].map(style_to_id).fillna(0).astype(np.int64)
    val_df["art_style_label"] = val_df["art_style"].map(style_to_id).fillna(0).astype(np.int64)

    train_df["genre_label"] = train_df["genre"].map(genre_to_id).fillna(0).astype(np.int64)
    val_df["genre_label"] = val_df["genre"].map(genre_to_id).fillna(0).astype(np.int64)

    train_df["row_id"] = np.arange(len(train_df), dtype=np.int64)
    val_df["row_id"] = np.arange(len(val_df), dtype=np.int64)

    # Compute per-class counts on train for Class-Balanced Focal Loss
    class_counts = np.bincount(train_df["label"].to_numpy(), minlength=len(EMOTIONS))

    # Build deterministic Synthetic Validation Decoys (cached on disk for 100% consistency across all runs)
    val_df = attach_synthetic_val_decoys(val_df)

    meta = {
        "num_emotions": len(EMOTIONS),
        "num_languages": len(ALL_LANGUAGES),
        "num_art_styles": len(art_styles),
        "num_genres": len(genres),
        "style_to_id": style_to_id,
        "genre_to_id": genre_to_id,
        "train_class_counts": class_counts.tolist(),
    }
    return train_df, val_df, meta


def attach_synthetic_val_decoys(val_df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Construct a deterministic Synthetic Validation Decoy mirror for val_df.

    For each row (I_i, T_i, y_i) in val_df, assigns decoy_image_name and decoy_painting
    chosen from another painting in val whose majority emotion differs from y_i (preferring
    opposite sentiment valence when available).
    """
    cache_path = CACHE_DIR / "val_synthetic_decoys.json"
    val_df = val_df.copy()

    # Compute majority emotion and sentiment per validation painting
    painting_info: dict[str, dict[str, Any]] = {}
    for painting, grp in val_df.groupby("painting"):
        counts = np.bincount(grp["label"].to_numpy(), minlength=len(EMOTIONS))
        maj_label = int(np.argmax(counts))
        maj_sent = int(EMOTIONS[maj_label] in POSITIVE_EMOTIONS)
        img_name = grp["image_name"].iloc[0]
        painting_info[painting] = {
            "image_name": img_name,
            "maj_label": maj_label,
            "maj_sent": maj_sent,
        }

    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached["decoy_image_name"]) == len(val_df):
            val_df["decoy_image_name"] = cached["decoy_image_name"]
            val_df["decoy_painting"] = cached["decoy_painting"]
            val_df["decoy_maj_label"] = cached["decoy_maj_label"]
            return val_df

    rng = np.random.default_rng(seed)
    all_paintings = sorted(painting_info.keys())

    decoy_images: list[str] = []
    decoy_paintings: list[str] = []
    decoy_maj_labels: list[int] = []

    for row in val_df.itertuples(index=False):
        cur_p = row.painting
        cur_y = int(row.label)
        cur_sent = int(row.sentiment_label)

        # Prefer paintings with different painting AND opposite valence & different majority emotion
        opp_candidates = [
            p for p in all_paintings
            if p != cur_p
            and painting_info[p]["maj_label"] != cur_y
            and painting_info[p]["maj_sent"] != cur_sent
        ]
        if not opp_candidates:
            opp_candidates = [
                p for p in all_paintings
                if p != cur_p and painting_info[p]["maj_label"] != cur_y
            ]
        if not opp_candidates:
            opp_candidates = [p for p in all_paintings if p != cur_p]

        chosen_p = opp_candidates[int(rng.integers(0, len(opp_candidates)))]
        decoy_paintings.append(chosen_p)
        decoy_images.append(painting_info[chosen_p]["image_name"])
        decoy_maj_labels.append(int(painting_info[chosen_p]["maj_label"]))

    payload = {
        "decoy_painting": decoy_paintings,
        "decoy_image_name": decoy_images,
        "decoy_maj_label": decoy_maj_labels,
    }
    cache_path.write_text(json.dumps(payload), encoding="utf-8")

    val_df["decoy_painting"] = decoy_paintings
    val_df["decoy_image_name"] = decoy_images
    val_df["decoy_maj_label"] = decoy_maj_labels
    return val_df


def load_test_data(test_csv_path: Path = DEV_TEST_CSV) -> pd.DataFrame:
    """Load official ST1 phase input CSV (id, language, image, caption)."""
    df = pd.read_csv(test_csv_path)
    df["id"] = df["id"].astype(str).str.strip()
    df["language"] = df["language"].astype(str).str.strip().replace(LANG_NORMALIZE)
    df["image_name"] = df["image"].astype(str).str.strip()
    df["painting"] = df["image_name"].apply(lambda p: Path(p).stem)
    df["caption"] = df["caption"].astype(str)
    df["lang_id"] = df["language"].map(LANG_TO_ID).fillna(0).astype(np.int64)
    return df


def format_text_input(captions: list[str] | pd.Series, languages: list[str] | pd.Series, fmt: str = "lang_prefix") -> list[str]:
    """Format text input either as raw '{caption}' or 'Language: {language} | {caption}'."""
    if fmt == "caption_only":
        return [str(c) for c in captions]
    elif fmt == "lang_prefix":
        return [f"Language: {l} | {c}" for l, c in zip(languages, captions)]
    elif fmt == "seq2seq":
        return [f"classify emotion [{l}]: {c}" for l, c in zip(languages, captions)]
    else:
        raise ValueError(f"Unknown text format: {fmt}")
