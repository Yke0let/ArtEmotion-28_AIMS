"""Central configuration for SemEval-2027 Task 12 (ArtEmotion-28) — Subtask 1 Benchmark."""
from __future__ import annotations

import os
from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARK_DIR.parent.parent

ANNOTATIONS_CSV = REPO_ROOT / "annotations" / "artelingo28_train_val.csv"
IMAGES_DIR = REPO_ROOT / "images"
DEV_TEST_CSV = REPO_ROOT / "phase_inputs" / "dev" / "st1_test.csv"

CACHE_DIR = BENCHMARK_DIR / "cache"
CHECKPOINTS_DIR = BENCHMARK_DIR / "checkpoints"
PREDS_DIR = BENCHMARK_DIR / "predictions"
LOGS_DIR = BENCHMARK_DIR / "logs"
SUBMISSIONS_DIR = BENCHMARK_DIR / "submissions"

LEADERBOARD_CSV = BENCHMARK_DIR / "leaderboard.csv"
LEADERBOARD_MD = BENCHMARK_DIR / "leaderboard.md"

for _d in (CACHE_DIR, CHECKPOINTS_DIR, PREDS_DIR, LOGS_DIR, SUBMISSIONS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Strict official 8 emotions (alphabetical order matching baselines/st1/finetune_st1.py)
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
EXCLUDED_EMOTIONS: set[str] = {"something else", "other"}

# 28 Official Languages grouped by macro-region (11 African + 16 Asian + 1 English = 28)
AFRICAN_LANGUAGES: list[str] = [
    "Darija",
    "Emakhuwa",
    "Hausa",
    "Igbo",
    "IsiNdebele",
    "IsiXhosa",
    "IsiZulu",
    "Kinyarwanda",
    "Setswana",
    "Swahili",
    "Yoruba",
]

ASIAN_LANGUAGES: list[str] = [
    "Arabic",
    "Burmese",
    "Chinese",
    "Hindi",
    "Indonesian",
    "Kazakh",
    "Korean",
    "Kyrgyz",
    "Malay",
    "Tagalog",
    "Tamil",
    "Thai",
    "Turkish",
    "Urdu",
    "Uzbek",
    "Vietnamese",
]

ENGLISH_LANGUAGES: list[str] = ["English"]

ALL_LANGUAGES: list[str] = sorted(AFRICAN_LANGUAGES + ASIAN_LANGUAGES + ENGLISH_LANGUAGES)
LANG_TO_ID: dict[str, int] = {lang: idx for idx, lang in enumerate(ALL_LANGUAGES)}
ID_TO_LANG: dict[int, str] = {idx: lang for idx, lang in enumerate(ALL_LANGUAGES)}

# Hardware & DataLoader settings
CPU_COUNT: int = os.cpu_count() or 16
DEFAULT_NUM_WORKERS: int = min(16, CPU_COUNT)
DEFAULT_MAX_LENGTH: int = 96
SEED: int = 42


def configure_torch_hpc() -> None:
    """Enable all CUDA/cuDNN/TF32 HPC accelerations on NVIDIA L40S GPUs."""
    import torch

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
