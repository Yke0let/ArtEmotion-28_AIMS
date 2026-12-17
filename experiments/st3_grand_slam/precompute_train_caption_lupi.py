#!/usr/bin/env python3
"""Precompute Strictly Train-Only (split == 'train') Multilingual Human Caption Representations
across all 4x NVIDIA L40S GPUs (~20s) for Fold-Pure Neural LUPI & Cross-Modal Image->Caption Cultural Alignment:
  - Encodes ONLY split == 'train' (1,572 paintings, ~38,500 (painting, language) cells, 0 rows of val!)
  - Backbones:
      1) google/siglip2-base-patch16-224 (768D joint multilingual vision-language space!)
      2) Davlan/afro-xlmr-large (1024D 28-language African/Asian/European semantic space!)
  - Saved per (train_image_id, lang_id) cell in float16 so every 5-fold CV split uses ONLY `tri` cells
    and evaluates `vai` and `dev_test` 100% Image-Only!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_TOKEN"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_st3_grand_slam as base_st3

warnings.filterwarnings("ignore")

ROOT = base_st3.ROOT
CACHE_DIR = base_st3.CACHE_DIR
OUT_LUPI = CACHE_DIR / "pure_train_caption_lupi_v1.npz"
EMO9_LIST = list(base_st3.EMOTIONS_8) + ["something else"]


def encode_caption_shard(
    texts_shard: list[str], device: str
) -> tuple[np.ndarray, np.ndarray]:
    t0 = time.time()
    dev = torch.device(device)
    n = len(texts_shard)

    # 1. SigLIP-2 Multilingual Text Encoder (768D, joint vision-language space!)
    s2_id = "google/siglip2-base-patch16-224"
    s2_proc = AutoProcessor.from_pretrained(s2_id, local_files_only=True)
    s2_mod = AutoModel.from_pretrained(s2_id, torch_dtype=torch.bfloat16, local_files_only=True).to(dev).eval()
    emb_s2 = np.zeros((n, 768), dtype=np.float16)
    bs = 256
    for s in range(0, n, bs):
        e = min(n, s + bs)
        inp = s2_proc(text=texts_shard[s:e], return_tensors="pt", padding="max_length", truncation=True, max_length=64).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tout = s2_mod.get_text_features(**inp)
            if not isinstance(tout, torch.Tensor):
                tout = tout.pooler_output
            emb_s2[s:e] = F.normalize(tout.float(), dim=-1).cpu().numpy().astype(np.float16)
    del s2_mod
    torch.cuda.empty_cache()

    # 2. Pure Davlan/afro-xlmr-large (1024D, 28-language deep representation!)
    ax_id = "Davlan/afro-xlmr-large"
    ax_tok = AutoTokenizer.from_pretrained(ax_id, local_files_only=True)
    ax_mod = AutoModel.from_pretrained(ax_id, torch_dtype=torch.bfloat16, local_files_only=True).to(dev).eval()
    emb_ax = np.zeros((n, 1024), dtype=np.float16)
    for s in range(0, n, bs):
        e = min(n, s + bs)
        inp = ax_tok(texts_shard[s:e], return_tensors="pt", padding=True, truncation=True, max_length=96).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hs = ax_mod(**inp).last_hidden_state.float()
            ms = inp["attention_mask"].float().unsqueeze(-1)
            pooled = (hs * ms).sum(1) / ms.sum(1).clamp(min=1.0)
            emb_ax[s:e] = F.normalize(pooled, dim=-1).cpu().numpy().astype(np.float16)
    del ax_mod
    torch.cuda.empty_cache()

    print(f"[{device}] Encoded {n} train caption cells with SigLIP-2 + AfroXLMR-Large in {time.time() - t0:.1f}s", flush=True)
    return emb_s2, emb_ax


def main():
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "annotations" / "artelingo28_train_val.csv")
    for c in ("language", "image_name", "painting", "emotion", "split"):
        df[c] = df[c].astype(str).str.strip()
    df["language"] = df["language"].replace(base_st3.LANG_FIX)
    df["emotion"] = df["emotion"].str.lower()
    dev_test = pd.read_csv(ROOT / "phase_inputs" / "dev" / "st3_test.csv")
    for c in ("language", "image", "painting"):
        dev_test[c] = dev_test[c].astype(str).str.strip()
    dev_test["language"] = dev_test["language"].replace(base_st3.LANG_FIX)

    all_images = sorted(set(df["image_name"]) | set(dev_test["image"]))
    train_df = df[df["split"] == "train"].copy()
    assert set(train_df["split"].unique()) == {"train"}, "CRITICAL: STRICTLY split == 'train' ONLY!"
    languages = sorted(set(train_df["language"]) | set(dev_test["language"]))
    img2id = {im: i for i, im in enumerate(all_images)}
    lang2id = {l: i for i, l in enumerate(languages)}
    emo9_map = {e: i for i, e in enumerate(EMO9_LIST)}

    # Aggregate captions & 9-class emotion counts per (image_name, language) strictly on train_df!
    train_df["caption_clean"] = train_df["caption"].fillna("").astype(str).str.strip()
    grp = train_df.groupby(["image_name", "language"], sort=True)
    cell_keys = list(grp.groups.keys())
    n_cells = len(cell_keys)
    print(f"[Train LUPI] Aggregating {len(train_df)} train rows into {n_cells} (painting, language) cells (0 val rows!)...", flush=True)

    cell_img = np.zeros(n_cells, dtype=np.int32)
    cell_lang = np.zeros(n_cells, dtype=np.int32)
    cell_emo9 = np.zeros((n_cells, 9), dtype=np.float32)
    cell_texts: list[str] = []

    cap_agg = grp["caption_clean"].apply(lambda s: " | ".join(x for x in s if x))
    emo_cnts = train_df.groupby(["image_name", "language", "emotion"]).size()

    for idx_c, (im, lg) in enumerate(cell_keys):
        cell_img[idx_c] = img2id[im]
        cell_lang[idx_c] = lang2id[lg]
        txt = cap_agg.loc[(im, lg)]
        cell_texts.append(f"[{lg}] {txt}" if txt else f"[{lg}] artwork")

    for (im, lg, em), cnt in emo_cnts.items():
        # Map 'other' if present to 'something else'
        em_k = em if em in emo9_map else "something else"
        # binary search or dict lookup
    key2idx = {k: i for i, k in enumerate(cell_keys)}
    for (im, lg, em), cnt in emo_cnts.items():
        em_k = em if em in emo9_map else "something else"
        cell_emo9[key2idx[(im, lg)], emo9_map[em_k]] += float(cnt)

    cuts = [0, n_cells // 4, n_cells // 2, (3 * n_cells) // 4, n_cells]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as ex:
        futs = [
            ex.submit(encode_caption_shard, cell_texts[cuts[g]:cuts[g + 1]], f"cuda:{g}")
            for g in range(4)
        ]
        res = [f.result() for f in futs]

    emb_s2 = np.concatenate([r[0] for r in res], axis=0)
    emb_ax = np.concatenate([r[1] for r in res], axis=0)

    np.savez_compressed(
        OUT_LUPI,
        images=np.array(all_images),
        languages=np.array(languages),
        cell_img=cell_img,
        cell_lang=cell_lang,
        cell_emo9=cell_emo9,
        cell_siglip2=emb_s2,
        cell_afroxlmr=emb_ax,
    )
    print(f"[Done] Saved {OUT_LUPI} ({OUT_LUPI.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
