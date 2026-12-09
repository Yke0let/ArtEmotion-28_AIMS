"""Precompute once-for-all Visual Backbone Embeddings (CLS + Spatial Patch Grids) and 32-dim HSV/CIELAB Color Descriptors.

Uses 64-core CPU ProcessPoolExecutor for image decoding & color descriptors, and parallel multi-GPU
execution across ViT, SigLIP, and DINOv2 on the 1,658 unique paintings.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel, SiglipVisionModel

from config import (
    ANNOTATIONS_CSV,
    CACHE_DIR,
    CPU_COUNT,
    DEV_TEST_CSV,
    IMAGES_DIR,
    configure_torch_hpc,
)

VISUAL_BACKBONES: dict[str, str] = {
    "vit": "google/vit-base-patch16-224",
    "siglip": "google/siglip-base-patch16-224",
    "dinov2": "facebook/dinov2-base",
}


def _extract_single_color_descriptor(args: tuple[int, str, str]) -> tuple[int, np.ndarray]:
    """Worker function: extract exact 32-dim HSV + CIELAB chromato-aesthetic descriptor for one painting."""
    idx, rel_path, images_root = args
    full_path = os.path.join(images_root, rel_path)
    with Image.open(full_path) as pil_img:
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)

    # Downsample very large images purely for quantile speed while preserving full color distribution
    h_px, w_px = rgb.shape[:2]
    if max(h_px, w_px) > 512:
        scale = 512.0 / max(h_px, w_px)
        rgb = cv2.resize(rgb, (max(1, int(w_px * scale)), max(1, int(h_px * scale))), interpolation=cv2.INTER_AREA)

    rgb_f32 = rgb.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2HSV)  # H in [0, 360], S in [0, 1], V in [0, 1]
    lab = cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2Lab)  # L* in [0, 100], a* in [-127, 127], b* in [-127, 127]

    H = (hsv[:, :, 0] / 360.0).ravel()
    S = hsv[:, :, 1].ravel()
    V = hsv[:, :, 2].ravel()

    L_star = (lab[:, :, 0] / 100.0).ravel()
    a_star = (lab[:, :, 1] / 128.0).ravel()
    b_star = (lab[:, :, 2] / 128.0).ravel()

    q_levels = [0.10, 0.50, 0.90]

    def stats5(arr: np.ndarray) -> list[float]:
        q10, q50, q90 = np.quantile(arr, q_levels)
        return [float(np.mean(arr)), float(np.std(arr)), float(q10), float(q50), float(q90)]

    h_stats = stats5(H)          # 5 dims (0..4)
    s_stats = stats5(S)          # 5 dims (5..9)
    v_stats = stats5(V)          # 5 dims (10..14)
    l_q10, _, l_q90 = np.quantile(L_star, q_levels)
    l_stats = [float(np.mean(L_star)), float(l_q10), float(l_q90)]  # 3 dims (15..17)
    a_stats = stats5(a_star)     # 5 dims (18..22)
    b_stats = stats5(b_star)     # 5 dims (23..27)

    # RMS luminance contrast (std of perceptual lightness L*)
    rms_contrast = float(np.std(L_star))  # dim 28
    # Dark pixels (V < 0.2) & Bright pixels (V > 0.8)
    dark_ratio = float(np.mean(V < 0.20))    # dim 29
    bright_ratio = float(np.mean(V > 0.80))  # dim 30

    # Warm vs Cool color ratio among chromatic pixels (S > 0.15)
    chromatic = (S > 0.15)
    warm_mask = chromatic & ((H <= (1.0 / 6.0)) | (H >= (5.0 / 6.0)))
    cool_mask = chromatic & (H > (1.0 / 6.0)) & (H < (5.0 / 6.0))
    n_warm = float(np.sum(warm_mask))
    n_cool = float(np.sum(cool_mask))
    warm_cool_ratio = float((n_warm + 1.0) / (n_warm + n_cool + 2.0))  # dim 31

    feat = np.array(
        h_stats + s_stats + v_stats + l_stats + a_stats + b_stats
        + [rms_contrast, dark_ratio, bright_ratio, warm_cool_ratio],
        dtype=np.float32,
    )
    assert feat.shape == (32,), f"Expected 32-dim color vector, got {feat.shape}"
    return idx, feat


def discover_unique_paintings() -> tuple[list[str], set[str]]:
    """Return sorted list of all unique relative image_names across train/val and dev test, plus train-only set."""
    df_ann = pd.read_csv(ANNOTATIONS_CSV)
    split_col = "split" if "split" in df_ann.columns else "data_split"
    ann_imgs = set(df_ann["image_name"].astype(str).str.strip().unique())
    train_imgs = set(df_ann[df_ann[split_col].astype(str).str.strip() == "train"]["image_name"].astype(str).str.strip().unique())

    if DEV_TEST_CSV.is_file():
        df_test = pd.read_csv(DEV_TEST_CSV)
        test_imgs = set(df_test["image"].astype(str).str.strip().unique())
        ann_imgs |= test_imgs

    unique_image_names = sorted(ann_imgs)
    return unique_image_names, train_imgs


def precompute_color_features(unique_image_names: list[str], train_imgs: set[str], force: bool = False) -> Path:
    out_npy = CACHE_DIR / "color_features_32d.npy"
    out_raw_npy = CACHE_DIR / "color_features_32d_raw.npy"
    scaler_json = CACHE_DIR / "color_scaler.json"
    if out_npy.is_file() and not force:
        print(f"[Color 32D] Already cached at {out_npy}")
        return out_npy

    t0 = time.time()
    print(f"[Color 32D] Extracting HSV + CIELAB descriptors on {len(unique_image_names)} paintings across {CPU_COUNT} CPUs...")
    tasks = [(i, rel, str(IMAGES_DIR)) for i, rel in enumerate(unique_image_names)]
    raw_feats = np.zeros((len(unique_image_names), 32), dtype=np.float32)

    with concurrent.futures.ProcessPoolExecutor(max_workers=CPU_COUNT) as pool:
        for idx, vec in pool.map(_extract_single_color_descriptor, tasks, chunksize=32):
            raw_feats[idx] = vec

    # Fit StandardScaler STRICTLY on train split paintings only
    train_mask = np.array([name in train_imgs for name in unique_image_names], dtype=bool)
    scaler = StandardScaler()
    scaler.fit(raw_feats[train_mask])
    norm_feats = scaler.transform(raw_feats).astype(np.float32)

    np.save(out_raw_npy, raw_feats)
    np.save(out_npy, norm_feats)
    scaler_json.write_text(
        json.dumps({"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "n_train_paintings": int(train_mask.sum())}, indent=2),
        encoding="utf-8",
    )
    print(f"[Color 32D] Done in {time.time() - t0:.1f}s -> {out_npy} {norm_feats.shape}")
    return out_npy


def _decode_pil_batch(paths: list[str]) -> list[Image.Image]:
    imgs: list[Image.Image] = []
    for p in paths:
        with Image.open(p) as im:
            imgs.append(im.convert("RGB"))
    return imgs


@torch.no_grad()
def precompute_single_backbone(
    short_name: str,
    hf_model_id: str,
    unique_image_names: list[str],
    device_str: str = "cuda:0",
    batch_size: int = 128,
    force: bool = False,
) -> None:
    cls_path = CACHE_DIR / f"{short_name}_cls.npy"
    patches_path = CACHE_DIR / f"{short_name}_patches.npy"
    if cls_path.is_file() and patches_path.is_file() and not force:
        print(f"[{short_name}] Already cached at {cls_path} & {patches_path}")
        return

    configure_torch_hpc()
    t0 = time.time()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"[{short_name}] Loading {hf_model_id} on {device}...")

    processor = AutoImageProcessor.from_pretrained(hf_model_id)
    cls_type = SiglipVisionModel if "siglip" in short_name.lower() else AutoModel
    try:
        model = cls_type.from_pretrained(hf_model_id, attn_implementation="sdpa").to(device).eval()
    except Exception:
        model = cls_type.from_pretrained(hf_model_id).to(device).eval()

    full_paths = [str(IMAGES_DIR / rel) for rel in unique_image_names]
    all_cls: list[np.ndarray] = []
    all_patches: list[np.ndarray] = []

    # Multi-thread image decoding while GPU computes embeddings
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, CPU_COUNT)) as thread_pool:
        batches = [full_paths[s : s + batch_size] for s in range(0, len(full_paths), batch_size)]
        futures = [thread_pool.submit(_decode_pil_batch, b) for b in batches]

        for b_idx, fut in enumerate(futures):
            pil_imgs = fut.result()
            inputs = processor(images=pil_imgs, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                outputs = model(pixel_values=pixel_values)
                if "siglip" in short_name.lower():
                    # SigLIP has no prepended [CLS] token: pooler_output is attention-pooled global vector,
                    # last_hidden_state is [B, 196, 768] spatial patch grid.
                    cls_vec = outputs.pooler_output
                    patch_tokens = outputs.last_hidden_state
                else:
                    # ViT (1+196) and DINOv2 (1+256): token 0 is [CLS], tokens 1: are spatial patches
                    cls_vec = outputs.last_hidden_state[:, 0, :]
                    patch_tokens = outputs.last_hidden_state[:, 1:, :]

                # Spatial 2x2 average pooling on dense patch grids if >196 tokens (e.g. DINOv2 16x16 -> 64 patches,
                # ViT/SigLIP 14x14 -> 49 patches) OR keep 49 high-SNR patches? Let's keep 49 (7x7) patches for fast
                # high-throughput cross-attention AND full CLS vector!
                # Wait: 196 patches is 14x14; let's pool 2x2 -> 7x7=49 patches for ViT/SigLIP and 16x16 -> 8x8=64 patches for DINOv2,
                # OR keep full 196/256 patches? 1,658 * 196 * 768 * 2B = 499 MB! Full patches easily fit in RAM & VRAM!
                # Let's keep FULL spatial patch grids (196 for ViT/SigLIP, 256 for DINOv2) in float16!

            all_cls.append(cls_vec.float().cpu().numpy().astype(np.float32))
            all_patches.append(patch_tokens.float().cpu().numpy().astype(np.float16))

            if (b_idx + 1) % 5 == 0 or (b_idx + 1) == len(futures):
                done_n = min((b_idx + 1) * batch_size, len(full_paths))
                print(f"  [{short_name}] {done_n}/{len(full_paths)} paintings encoded ({time.time() - t0:.1f}s)", flush=True)

    cls_arr = np.concatenate(all_cls, axis=0)        # [N, 768] float32
    patches_arr = np.concatenate(all_patches, axis=0)  # [N, L_v, 768] float16
    np.save(cls_path, cls_arr)
    np.save(patches_path, patches_arr)
    print(
        f"[{short_name}] Saved CLS {cls_arr.shape} ({cls_arr.nbytes/1e6:.1f} MB) and "
        f"Patches {patches_arr.shape} ({patches_arr.nbytes/1e6:.1f} MB) in {time.time() - t0:.1f}s"
    )


def save_image_index(unique_image_names: list[str]) -> Path:
    index_path = CACHE_DIR / "image_index.json"
    image_to_idx = {name: i for i, name in enumerate(unique_image_names)}
    painting_to_idx = {Path(name).stem: i for i, name in enumerate(unique_image_names)}
    payload = {
        "unique_image_names": unique_image_names,
        "image_to_idx": image_to_idx,
        "painting_to_idx": painting_to_idx,
    }
    index_path.write_text(json.dumps(payload), encoding="utf-8")
    return index_path


def load_cached_visual_features(
    backbones: list[str] = ("vit", "siglip", "dinov2"),
    load_patches: bool = False,
    mmap: bool = False,
) -> dict[str, Any]:
    """Load precomputed image index, 32D color features, and requested visual backbone embeddings."""
    index_payload = json.loads((CACHE_DIR / "image_index.json").read_text(encoding="utf-8"))
    mmap_mode = "r" if mmap else None
    color_feats = np.load(CACHE_DIR / "color_features_32d.npy", mmap_mode=mmap_mode)

    cls_dict: dict[str, np.ndarray] = {}
    patches_dict: dict[str, np.ndarray] = {}
    for b in backbones:
        cls_dict[b] = np.load(CACHE_DIR / f"{b}_cls.npy", mmap_mode=mmap_mode)
        if load_patches:
            patches_dict[b] = np.load(CACHE_DIR / f"{b}_patches.npy", mmap_mode=mmap_mode)

    return {
        "image_to_idx": index_payload["image_to_idx"],
        "painting_to_idx": index_payload["painting_to_idx"],
        "unique_image_names": index_payload["unique_image_names"],
        "color": color_feats,
        "cls": cls_dict,
        "patches": patches_dict,
    }


def _gpu_worker(task: tuple[str, str, list[str], str, int, bool]) -> None:
    short_name, hf_id, unique_image_names, dev, bs, force = task
    precompute_single_backbone(short_name, hf_id, unique_image_names, device_str=dev, batch_size=bs, force=force)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=["all", "color", "vit", "siglip", "dinov2"], default="all")
    parser.add_argument("--device", default=None, help="Specific CUDA device, e.g. cuda:0")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    unique_image_names, train_imgs = discover_unique_paintings()
    save_image_index(unique_image_names)
    print(f"Discovered {len(unique_image_names)} unique paintings ({len(train_imgs)} in train split).")

    if args.backbone in ("all", "color"):
        precompute_color_features(unique_image_names, train_imgs, force=args.force)

    selected = (
        list(VISUAL_BACKBONES.items())
        if args.backbone == "all"
        else ([(args.backbone, VISUAL_BACKBONES[args.backbone])] if args.backbone in VISUAL_BACKBONES else [])
    )
    if not selected:
        return

    n_gpus = torch.cuda.device_count()
    if args.device is None and n_gpus >= len(selected) and len(selected) > 1:
        # Spawn one process per GPU so ViT, SigLIP, and DINOv2 run simultaneously!
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        tasks = [
            (short, hf_id, unique_image_names, f"cuda:{i % n_gpus}", args.batch_size, args.force)
            for i, (short, hf_id) in enumerate(selected)
        ]
        with ctx.Pool(processes=len(tasks)) as pool:
            pool.map(_gpu_worker, tasks)
    else:
        dev = args.device or ("cuda:0" if n_gpus > 0 else "cpu")
        for short, hf_id in selected:
            precompute_single_backbone(short, hf_id, unique_image_names, device_str=dev, batch_size=args.batch_size, force=args.force)


if __name__ == "__main__":
    main()
