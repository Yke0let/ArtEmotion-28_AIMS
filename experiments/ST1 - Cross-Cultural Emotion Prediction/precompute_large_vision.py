"""Étape 3.1 — High-Capacity 'Large' Multi-Backbone Visual & 32D HSV/CIELAB Feature Precomputation (`precompute_large_vision.py`).

Uses multiple NVIDIA L40S GPUs in parallel + 64-CPU multiprocessing to cache once-for-all across the 1,658 unique paintings:
1. `google/siglip-large-patch16-384` : `siglip_large_cls.npy` (1658, 1024) + `siglip_large_patches.npy` (1658, 144, 1024) [2x2 pooled from 24x24=576 @ 384px] + `siglip_large_patches576.npy` (1658, 576, 1024)
2. `facebook/dinov2-large`           : `dinov2_large_cls.npy` (1658, 1024) + `dinov2_large_patches.npy` (1658, 256, 1024)
3. `google/vit-large-patch16-224`    : `vit_large_cls.npy`    (1658, 1024) + `vit_large_patches.npy`    (1658, 196, 1024)
4. 32D HSV + CIELAB Chromato-Aesthetic Descriptors (`color_features_32d.npy` (1658, 32), `StandardScaler` fit strictly on the 1,572 train paintings).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel, SiglipVisionModel

from config import (
    ANNOTATIONS_CSV,
    BENCHMARK_V1_DIR,
    CACHE_DIR,
    CPU_COUNT,
    DEV_TEST_CSV,
    IMAGES_DIR,
    PYTHON_BIN,
    configure_torch_hpc,
)

LARGE_VISUAL_BACKBONES: dict[str, str] = {
    "siglip_large": "google/siglip-large-patch16-384",
    "dinov2_large": "facebook/dinov2-large",
    "vit_large": "google/vit-large-patch16-224",
}


def discover_unique_paintings() -> tuple[list[str], set[str]]:
    df_trval = pd.read_csv(ANNOTATIONS_CSV, usecols=["painting", "image_name", "split"])
    df_test_raw = pd.read_csv(DEV_TEST_CSV)
    test_img_col = "image_name" if "image_name" in df_test_raw.columns else "image"
    test_imgs_s = df_test_raw[test_img_col].astype(str).str.strip()
    test_paint_s = df_test_raw["painting"].astype(str).str.strip() if "painting" in df_test_raw.columns else test_imgs_s.apply(lambda p: Path(p).stem)

    train_imgs = set(df_trval[df_trval["split"].astype(str).str.strip() == "train"]["image_name"].astype(str).str.strip())
    all_imgs = sorted(
        set(df_trval["image_name"].astype(str).str.strip()).union(set(test_imgs_s))
    )

    image_to_idx = {img: i for i, img in enumerate(all_imgs)}
    painting_to_idx: dict[str, int] = {Path(img).stem: i for i, img in enumerate(all_imgs)}
    for p_str, img_str in zip(
        pd.concat([df_trval["painting"].astype(str).str.strip(), test_paint_s]),
        pd.concat([df_trval["image_name"].astype(str).str.strip(), test_imgs_s]),
    ):
        painting_to_idx[p_str] = image_to_idx[img_str]

    payload = {
        "unique_image_names": all_imgs,
        "image_to_idx": image_to_idx,
        "painting_to_idx": painting_to_idx,
    }
    (CACHE_DIR / "image_index.json").write_text(json.dumps(payload), encoding="utf-8")
    return all_imgs, train_imgs


def _extract_single_color_descriptor(args: tuple[int, str, str]) -> tuple[int, np.ndarray]:
    idx, rel_path, images_root = args
    full_path = os.path.join(images_root, rel_path)
    with Image.open(full_path) as pil_img:
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)

    h_px, w_px = rgb.shape[:2]
    if max(h_px, w_px) > 512:
        scale = 512.0 / max(h_px, w_px)
        rgb = cv2.resize(rgb, (max(1, int(w_px * scale)), max(1, int(h_px * scale))), interpolation=cv2.INTER_AREA)

    rgb_f32 = rgb.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2Lab)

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

    l_q10, _, l_q90 = np.quantile(L_star, q_levels)
    rms_contrast = float(np.std(L_star))
    dark_ratio = float(np.mean(V < 0.20))
    bright_ratio = float(np.mean(V > 0.80))

    chromatic = (S > 0.15)
    warm_mask = chromatic & ((H <= (1.0 / 6.0)) | (H >= (5.0 / 6.0)))
    cool_mask = chromatic & (H > (1.0 / 6.0)) & (H < (5.0 / 6.0))
    warm_cool_ratio = float((np.sum(warm_mask) + 1.0) / (np.sum(warm_mask) + np.sum(cool_mask) + 2.0))

    vec = np.array(
        stats5(H) + stats5(S) + stats5(V)
        + [float(np.mean(L_star)), float(l_q10), float(l_q90)]
        + stats5(a_star) + stats5(b_star)
        + [rms_contrast, dark_ratio, bright_ratio, warm_cool_ratio],
        dtype=np.float32,
    )
    assert vec.shape == (32,)
    return idx, vec


def ensure_color_features_32d(unique_image_names: list[str], train_imgs: set[str], force: bool = False) -> None:
    out_npy = CACHE_DIR / "color_features_32d.npy"
    out_sc = CACHE_DIR / "color_scaler.json"
    if out_npy.is_file() and out_sc.is_file() and not force:
        return

    # Copy verified leak-free 32D color cache from Run 1 if image index matches 100%
    v1_npy = BENCHMARK_V1_DIR / "cache" / "color_features_32d.npy"
    v1_sc = BENCHMARK_V1_DIR / "cache" / "color_scaler.json"
    v1_idx = BENCHMARK_V1_DIR / "cache" / "image_index.json"
    if not force and v1_npy.is_file() and v1_sc.is_file() and v1_idx.is_file():
        v1_names = json.loads(v1_idx.read_text(encoding="utf-8")).get("unique_image_names", [])
        if v1_names == unique_image_names:
            arr = np.load(v1_npy)
            np.save(out_npy, arr)
            out_sc.write_text(v1_sc.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"[Color32D] Verified & mirrored leak-free 32D HSV/CIELAB features {arr.shape} -> {out_npy}", flush=True)
            return

    t0 = time.time()
    n = len(unique_image_names)
    raw_feats = np.zeros((n, 32), dtype=np.float32)
    tasks = [(i, rel, str(IMAGES_DIR)) for i, rel in enumerate(unique_image_names)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=CPU_COUNT) as ex:
        for idx, vec in ex.map(_extract_single_color_descriptor, tasks, chunksize=16):
            raw_feats[idx] = vec

    train_mask = np.array([img in train_imgs for img in unique_image_names], dtype=bool)
    scaler = StandardScaler()
    scaler.fit(raw_feats[train_mask])
    norm_feats = scaler.transform(raw_feats).astype(np.float32)
    np.save(out_npy, norm_feats)
    out_sc.write_text(
        json.dumps({"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "n_train_paintings": int(train_mask.sum())}, indent=2),
        encoding="utf-8",
    )
    print(f"[Color32D] Computed 32D HSV/CIELAB features {norm_feats.shape} in {time.time() - t0:.1f}s", flush=True)


def _load_rgb(rel_and_root: tuple[str, str]) -> Image.Image:
    rel, root = rel_and_root
    with Image.open(os.path.join(root, rel)) as im:
        return im.convert("RGB")


@torch.no_grad()
def precompute_single_large_backbone(
    short_name: str,
    hf_id: str,
    unique_image_names: list[str],
    device_str: str = "cuda:0",
    batch_size: int = 64,
    force: bool = False,
) -> None:
    cls_path = CACHE_DIR / f"{short_name}_cls.npy"
    patch_path = CACHE_DIR / f"{short_name}_patches.npy"
    if cls_path.is_file() and patch_path.is_file() and not force:
        print(f"[{short_name}] Already cached at {cls_path.name} & {patch_path.name}", flush=True)
        return

    configure_torch_hpc()
    t0 = time.time()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    print(f"[{short_name}] Loading {hf_id} on {device} for {len(unique_image_names):,} paintings...", flush=True)
    processor = AutoImageProcessor.from_pretrained(hf_id)
    if "siglip" in short_name:
        model = SiglipVisionModel.from_pretrained(hf_id, attn_implementation="sdpa").to(device).eval()
    else:
        model = AutoModel.from_pretrained(hf_id, attn_implementation="sdpa").to(device).eval()

    n = len(unique_image_names)
    cls_list: list[np.ndarray] = []
    patch_list: list[np.ndarray] = []
    patch576_list: list[np.ndarray] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, CPU_COUNT)) as pool:
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            pil_batch = list(pool.map(_load_rgb, [(r, str(IMAGES_DIR)) for r in unique_image_names[start:end]]))
            inputs = processor(images=pil_batch, return_tensors="pt")
            px = inputs["pixel_values"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(pixel_values=px)
                if "siglip" in short_name:
                    # SigLIP-Large-384 has MAP pooler_output [B, 1024] + 24x24=576 spatial patches [B, 576, 1024]
                    cls_vec = out.pooler_output
                    raw_p = out.last_hidden_state  # [B, 576, 1024]
                    B, L_p, D_p = raw_p.shape
                    side = int(round(L_p ** 0.5))
                    if side * side == L_p and side % 2 == 0:
                        # 2x2 spatial average pooling: 24x24 (576) -> 12x12 (144) high-SNR spatial patch tokens!
                        grid = raw_p.transpose(1, 2).reshape(B, D_p, side, side)
                        pooled_grid = F.avg_pool2d(grid.float(), kernel_size=2, stride=2)
                        patches = pooled_grid.reshape(B, D_p, -1).transpose(1, 2)  # [B, 144, 1024]
                        patch576_list.append(raw_p.float().cpu().numpy().astype(np.float16))
                    else:
                        patches = raw_p
                else:
                    # ViT-Large (1 CLS + 196 patches) and DINOv2-Large (1 CLS + 256 patches)
                    seq = out.last_hidden_state
                    cls_vec = seq[:, 0, :]
                    patches = seq[:, 1:, :]

            cls_list.append(cls_vec.float().cpu().numpy().astype(np.float32))
            patch_list.append(patches.float().cpu().numpy().astype(np.float16))

    all_cls = np.concatenate(cls_list, axis=0)
    all_patches = np.concatenate(patch_list, axis=0)
    np.save(cls_path, all_cls)
    np.save(patch_path, all_patches)
    if patch576_list:
        np.save(CACHE_DIR / f"{short_name}_patches576.npy", np.concatenate(patch576_list, axis=0))

    print(
        f"[{short_name}] Saved CLS {all_cls.shape} (float32) & Patches {all_patches.shape} (float16) in {time.time() - t0:.1f}s",
        flush=True,
    )


def load_large_visual_caches(
    backbones: tuple[str, ...] = ("siglip_large", "dinov2_large", "vit_large"),
    load_patches: bool = True,
) -> dict[str, Any]:
    """Load precomputed Large visual CLS [1658, 3072], spatial patch grids, and 32D HSV/CIELAB features into RAM."""
    idx_payload = json.loads((CACHE_DIR / "image_index.json").read_text(encoding="utf-8"))
    color = np.load(CACHE_DIR / "color_features_32d.npy").astype(np.float32)
    cls_dict = {b: np.load(CACHE_DIR / f"{b}_cls.npy").astype(np.float32) for b in backbones}
    patches_dict: dict[str, np.ndarray] = {}
    if load_patches:
        for b in backbones:
            patches_dict[b] = np.load(CACHE_DIR / f"{b}_patches.npy")

    return {
        "image_to_idx": idx_payload["image_to_idx"],
        "painting_to_idx": idx_payload["painting_to_idx"],
        "unique_image_names": idx_payload["unique_image_names"],
        "color": color,
        "cls": cls_dict,
        "patches": patches_dict,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=["all", "color", "siglip_large", "dinov2_large", "vit_large"], default="all")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    unique_imgs, train_imgs = discover_unique_paintings()
    if args.backbone in ("all", "color"):
        ensure_color_features_32d(unique_imgs, train_imgs, force=args.force)

    if args.backbone == "color":
        return

    if args.backbone != "all":
        dev = args.device or "cuda:0"
        precompute_single_large_backbone(
            args.backbone, LARGE_VISUAL_BACKBONES[args.backbone], unique_imgs, device_str=dev, batch_size=args.batch_size, force=args.force
        )
        return

    # Parallel multi-GPU extraction across available L40S GPUs (preferring free GPUs 0, 3, 1, 2)
    n_gpus = torch.cuda.device_count()
    gpu_order = [0, 3, 1, 2] if n_gpus >= 4 else list(range(max(1, n_gpus)))
    procs: list[tuple[str, subprocess.Popen]] = []
    for i, b_name in enumerate(LARGE_VISUAL_BACKBONES.keys()):
        dev = f"cuda:{gpu_order[i % len(gpu_order)]}" if n_gpus > 0 else "cpu"
        cmd = [PYTHON_BIN, str(Path(__file__).resolve()), "--backbone", b_name, "--device", dev, "--batch_size", str(args.batch_size)]
        if args.force:
            cmd.append("--force")
        print(f"[LargeVision] Spawning {b_name} on {dev}...", flush=True)
        procs.append((b_name, subprocess.Popen(cmd)))

    failed = []
    for b_name, p in procs:
        rc = p.wait()
        if rc != 0:
            failed.append((b_name, rc))
    if failed:
        raise RuntimeError(f"Large vision precomputation failed: {failed}")
    print("[LargeVision] All 3 Large Vision Backbones + 32D Color Cache ready!", flush=True)


if __name__ == "__main__":
    main()
