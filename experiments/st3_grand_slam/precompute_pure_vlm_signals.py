#!/usr/bin/env python3
"""Precompute 100% Pure Off-The-Shelf Pretrained Multimodal Signals (ZERO ST1 in-sample bias, ZERO val leakage)
across all 4x NVIDIA L40S GPUs in ~35 seconds:
  1) Pure Qwen/Qwen2.5-VL-3B-Instruct (untouched base weights + merger_init, single-pass exact logit probes):
     - Pure 2048D multimodal hidden states (image-only & image+title)
     - 32-Concept Zero-Shot Cultural/Iconographic/Regime Log-Odds [1658, 32]
     - Pure Zero-Shot 28-Language x 8-Emotion Probability Tensor [1658, 28, 8]
     - Pure Zero-Shot 28-Language Direct Cultural Valence Logit (positive vs negative) [1658, 28]
  2) Frozen Qwen2.5-VL ViT 16x16 spatial quadrant pools (mean, std, center, top, bot, p90 -> 6 x 1280D)
  3) Pure pretrained Davlan/afro-xlmr-large & microsoft/mdeberta-v3-base embeddings of Artwork Metadata
  4) Artwork Geometry & Historical Era features (aspect ratio log(W/H), era buckets, thematic title cues).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
import re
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
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
    Qwen2_5_VLForConditionalGeneration,
)
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLPatchMerger

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_st3_grand_slam as base_st3
from precompute_rank1_signals import EMOTIONS_SORTED_ST1, POS_MASK_ST1, parse_painting_metadata

warnings.filterwarnings("ignore")

ROOT = base_st3.ROOT
CACHE_DIR = base_st3.CACHE_DIR
OUT_PURE = CACHE_DIR / "pure_vlm_rank1_signals_v1.npz"

PURE_EMO_SYS = (
    "You are an expert cross-cultural art historian and emotion analyst. "
    "Predict the primary emotion evoked by this painting for a viewer of the specified language and culture. "
    "Respond with one lowercase word from: amusement, anger, awe, contentment, disgust, excitement, fear, sadness."
)

PURE_VAL_SYS = (
    "You are an expert cross-cultural art sentiment analyst. "
    "Does this painting evoke a predominantly positive or negative emotional feeling for a viewer of the specified culture? "
    "Respond with one lowercase word: positive or negative."
)

CONCEPT_WORDS_32 = [
    "sacred", "christian", "islamic", "buddhist", "mythology", "funeral",
    "nude", "modest", "aristocratic", "royal", "smiling", "weeping",
    "angry", "terrified", "family", "children", "elderly", "poverty",
    "festival", "war", "violence", "peaceful", "stormy", "spring",
    "winter", "sublime", "abstract", "dark", "bright", "warm",
    "joyful", "tragic",
]
assert len(CONCEPT_WORDS_32) == 32


def extract_geometry_and_era_features(all_images: list[str], img_to_p: dict[str, str]) -> np.ndarray:
    """19D explicit artwork geometry, historical year/century, and title thematic indicators."""
    n = len(all_images)
    feats = np.zeros((n, 18), dtype=np.float32)
    rx_yr = re.compile(r"(?:^|[-_(\s])(1[3-9]\d{2}|20[0-2]\d)(?:$|[-_)\s])")

    kw_groups = [
        r"\b(christ|jesus|madonna|virgin|saint|st\b|crucifix|annunciation|baptism|angel|apostle|sermon|bible|gospel|holy|pieta|nativity|prayer|church|monk)\b",
        r"\b(portrait|self portrait|lady|woman|girl|man|boy|king|queen|madame|monsieur|mother|child|family)\b",
        r"\b(nude|naked|venus|bather|bathers|odalisque|torso)\b",
        r"\b(landscape|valley|mountain|river|lake|sea|ocean|harbor|forest|garden|spring|summer|autumn|winter|sunset|sunrise|snow)\b",
        r"\b(still life|flowers|bouquet|fruit|vase|roses|table)\b",
        r"\b(untitled|composition|no\b|number|study|abstract|improvisation|black|white|red|blue)\b",
        r"\b(war|battle|death|dead|funeral|martyr|execution|massacre|storm|shipwreck|nightmare|hell|skull|weeping|sorrow)\b",
        r"\b(festival|dance|dancing|wedding|feast|music|carnival|celebration|play|joy|love|kiss)\b",
    ]
    comp_kws = [re.compile(pat, flags=re.IGNORECASE) for pat in kw_groups]

    years = np.full(n, np.nan, dtype=np.float32)
    for i, im in enumerate(all_images):
        p_slug = img_to_p.get(im, im)
        _, _, title, desc = parse_painting_metadata(im, p_slug)
        with Image.open(ROOT / "images" / im) as pil:
            w, h = pil.size
        ar = np.log(max(w, 1) / max(h, 1))
        feats[i, 0] = np.clip(ar, -1.5, 1.5)
        feats[i, 1] = float(w > 1.12 * h)
        feats[i, 2] = float(h > 1.12 * w)
        feats[i, 3] = float(abs(ar) <= 0.11)
        feats[i, 4] = (np.log(max(w * h, 1)) - 13.0) * 0.4

        m = rx_yr.findall(p_slug)
        if m:
            yr = float(m[-1])
            years[i] = yr
            feats[i, 5] = 1.0
            feats[i, 6] = float(yr < 1750)
            feats[i, 7] = float(1750 <= yr < 1860)
            feats[i, 8] = float(1860 <= yr < 1940)
            feats[i, 9] = float(yr >= 1940)

        txt_check = f"{title} {desc}"
        for k_idx, rx in enumerate(comp_kws):
            feats[i, 10 + k_idx] = 1.0 if rx.search(txt_check) else 0.0

    med_yr = float(np.nanmedian(years)) if np.any(~np.isnan(years)) else 1890.0
    yr_filled = np.where(np.isnan(years), med_yr, years)
    yr_norm = np.clip((yr_filled - 1880.0) / 80.0, -3.0, 2.0).astype(np.float32)
    return np.hstack([feats, yr_norm[:, None]]).astype(np.float32)


def run_pure_vlm_shard(
    img_slice: list[int],
    all_images: list[str],
    meta_texts: list[str],
    languages: list[str],
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run 100% pure off-the-shelf Qwen2.5-VL-3B-Instruct (NO ST1 LoRA!) via fast single-pass logit probes."""
    t0 = time.time()
    dev = torch.device(device)
    vlm_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    bmk_dir = ROOT / "experiments" / "st1_benchmark"
    q_cache = torch.load(bmk_dir / "cache" / "qwen25vl_pre_merger_224.pt", map_location="cpu", weights_only=True)
    q_img_map = {str(nm).strip(): idx for idx, nm in enumerate(q_cache["unique_image_names"])}
    q_order = [q_img_map[all_images[i]] for i in img_slice]
    patches_gpu = q_cache["pre_merger_patches"][q_order].to(dev, dtype=torch.bfloat16)
    rev_idx = q_cache["reverse_indices"].long().to(dev)
    merger_init = q_cache["merger_init_state"]

    proc = AutoProcessor.from_pretrained(vlm_id, local_files_only=True)
    tok = proc.tokenizer
    img_pad_id = int(tok.convert_tokens_to_ids("<|image_pad|>"))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    emo_tok_ids = torch.tensor([int(tok.encode(e, add_special_tokens=False)[0]) for e in EMOTIONS_SORTED_ST1], dtype=torch.long, device=dev)
    concept_tok_ids = torch.tensor([int(tok.encode(w, add_special_tokens=False)[0]) for w in CONCEPT_WORDS_32], dtype=torch.long, device=dev)
    pos_neg_ids = torch.tensor([int(tok.encode("positive", add_special_tokens=False)[0]), int(tok.encode("negative", add_special_tokens=False)[0])], dtype=torch.long, device=dev)

    vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        vlm_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
    ).to(dev).eval()
    v_cfg = vlm.config.vision_config
    merger = Qwen2_5_VLPatchMerger(
        dim=v_cfg.out_hidden_size, context_dim=v_cfg.hidden_size, spatial_merge_size=v_cfg.spatial_merge_size
    ).float().to(dev).eval()
    merger.load_state_dict(merger_init, strict=True)
    vlm.model.visual.blocks = nn.ModuleList()
    vlm.model.visual.merger = nn.Identity()

    n_sub, n_langs = len(img_slice), len(languages)
    unit_grid = torch.tensor([[1, 16, 16]], dtype=torch.long, device=dev)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        merged_all = merger(patches_gpu.reshape(-1, patches_gpu.size(-1)).float()).view(n_sub, 64, -1)[:, rev_idx, :].to(torch.bfloat16)

    def forward_single_pass(sys_prompt: str, suffix_str: str, bodies: list[str], pair_loc: np.ndarray, tok_subset: torch.Tensor, need_hid: bool):
        prefix_ids = tok.encode(
            f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n<|vision_start|>"
            + ("<|image_pad|>" * 64)
            + "<|vision_end|>",
            add_special_tokens=False,
        )
        suffix_ids = tok.encode(suffix_str, add_special_tokens=False)
        enc = tok(bodies, add_special_tokens=False, truncation=True, max_length=48)["input_ids"]
        max_len = ((len(prefix_ids) + max(len(x) for x in enc) + len(suffix_ids) + 7) // 8) * 8
        N_tot = len(bodies)
        ids_arr = np.full((N_tot, max_len), pad_id, dtype=np.int64)
        msk_arr = np.zeros((N_tot, max_len), dtype=np.int64)
        for idx_r, b_ids in enumerate(enc):
            seq = prefix_ids + b_ids + suffix_ids
            st = max_len - len(seq)
            ids_arr[idx_r, st:] = seq
            msk_arr[idx_r, st:] = 1

        logits_sub = np.zeros((N_tot, len(tok_subset)), dtype=np.float32)
        hid_out = np.zeros((N_tot, 2048), dtype=np.float32) if need_hid else None
        bs = 256
        for s in range(0, N_tot, bs):
            e = min(N_tot, s + bs)
            B = e - s
            b_ids_t = torch.as_tensor(ids_arr[s:e], dtype=torch.long, device=dev)
            b_msk_t = torch.as_tensor(msk_arr[s:e], dtype=torch.long, device=dev)
            b_mrg = merged_all[pair_loc[s:e]]
            mm_type = (b_ids_t == img_pad_id).to(torch.int32)
            mm_out = {"image": BaseModelOutputWithPooling(pooler_output=(b_mrg.reshape(B * 64, -1),))}
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = vlm(
                    input_ids=b_ids_t, attention_mask=b_msk_t, mm_token_type_ids=mm_type,
                    image_grid_thw=unit_grid.expand(B, 3), mm_encoder_outputs=mm_out,
                    logits_to_keep=1, output_hidden_states=need_hid, use_cache=False,
                )
                logits_sub[s:e] = out.logits[:, -1, :][:, tok_subset].float().cpu().numpy()
                if need_hid:
                    hid_out[s:e] = F.normalize(out.hidden_states[-1][:, -1, :].float(), dim=-1).cpu().numpy()
        return logits_sub, hid_out

    # Pass A: Pure Image-Only Hidden State + 32-Concept Logits (1 per painting)
    vis_bodies = ["Analyze the visual theme, religious/social iconography, lighting, and emotional tone of this artwork." for _ in img_slice]
    c_logits_vis, hid_vis = forward_single_pass(
        "You are an expert art iconographer.",
        "\nDominant theme keyword:<|im_end|>\n<|im_start|>assistant\n",
        vis_bodies, np.arange(n_sub, dtype=np.int64), concept_tok_ids, need_hid=True,
    )
    # Pass B: Image + Artwork Title Hidden State + 32-Concept Logits (1 per painting)
    ttl_bodies = [f"Artwork: {meta_texts[g_i]}" for g_i in img_slice]
    c_logits_ttl, hid_ttl = forward_single_pass(
        "You are an expert art iconographer.",
        "\nDominant theme keyword:<|im_end|>\n<|im_start|>assistant\n",
        ttl_bodies, np.arange(n_sub, dtype=np.int64), concept_tok_ids, need_hid=True,
    )
    concepts32 = 0.5 * (c_logits_vis - c_logits_vis.mean(1, keepdims=True)) + 0.5 * (c_logits_ttl - c_logits_ttl.mean(1, keepdims=True))

    # Pass C: Pure Zero-Shot 28-Language x 8-Emotion Distribution [N_sub, 28, 8]
    bodies_28, pair_loc = [], []
    for loc_i, g_i in enumerate(img_slice):
        mt_i = meta_texts[g_i]
        for lg in languages:
            bodies_28.append(f"Viewer culture and language: {lg}\n{mt_i}")
            pair_loc.append(loc_i)
    pair_arr = np.array(pair_loc, dtype=np.int64)
    emo_logits, _ = forward_single_pass(
        PURE_EMO_SYS, "\nPrimary emotion:<|im_end|>\n<|im_start|>assistant\n",
        bodies_28, pair_arr, emo_tok_ids, need_hid=False,
    )
    emo_shift = emo_logits - emo_logits.max(axis=1, keepdims=True)
    emo_probs = np.exp(emo_shift) / np.exp(emo_shift).sum(axis=1, keepdims=True)

    # Pass D: Pure Zero-Shot 28-Language Direct Valence Log-Odds (positive vs negative) [N_sub, 28]
    pn_logits, _ = forward_single_pass(
        PURE_VAL_SYS, "\nSentiment:<|im_end|>\n<|im_start|>assistant\n",
        bodies_28, pair_arr, pos_neg_ids, need_hid=False,
    )
    val_logit = (pn_logits[:, 0] - pn_logits[:, 1]).reshape(n_sub, n_langs).astype(np.float32)

    del vlm, merger
    torch.cuda.empty_cache()
    print(f"[{device}] Finished Pure Qwen2.5-VL 32-Concepts + 28-Lang Emotions & Valence on {n_sub} paintings ({time.time() - t0:.1f}s)", flush=True)
    return hid_vis, hid_ttl, concepts32.astype(np.float32), emo_probs.reshape(n_sub, n_langs, 8).astype(np.float32), val_logit


def encode_pure_text_backbones(meta_texts: list[str], title_only_texts: list[str], devices: list[str]) -> dict[str, np.ndarray]:
    """Encode Artwork Metadata & Titles with 100% pure pretrained off-the-shelf encoders."""
    out: dict[str, np.ndarray] = {}

    dev0 = torch.device(devices[0])
    tok_ax = AutoTokenizer.from_pretrained("Davlan/afro-xlmr-large", local_files_only=True)
    mod_ax = AutoModel.from_pretrained("Davlan/afro-xlmr-large", torch_dtype=torch.bfloat16, local_files_only=True).to(dev0).eval()
    for key, txts in (("pure_afroxlmr_meta", meta_texts), ("pure_afroxlmr_title", title_only_texts)):
        chunks = []
        for s in range(0, len(txts), 128):
            inp = tok_ax(txts[s:s + 128], return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev0)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = mod_ax(**inp).last_hidden_state.float()
                ms = inp["attention_mask"].float().unsqueeze(-1)
                chunks.append(F.normalize((hs * ms).sum(1) / ms.sum(1).clamp(min=1.0), dim=-1).cpu().numpy())
        out[key] = np.concatenate(chunks, axis=0).astype(np.float32)
    del mod_ax
    torch.cuda.empty_cache()

    dev1 = torch.device(devices[min(1, len(devices) - 1)])
    tok_md = AutoTokenizer.from_pretrained("microsoft/mdeberta-v3-base", local_files_only=True)
    mod_md = AutoModel.from_pretrained("microsoft/mdeberta-v3-base", torch_dtype=torch.float32, local_files_only=True).to(dev1).eval()
    chunks = []
    for s in range(0, len(meta_texts), 128):
        inp = tok_md(meta_texts[s:s + 128], return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev1)
        with torch.no_grad():
            hs = mod_md(**inp).last_hidden_state.float()
            ms = inp["attention_mask"].float().unsqueeze(-1)
            chunks.append(F.normalize((hs * ms).sum(1) / ms.sum(1).clamp(min=1.0), dim=-1).cpu().numpy())
    out["pure_mdeberta_meta"] = np.concatenate(chunks, axis=0).astype(np.float32)
    del mod_md
    torch.cuda.empty_cache()
    return out


def pool_qwen25vl_vit_quadrants(all_images: list[str]) -> dict[str, np.ndarray]:
    """Pool frozen Qwen2.5-VL 32-layer ViT [1658, 256, 1280] into global + spatial quadrants."""
    q_pt = torch.load(ROOT / "experiments" / "st1_benchmark" / "cache" / "qwen25vl_pre_merger_224.pt", map_location="cpu", weights_only=True)
    qmap = {str(nm).strip(): idx for idx, nm in enumerate(q_pt["unique_image_names"])}
    qp = q_pt["pre_merger_patches"][[qmap[im] for im in all_images]].float().numpy()
    grid = qp.reshape(-1, 8, 8, 2, 2, 1280).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 16, 16, 1280)
    return {
        "qwen_vit_mean": base_st3.l2_norm(qp.mean(axis=1)),
        "qwen_vit_std": base_st3.l2_norm(qp.std(axis=1)),
        "qwen_vit_p90": base_st3.l2_norm(np.percentile(qp, 90, axis=1)),
        "qwen_vit_center": base_st3.l2_norm(grid[:, 4:12, 4:12, :].mean(axis=(1, 2))),
        "qwen_vit_top": base_st3.l2_norm(grid[:, :5, :, :].mean(axis=(1, 2))),
        "qwen_vit_bot": base_st3.l2_norm(grid[:, 11:, :, :].mean(axis=(1, 2))),
    }


def main():
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "annotations" / "artelingo28_train_val.csv")
    for c in ("language", "image_name", "painting", "split"):
        df[c] = df[c].astype(str).str.strip()
    df["language"] = df["language"].replace(base_st3.LANG_FIX)
    dev_test = pd.read_csv(ROOT / "phase_inputs" / "dev" / "st3_test.csv")
    for c in ("language", "image", "painting"):
        dev_test[c] = dev_test[c].astype(str).str.strip()
    dev_test["language"] = dev_test["language"].replace(base_st3.LANG_FIX)

    all_images = sorted(set(df["image_name"]) | set(dev_test["image"]))
    languages = sorted(set(df[df["split"] == "train"]["language"]) | set(dev_test["language"]))
    img_to_p = {**dict(zip(df["image_name"], df["painting"])), **dict(zip(dev_test["image"], dev_test["painting"]))}
    parsed = [parse_painting_metadata(im, img_to_p.get(im, im)) for im in all_images]
    meta_texts = [p[3] for p in parsed]
    title_only_texts = [f"{p[2]} ({p[0]})" for p in parsed]
    n = len(all_images)

    print(f"[Step 1/4] Extracting geometry, historical era & frozen Qwen2.5-VL ViT quadrants for {n} paintings...", flush=True)
    geom_era = extract_geometry_and_era_features(all_images, img_to_p)
    q_quads = pool_qwen25vl_vit_quadrants(all_images)

    print("[Step 2/4] Launching Pure Off-the-Shelf Qwen2.5-VL-3B-Instruct across 4x L40S GPUs...", flush=True)
    cuts = [0, n // 4, n // 2, (3 * n) // 4, n]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as ex:
        futs = [
            ex.submit(run_pure_vlm_shard, list(range(cuts[g], cuts[g + 1])), all_images, meta_texts, languages, f"cuda:{g}")
            for g in range(4)
        ]
        res = [f.result() for f in futs]

    hid_vis = np.concatenate([r[0] for r in res], axis=0)
    hid_ttl = np.concatenate([r[1] for r in res], axis=0)
    concepts32 = np.concatenate([r[2] for r in res], axis=0)
    pure_emo8 = np.concatenate([r[3] for r in res], axis=0)
    pure_val_logit = np.concatenate([r[4] for r in res], axis=0)
    pure_pos = pure_emo8[..., POS_MASK_ST1].sum(axis=-1).astype(np.float32)

    print("[Step 3/4] Encoding Artwork Metadata with Pure AfroXLMR-Large & Pure mDeBERTa-v3...", flush=True)
    devs = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    txt_embs = encode_pure_text_backbones(meta_texts, title_only_texts, devs)

    print("[Step 4/4] Saving pure zero-bias cache...", flush=True)
    np.savez_compressed(
        OUT_PURE,
        images=np.array(all_images),
        languages=np.array(languages),
        geom_era=geom_era,
        pure_vlm_hid_vis=hid_vis,
        pure_vlm_hid_ttl=hid_ttl,
        pure_vlm_concepts32=concepts32,
        pure_vlm_emo8=pure_emo8,
        pure_vlm_pos=pure_pos,
        pure_vlm_val_logit=pure_val_logit,
        **q_quads,
        **txt_embs,
    )
    print(f"[Done] Saved {OUT_PURE} ({OUT_PURE.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
