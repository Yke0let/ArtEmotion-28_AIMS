#!/usr/bin/env python3
"""Precompute Zero-Leakage Multi-Backbone, Spatial-Quadrant, Title/Prompt & Qwen2.5-VL ST1 Signals across 4x L40S GPUs."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModel,
    AutoProcessor,
    BitsAndBytesConfig,
    CLIPModel,
    CLIPProcessor,
    Qwen2_5_VLForConditionalGeneration,
)
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLPatchMerger
from peft import LoraConfig, get_peft_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
import st3_utils as base_st3

warnings.filterwarnings("ignore")

ROOT = base_st3.ROOT
EXP_DIR = base_st3.EXP_DIR
CACHE_DIR = base_st3.CACHE_DIR
OUT_CACHE = CACHE_DIR / "rank1_multimodal_signals_v1.npz"

EMOTIONS_SORTED_ST1 = ["amusement", "anger", "awe", "contentment", "disgust", "excitement", "fear", "sadness"]
POS_MASK_ST1 = np.array([e in base_st3.POS_SET for e in EMOTIONS_SORTED_ST1], dtype=bool)

VLM_SYSTEM_PROMPT = (
    "You are an expert cross-cultural art emotion classifier. "
    "Given the painting and its caption, respond with the single lowercase emotion word from: "
    "amusement, anger, awe, contentment, disgust, excitement, fear, sadness."
)

# 72 Fine-Grained Cross-Cultural, Religious, Modesty, Social-Class, Emotional & Aesthetic Prompts
CULTURAL_PROMPTS_72 = [
    # Religious & Sacred (0..11)
    "Christian biblical painting of Jesus Christ sermon gospel apostles",
    "Virgin Mary Madonna and baby Jesus halo Christian saint angel",
    "Crucifixion cross martyrdom suffering Christ religious tragedy",
    "Church cathedral altar Christian prayer monastery devotion",
    "Islamic mosque Arabic calligraphy Muslim prayer Middle Eastern courtyard",
    "Orientalist bazaar desert caravan turban camel Middle East North Africa",
    "Buddhist Hindu temple monk meditation lotus deity shrine",
    "East Asian traditional ink mountain pagoda bamboo Zen harmony",
    "Classical Greek Roman mythology pagan gods goddesses Olympus",
    "Hell demons monsters underworld apocalypse judgment sin",
    "Heavenly divine light spiritual transcendence miracle blessing",
    "Funeral graveyard tomb mourning coffin cemetery grief",
    # Modesty, Nudity, Gender & Portraiture (12..23)
    "nude naked bare skin female body sensual figure painting",
    "partially undressed figure cleavage intimate romantic bedroom",
    "modest veiled traditional clothing dignified elder portrait",
    "wealthy aristocratic lady silk dress fan jewelry European nobility",
    "stern royal king general nobleman formal authoritative portrait",
    "smiling happy young woman gentle warm friendly face",
    "sad weeping melancholic lonely person looking down sorrow",
    "angry fierce frowning intense staring face confrontation",
    "fearful shocked screaming terrified face panic horror",
    "loving mother holding baby tender family affection home",
    "children playing laughing carefree innocent childhood joy",
    "elderly wrinkled person wisdom aging solitude contemplation",
    # Social Class, Poverty, Labor & Conflict (24..35)
    "poor peasants sleeping on cold bare floor poverty rags hardship",
    "beggars hunger homelessness exhausted workers suffering street",
    "hard agricultural labor farmers harvesting field rural village",
    "strict schoolmaster punishing crying child classroom discipline",
    "noisy tavern drinking alcohol gambling brawl debauchery",
    "festive celebration wedding music dancing banquet crowd joy",
    "war battle soldiers weapons blood combat destruction",
    "execution violence murder corpse blood tragedy victim",
    "slavery chains oppression captivity prison injustice",
    "peaceful village market daily community life neighbors",
    "sailors fishermen stormy sea shipwreck waves danger",
    "calm harbor sailboats gentle water sunset reflection",
    # Nature, Seasons, Weather & Animals (36..49)
    "sunny spring blooming flowers garden meadow vibrant nature",
    "lush green summer forest sunlight peaceful countryside path",
    "golden autumn forest falling leaves quiet nostalgic woods",
    "freezing winter snow ice bare trees bleak cold landscape",
    "dark stormy sky lightning rain ominous clouds tempest",
    "majestic mountains waterfall grand sublime canyon wilderness",
    "serene lake river reflection tranquil twilight horizon",
    "desert sand dunes hot sun arid landscape oasis",
    "wild dangerous predators lion wolf snake shark attack",
    "gentle birds horses dogs grazing sheep peaceful animals",
    "abundant fruit flowers still life table vase wine",
    "wilted dead flowers skull hourglass vanitas decay",
    "moonlight night starry sky quiet nocturnal mystery",
    "bright golden sunrise warm radiant daylight",
    # Abstraction, Color, Style & Brushwork (50..71)
    "black and white monochrome geometric minimalist grid blocks",
    "pure geometric squares lines hard edge minimalism",
    "dark black brown grey shadowy somber color palette",
    "bright red orange yellow warm fiery energetic colors",
    "cool blue green pastel soft soothing tranquil colors",
    "chaotic distorted jagged aggressive expressionist brushstrokes",
    "chaotic surreal dreamlike bizarre disturbing imagery",
    "smooth delicate realistic classical academic oil painting",
    "soft impressionist dappled light outdoor plein air brushwork",
    "colorful folk art fairy tale illustration decorative pattern",
    "blood red dark crimson unsettling abstract stain",
    "empty blank void minimal stark austere composition",
    "crowded busy complex multi-figure narrative composition",
    "joyful amusing humorous comic caricature lighthearted scene",
    "awe inspiring monumental breathtaking sublime masterpiece",
    "peaceful contented harmonious balanced restful composition",
    "exciting dynamic fast movement celebration energy",
    "disgusting grotesque ugly deformed corpse decay",
    "scary eerie haunted dark forest shadow threat",
    "tragic heartwarming empathy compassion human vulnerability",
    "African village market colourful textiles community life",
    "Asian festival lantern landscape traditional architecture",
]
assert len(CULTURAL_PROMPTS_72) == 72


def parse_painting_metadata(image_name: str, painting: str) -> tuple[str, str, str, str]:
    style = image_name.split("/")[0].replace("_", " ").strip() if "/" in image_name else "Fine Art"
    stem = painting.split("/")[-1].strip()
    if "_" in stem:
        artist_raw, title_raw = stem.split("_", 1)
    else:
        artist_raw, title_raw = stem, ""
    artist = re.sub(r"[-_]+", " ", artist_raw).strip().title()
    title = re.sub(r"\(\d+\)$", "", title_raw).strip()
    title = re.sub(r"[-_]+", " ", title).strip()
    if not title:
        title = "Untitled artwork"
    desc = f"A {style} painting by {artist}, titled '{title}'."
    return style, artist, title, desc


def make_image_crops(pil_img: Image.Image) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image]:
    w, h = pil_img.size
    flip = ImageOps.mirror(pil_img)
    top = pil_img.crop((0, 0, w, max(16, int(h * 0.65))))
    bot = pil_img.crop((0, int(h * 0.35), w, h))
    return pil_img, flip, top, bot


def run_gpu0_clip_large(all_images: list[str], meta_texts: list[str], device: str = "cuda:0") -> dict[str, np.ndarray]:
    t0 = time.time()
    dev = torch.device(device)
    model_id = "openai/clip-vit-large-patch14"
    print(f"[GPU0] Loading {model_id} on {device}...", flush=True)
    model = CLIPModel.from_pretrained(model_id, torch_dtype=torch.float16).to(dev).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    n = len(all_images)
    emb_full = np.zeros((n, 768), dtype=np.float32)
    emb_top = np.zeros((n, 768), dtype=np.float32)
    emb_bot = np.zeros((n, 768), dtype=np.float32)

    bs = 48
    for s in range(0, n, bs):
        e = min(n, s + bs)
        fulls, flips, tops, bots = [], [], [], []
        for rel in all_images[s:e]:
            with Image.open(ROOT / "images" / rel) as im:
                f0, fl, tp, bt = make_image_crops(im.convert("RGB"))
                fulls.append(f0); flips.append(fl); tops.append(tp); bots.append(bt)

        def enc_imgs(imgs_list):
            inp = proc(images=imgs_list, return_tensors="pt")
            px = inp["pixel_values"].to(dev, dtype=torch.float16)
            with torch.no_grad():
                out = model.get_image_features(pixel_values=px)
                if not isinstance(out, torch.Tensor):
                    out = out.pooler_output if hasattr(out, "pooler_output") else out[0]
                return F.normalize(out.float(), dim=-1).cpu().numpy()

        ef0, efl, etp, ebt = enc_imgs(fulls), enc_imgs(flips), enc_imgs(tops), enc_imgs(bots)
        emb_full[s:e] = base_st3.l2_norm(0.45 * ef0 + 0.35 * efl + 0.10 * etp + 0.10 * ebt)
        emb_top[s:e] = etp
        emb_bot[s:e] = ebt

    def enc_texts(txts: list[str]) -> np.ndarray:
        out_l = []
        for s in range(0, len(txts), 128):
            tinp = proc(text=txts[s:s + 128], return_tensors="pt", padding=True, truncation=True, max_length=77).to(dev)
            with torch.no_grad():
                tout = model.get_text_features(**tinp)
                if not isinstance(tout, torch.Tensor):
                    tout = tout.pooler_output if hasattr(tout, "pooler_output") else tout[0]
                out_l.append(F.normalize(tout.float(), dim=-1).cpu().numpy())
        return np.concatenate(out_l, axis=0).astype(np.float32)

    title_emb = enc_texts(meta_texts)
    prompt_emb = enc_texts(CULTURAL_PROMPTS_72)
    prompts72 = (emb_full @ prompt_emb.T) * 10.0
    prompts72_top = (emb_top @ prompt_emb.T) * 10.0
    prompts72_bot = (emb_bot @ prompt_emb.T) * 10.0

    del model
    torch.cuda.empty_cache()
    print(f"[GPU0] Finished CLIP-ViT-L/14 ({time.time() - t0:.1f}s)", flush=True)
    return {
        "clip_l_img": emb_full,
        "clip_l_top": emb_top,
        "clip_l_bot": emb_bot,
        "clip_l_title": title_emb,
        "clip_l_prompts72": prompts72.astype(np.float32),
        "clip_l_prompts72_tb_diff": (prompts72_top - prompts72_bot).astype(np.float32),
    }


def run_gpu1_siglip2_and_spatial_quadrants(
    all_images: list[str], meta_texts: list[str], device: str = "cuda:1"
) -> dict[str, np.ndarray]:
    t0 = time.time()
    dev = torch.device(device)
    n = len(all_images)

    # 1. SigLIP-2 (google/siglip2-base-patch16-224)
    s2_id = "google/siglip2-base-patch16-224"
    print(f"[GPU1] Loading {s2_id} on {device}...", flush=True)
    s2_model = AutoModel.from_pretrained(s2_id, torch_dtype=torch.bfloat16).to(dev).eval()
    s2_proc = AutoProcessor.from_pretrained(s2_id)

    s2_img = None
    for s in range(0, n, 64):
        e = min(n, s + 64)
        imgs0, imgsf = [], []
        for rel in all_images[s:e]:
            with Image.open(ROOT / "images" / rel) as im:
                rgb = im.convert("RGB")
                imgs0.append(rgb); imgsf.append(ImageOps.mirror(rgb))
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p0 = s2_proc(images=imgs0, return_tensors="pt")["pixel_values"].to(dev)
            pf = s2_proc(images=imgsf, return_tensors="pt")["pixel_values"].to(dev)
            o0 = s2_model.get_image_features(pixel_values=p0)
            of = s2_model.get_image_features(pixel_values=pf)
            if not isinstance(o0, torch.Tensor): o0 = o0.pooler_output
            if not isinstance(of, torch.Tensor): of = of.pooler_output
            v = F.normalize(0.55 * F.normalize(o0.float(), dim=-1) + 0.45 * F.normalize(of.float(), dim=-1), dim=-1).cpu().numpy()
        if s2_img is None:
            s2_img = np.zeros((n, v.shape[1]), dtype=np.float32)
        s2_img[s:e] = v

    def enc_s2_txt(txts: list[str]) -> np.ndarray:
        chunks = []
        for s in range(0, len(txts), 128):
            tinp = s2_proc(text=txts[s:s + 128], return_tensors="pt", padding="max_length", truncation=True, max_length=64).to(dev)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tout = s2_model.get_text_features(**tinp)
                if not isinstance(tout, torch.Tensor): tout = tout.pooler_output
                chunks.append(F.normalize(tout.float(), dim=-1).cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32)

    s2_title = enc_s2_txt(meta_texts)
    s2_p72 = (s2_img @ enc_s2_txt(CULTURAL_PROMPTS_72).T) * 10.0
    del s2_model
    torch.cuda.empty_cache()

    # 2. ArtEmotion-Adapted AfroXLMR-Large Title Embeddings (1024D) + High-Res Spatial Quadrants (24x24 & 16x16)
    from transformers import AutoTokenizer
    ax_dir = str(ROOT / "experiments" / "st1_benchmark" / "checkpoints" / "enc_afroxlmr_large_ce_ft_ep6")
    print("[GPU1] Loading ArtEmotion-adapted AfroXLMR-Large for Title/Artist/Style embeddings & pooling 24x24/16x16 quadrants...", flush=True)
    ax_tok = AutoTokenizer.from_pretrained(ax_dir)
    ax_mod = AutoModel.from_pretrained(ax_dir, torch_dtype=torch.bfloat16).to(dev).eval()
    t_chunks = []
    for s in range(0, len(meta_texts), 128):
        tinp = ax_tok(meta_texts[s:s + 128], return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hs = ax_mod(**tinp).last_hidden_state.float()
            ms = tinp["attention_mask"].float().unsqueeze(-1)
            pooled = (hs * ms).sum(1) / ms.sum(1).clamp(min=1.0)
            t_chunks.append(F.normalize(pooled, dim=-1).cpu().numpy())
    sl_title = np.concatenate(t_chunks, axis=0).astype(np.float32)
    del ax_mod
    torch.cuda.empty_cache()

    _st1_new = ROOT / "experiments" / "ST1 - Cross-Cultural Emotion Prediction" / "cache"
    afr_dir = _st1_new if _st1_new.is_dir() else (ROOT / "experiments" / "st1_african_11" / "cache")
    idx_afr = base_st3.load_image_index(afr_dir / "image_index.json")
    ia = np.array([idx_afr[im] for im in all_images], dtype=np.int64)
    sl_p72 = s2_p72.copy()

    # Pool 24x24 SigLIP-Large576 patches into Center-Subject, Top-Sky, Bottom-Floor, Border & Peak-90%
    p576 = np.load(afr_dir / "siglip_large_patches576.npy", mmap_mode="r")
    sl_ctr, sl_top, sl_bot, sl_brd, sl_p90 = [np.zeros((n, 1024), dtype=np.float32) for _ in range(5)]
    border_mask = np.ones((24, 24), dtype=bool)
    border_mask[5:19, 5:19] = False
    for s in range(0, n, 128):
        e = min(n, s + 128)
        blk = np.asarray(p576[ia[s:e]], dtype=np.float32).reshape(-1, 24, 24, 1024)
        sl_ctr[s:e] = blk[:, 5:19, 5:19, :].mean(axis=(1, 2))
        sl_top[s:e] = blk[:, :8, :, :].mean(axis=(1, 2))
        sl_bot[s:e] = blk[:, 16:, :, :].mean(axis=(1, 2))
        sl_brd[s:e] = blk[:, border_mask, :].mean(axis=1)
        sl_p90[s:e] = np.percentile(blk.reshape(-1, 576, 1024), 90, axis=1)

    p256 = np.load(afr_dir / "dinov2_large_patches.npy", mmap_mode="r")
    dn_ctr, dn_top, dn_bot, dn_p90 = [np.zeros((n, 1024), dtype=np.float32) for _ in range(4)]
    for s in range(0, n, 128):
        e = min(n, s + 128)
        blk = np.asarray(p256[ia[s:e]], dtype=np.float32).reshape(-1, 16, 16, 1024)
        dn_ctr[s:e] = blk[:, 4:12, 4:12, :].mean(axis=(1, 2))
        dn_top[s:e] = blk[:, :5, :, :].mean(axis=(1, 2))
        dn_bot[s:e] = blk[:, 11:, :, :].mean(axis=(1, 2))
        dn_p90[s:e] = np.percentile(blk.reshape(-1, 256, 1024), 90, axis=1)

    print(f"[GPU1] Finished SigLIP-2 + SigLIP-L Text + Spatial Quadrants ({time.time() - t0:.1f}s)", flush=True)
    return {
        "siglip2_img": s2_img,
        "siglip2_title": s2_title,
        "siglip2_prompts72": s2_p72.astype(np.float32),
        "siglip_l_title": sl_title,
        "siglip_l_prompts72": sl_p72.astype(np.float32),
        "siglip_l_center": base_st3.l2_norm(sl_ctr),
        "siglip_l_top": base_st3.l2_norm(sl_top),
        "siglip_l_bot": base_st3.l2_norm(sl_bot),
        "siglip_l_border": base_st3.l2_norm(sl_brd),
        "siglip_l_p90": base_st3.l2_norm(sl_p90),
        "dinov2_l_center": base_st3.l2_norm(dn_ctr),
        "dinov2_l_top": base_st3.l2_norm(dn_top),
        "dinov2_l_bot": base_st3.l2_norm(dn_bot),
        "dinov2_l_p90": base_st3.l2_norm(dn_p90),
    }


def run_vlm_st1_shard(
    img_indices_slice: list[int],
    all_images: list[str],
    meta_texts: list[str],
    languages: list[str],
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate ST1-trained Decoy-Aware Qwen2.5-VL-3B-Instruct (strictly train-only!) across 28 languages."""
    t0 = time.time()
    dev = torch.device(device)
    vlm_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    bmk_dir = ROOT / "experiments" / "st1_benchmark"
    q_cache = torch.load(bmk_dir / "cache" / "qwen25vl_pre_merger_224.pt", map_location="cpu", weights_only=True)
    q_img_map = {str(nm).strip(): idx for idx, nm in enumerate(q_cache["unique_image_names"])}
    q_order = [q_img_map[all_images[i]] for i in img_indices_slice]
    patches_gpu = q_cache["pre_merger_patches"][q_order].to(dev, dtype=torch.bfloat16)  # [N_sub, 256, 1280]
    rev_idx = q_cache["reverse_indices"].long().to(dev)
    merger_init = q_cache["merger_init_state"]

    proc = AutoProcessor.from_pretrained(vlm_id)
    tok = proc.tokenizer
    img_pad_id = int(tok.convert_tokens_to_ids("<|image_pad|>"))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    emo_tok_ids = torch.tensor([int(tok.encode(e, add_special_tokens=False)[0]) for e in EMOTIONS_SORTED_ST1], dtype=torch.long, device=dev)

    base_vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        vlm_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(dev)
    v_cfg = base_vlm.config.vision_config
    merger = Qwen2_5_VLPatchMerger(dim=v_cfg.out_hidden_size, context_dim=v_cfg.hidden_size, spatial_merge_size=v_cfg.spatial_merge_size).float().to(dev)
    merger.load_state_dict(merger_init)
    base_vlm.model.visual.blocks = nn.ModuleList()
    base_vlm.model.visual.merger = nn.Identity()
    for p in base_vlm.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    vlm_peft = get_peft_model(base_vlm, lora_cfg)
    ckpt_pt = torch.load(bmk_dir / "checkpoints" / "vlm_qlora_qwen25vl_3b" / "best_qlora_and_merger.pt", map_location=dev, weights_only=True)
    merger_sd = {k.replace("merger.", ""): v for k, v in ckpt_pt.items() if k.startswith("merger.")}
    vlm_sd = {k[4:] if k.startswith("vlm.") else k: v.to(torch.bfloat16) for k, v in ckpt_pt.items() if "lora_" in k}
    merger.load_state_dict(merger_sd, strict=True)
    _, unexp = vlm_peft.load_state_dict(vlm_sd, strict=False)
    print(f"[{device}] Loaded native BF16 Qwen2.5-VL ST1 LoRA (unexp={len(unexp)})", flush=True)
    merger.eval(); vlm_peft.eval()

    prefix_ids = tok.encode(
        f"<|im_start|>system\n{VLM_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n<|vision_start|>" + ("<|image_pad|>" * 64) + "<|vision_end|>",
        add_special_tokens=False,
    )
    suffix_ids = tok.encode("\nEmotion:<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
    unit_grid = torch.tensor([[1, 16, 16]], dtype=torch.long, device=dev)

    n_sub, n_langs = len(img_indices_slice), len(languages)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        flat_p = patches_gpu.reshape(-1, patches_gpu.size(-1)).float()
        merged_all = merger(flat_p).view(n_sub, 64, -1)[:, rev_idx, :].to(torch.bfloat16)  # [N_sub, 64, 2048]

    def eval_prompts(body_list: list[str], pair_local_img: np.ndarray, extract_hidden: bool = False):
        enc = tok(body_list, add_special_tokens=False, truncation=True, max_length=48)["input_ids"]
        max_len = ((len(prefix_ids) + max(len(x) for x in enc) + len(suffix_ids) + 7) // 8) * 8
        N_tot = len(body_list)
        ids_arr = np.full((N_tot, max_len), pad_id, dtype=np.int64)
        msk_arr = np.zeros((N_tot, max_len), dtype=np.int64)
        for idx_r, b_ids in enumerate(enc):
            seq = prefix_ids + b_ids + suffix_ids
            st = max_len - len(seq)
            ids_arr[idx_r, st:] = seq
            msk_arr[idx_r, st:] = 1

        probs_out = np.zeros((N_tot, 8), dtype=np.float32)
        hid_out = np.zeros((N_tot, 2048), dtype=np.float32) if extract_hidden else None
        bs = 256
        for s in range(0, N_tot, bs):
            e = min(N_tot, s + bs)
            B = e - s
            b_ids_t = torch.as_tensor(ids_arr[s:e], dtype=torch.long, device=dev)
            b_msk_t = torch.as_tensor(msk_arr[s:e], dtype=torch.long, device=dev)
            b_mrg = merged_all[pair_local_img[s:e]]
            mm_type = (b_ids_t == img_pad_id).to(torch.int32)
            mm_out = {"image": BaseModelOutputWithPooling(pooler_output=(b_mrg.reshape(B * 64, -1),))}
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = vlm_peft(
                    input_ids=b_ids_t, attention_mask=b_msk_t, mm_token_type_ids=mm_type,
                    image_grid_thw=unit_grid.expand(B, 3), mm_encoder_outputs=mm_out,
                    logits_to_keep=1, output_hidden_states=extract_hidden, use_cache=False,
                )
                l8 = out.logits[:, -1, :][:, emo_tok_ids].float()
                probs_out[s:e] = F.softmax(l8, dim=-1).cpu().numpy()
                if extract_hidden:
                    hid_out[s:e] = F.normalize(out.hidden_states[-1][:, -1, :].float(), dim=-1).cpu().numpy()
        return probs_out, hid_out

    # Pass A: Painting-level Multimodal Hidden State (English summary query, 1 per painting)
    p_bodies = [f"Language: English\nCaption: {meta_texts[g_idx]}" for g_idx in img_indices_slice]
    _, hid_2048 = eval_prompts(p_bodies, np.arange(n_sub, dtype=np.int64), extract_hidden=True)

    # Pass B: All 28 Languages with Ellipsis Visual-Only Conditioning ("... ... ...")
    ell_bodies, ell_i = [], []
    ttl_bodies = []
    for loc_i, g_idx in enumerate(img_indices_slice):
        mt = meta_texts[g_idx]
        for lg in languages:
            ell_bodies.append(f"Language: {lg}\nCaption: ... ... ...")
            ttl_bodies.append(f"Language: {lg}\nCaption: {mt}")
            ell_i.append(loc_i)
    pair_i_arr = np.array(ell_i, dtype=np.int64)
    pr_ell, _ = eval_prompts(ell_bodies, pair_i_arr, extract_hidden=False)
    pr_ttl, _ = eval_prompts(ttl_bodies, pair_i_arr, extract_hidden=False)

    del vlm_peft, base_vlm, merger
    torch.cuda.empty_cache()
    print(f"[{device}] Finished Qwen2.5-VL ST1 28-Lang x 8-Emo Teacher on {n_sub} paintings ({time.time() - t0:.1f}s)", flush=True)
    return pr_ell.reshape(n_sub, n_langs, 8), pr_ttl.reshape(n_sub, n_langs, 8), hid_2048


def main():
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "annotations" / "artelingo28_train_val.csv")
    df["language"] = df["language"].astype(str).str.strip().replace(base_st3.LANG_FIX)
    df["image_name"] = df["image_name"].astype(str).str.strip()
    df["painting"] = df["painting"].astype(str).str.strip()
    dev_test = pd.read_csv(ROOT / "phase_inputs" / "dev" / "st3_test.csv")
    dev_test["language"] = dev_test["language"].astype(str).str.strip().replace(base_st3.LANG_FIX)
    dev_test["image"] = dev_test["image"].astype(str).str.strip()
    dev_test["painting"] = dev_test["painting"].astype(str).str.strip()

    all_images = sorted(set(df["image_name"]) | set(dev_test["image"]))
    languages = sorted(set(df[df["split"].str.strip() == "train"]["language"]) | set(dev_test["language"]))
    img_to_p = {**dict(zip(df["image_name"], df["painting"])), **dict(zip(dev_test["image"], dev_test["painting"]))}
    meta_texts = [parse_painting_metadata(im, img_to_p.get(im, im))[3] for im in all_images]
    n = len(all_images)
    p_clip = CACHE_DIR / "part_clip_l14.npz"
    p_sig2 = CACHE_DIR / "part_siglip2_quad.npz"

    print("[Precompute Phase A] CLIP-ViT-L/14 (cuda:0) + SigLIP-2 & Spatial Quadrants (cuda:1)...", flush=True)
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as ex:
        f0 = None if p_clip.exists() else ex.submit(run_gpu0_clip_large, all_images, meta_texts, "cuda:0")
        f1 = None if p_sig2.exists() else ex.submit(run_gpu1_siglip2_and_spatial_quadrants, all_images, meta_texts, "cuda:1")
        if f0 is not None:
            d0 = f0.result(); np.savez_compressed(p_clip, **d0)
        else:
            d0 = dict(np.load(p_clip))
        if f1 is not None:
            d1 = f1.result(); np.savez_compressed(p_sig2, **d1)
        else:
            d1 = dict(np.load(p_sig2))

    print("[Precompute Phase B] Native BF16 Qwen2.5-VL ST1 28-Lang Teacher across ALL 4x L40S GPUs...", flush=True)
    cuts = [0, n // 4, n // 2, (3 * n) // 4, n]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as ex:
        vfuts = [
            ex.submit(run_vlm_st1_shard, list(range(cuts[g], cuts[g + 1])), all_images, meta_texts, languages, f"cuda:{g}")
            for g in range(4)
        ]
        vres = [f.result() for f in vfuts]

    vlm_ell = np.concatenate([r[0] for r in vres], axis=0)
    vlm_ttl = np.concatenate([r[1] for r in vres], axis=0)
    vlm_hid = np.concatenate([r[2] for r in vres], axis=0)
    vlm_pos_ell = vlm_ell[..., POS_MASK_ST1].sum(axis=-1).astype(np.float32)
    vlm_pos_ttl = vlm_ttl[..., POS_MASK_ST1].sum(axis=-1).astype(np.float32)

    payload = {
        "images": np.array(all_images),
        "languages": np.array(languages),
        "meta_texts": np.array(meta_texts),
        **d0,
        **d1,
        "vlm_st1_emo8_ellipsis": vlm_ell.astype(np.float32),
        "vlm_st1_emo8_title": vlm_ttl.astype(np.float32),
        "vlm_st1_pos_ellipsis": vlm_pos_ell,
        "vlm_st1_pos_title": vlm_pos_ttl,
        "qwen25vl_mm_hid2048": vlm_hid.astype(np.float32),
    }
    np.savez_compressed(OUT_CACHE, **payload)
    print(f"[Done] Saved {OUT_CACHE} ({OUT_CACHE.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
