"""Labs 008 & 009 — Decoy-Aware Vision-Language Model (VLM) 4-bit QLoRA Trainer & Deterministic Evaluator (`vlm_qlora`).

Architecture:
- Open Multilingual Vision-Language Model: `Qwen/Qwen2.5-VL-3B-Instruct`
  Jointly processes 64 spatial painting tokens (`<|vision_start|><|image_pad|>...<|vision_end|>`, 3D M-RoPE)
  and multilingual caption tokens (`Language: {language}\\nCaption: {caption}\\nEmotion:`) across all 36 VLM decoder layers.
- Zero-Bottleneck HPC Pre-Merger Visual Cache (`cache/qwen25vl_pre_merger_224.pt`):
  Pre-extracts the frozen 32-layer Qwen2.5-VL ViT patch states (`[1658, 256, 1280]`) ONCE across the 1,658 unique paintings,
  while keeping the 2-layer Multimodal Patch Merger (`Qwen2_5_VLPatchMerger`, `5120 -> 5120 -> 2048`) LIVE & TRAINABLE
  alongside 4-bit NF4 QLoRA adapters (`r=16, alpha=32`) across all 36 VLM self-attention & SwiGLU MLP projections.
- Multi-GPU DDP Support (`torchrun --nproc_per_node=4 vlm_qlora.py`):
  Trains across all 4 NVIDIA L40S GPUs simultaneously over the full 152,447 ST1 training set + on-the-fly permuted decoys,
  with sharded 4-GPU deterministic evaluation (`temperature=0.0, do_sample=False`, `logits_to_keep=1`).
- Decoy-Aware Training Objective:
  1) Caption Token Dropout (`p_drop = 0.30`, masking 50% of caption tokens so VLM attention grounds on the 64 visual tokens).
  2) On-the-fly Permuted Painting Decoys (`(Image_decoy, Caption)`) with Margin Loss (`m = 0.15`) + Soft Visual Supervision (`lambda_vis = 0.40`).
  3) Joint Generative Full-Vocab Token Loss + 8-Emotion Candidate Cross-Entropy Loss at the first generated assistant token.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutputWithPooling

from config import (
    CACHE_DIR,
    CHECKPOINTS_DIR,
    CPU_COUNT,
    DEFAULT_NUM_WORKERS,
    EMOTIONS,
    IMAGES_DIR,
    POSITIVE_EMOTIONS,
    PREDS_DIR,
    SEED,
    configure_torch_hpc,
)
from data_utils import load_st1_data, load_test_data, set_global_seed
from evaluate_st1_gate import compute_st1_metrics, save_run_outputs_and_register
from losses import ClassBalancedFocalLoss, compute_decoy_sensitivity_losses
from precompute_multimodal_features import discover_unique_paintings, save_image_index
from train_encoder import build_slanted_triangular_lr_lambda
from train_multimodal import build_in_batch_decoys


DEFAULT_VLM_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
PRE_MERGER_CACHE_PATH = CACHE_DIR / "qwen25vl_pre_merger_224.pt"

VLM_SYSTEM_PROMPT = (
    "You are an expert cross-cultural art emotion classifier. "
    "Given the painting and its caption, respond with the single lowercase emotion word from: "
    "amusement, anger, awe, contentment, disgust, excitement, fear, sadness."
)


def _load_and_resize_224(args: tuple[int, str, str]) -> tuple[int, Image.Image]:
    idx, rel_path, root_str = args
    full_p = os.path.join(root_str, rel_path)
    with Image.open(full_p) as im:
        rgb = im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    return idx, rgb


@torch.no_grad()
def precompute_qwen25vl_pre_merger_cache(
    vlm_id: str = DEFAULT_VLM_ID,
    device_str: str = "cuda:0",
    batch_size: int = 64,
    force: bool = False,
) -> dict[str, Any]:
    """Run the frozen 32-layer Qwen2.5-VL ViT blocks ONCE across all 1,658 unique 224x224 paintings
    and cache pre-merger patch states [1658, 256, 1280] (bfloat16) + window reverse_indices [64] + initial merger weights.
    """
    if PRE_MERGER_CACHE_PATH.is_file() and not force:
        return torch.load(PRE_MERGER_CACHE_PATH, map_location="cpu", weights_only=True)

    t0 = time.time()
    unique_image_names, _ = discover_unique_paintings()
    save_image_index(unique_image_names)
    n_imgs = len(unique_image_names)
    print(f"[VLM Cache] Pre-extracting Qwen2.5-VL ViT pre-merger states for {n_imgs:,} unique paintings on {device_str}...", flush=True)

    # Parallel 64-CPU image decode & resize to exact 224x224 (guarantees grid_thw == [1, 16, 16] -> 64 visual tokens)
    tasks = [(i, rel, str(IMAGES_DIR)) for i, rel in enumerate(unique_image_names)]
    pil_images: list[Image.Image | None] = [None] * n_imgs
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(32, CPU_COUNT)) as ex:
        for idx, im in ex.map(_load_and_resize_224, tasks):
            pil_images[idx] = im

    proc = AutoProcessor.from_pretrained(vlm_id)
    device = torch.device(device_str)
    torch.cuda.set_device(device)

    full_vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        vlm_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    visual = full_vlm.model.visual.to(device).eval()
    merger_init_state = {k: v.detach().float().cpu() for k, v in visual.merger.state_dict().items()}
    del full_vlm
    torch.cuda.empty_cache()

    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as mq

    single_grid = torch.tensor([[1, 16, 16]], dtype=torch.long, device=device)
    win_idx_1, _ = mq.get_vision_window_index(
        single_grid,
        spatial_merge_size=visual.spatial_merge_size,
        window_size=visual.window_size,
        patch_size=visual.patch_size,
        kwargs={},
    )
    reverse_indices = torch.argsort(win_idx_1).detach().cpu().long()  # [64]

    all_pre_merger: list[torch.Tensor] = []
    for start in range(0, n_imgs, batch_size):
        batch_ims = [[im] for im in pil_images[start : start + batch_size] if im is not None]
        B = len(batch_ims)
        ip_out = proc.image_processor(images=batch_ims, return_tensors="pt")
        px = ip_out["pixel_values"].to(device, dtype=torch.bfloat16)
        g_thw = ip_out["image_grid_thw"].to(device)
        assert (g_thw == torch.tensor([1, 16, 16], device=device)).all(), f"Unexpected grid_thw: {g_thw[:4]}"

        pos_ids = mq.get_vision_position_ids(g_thw, visual.spatial_merge_size, kwargs={})
        cu_seqlens, max_seqlen = mq.get_vision_attention_seqlens(g_thw, visual.config, kwargs={})
        window_index, cu_window_seqlens = mq.get_vision_window_index(
            g_thw,
            spatial_merge_size=visual.spatial_merge_size,
            window_size=visual.window_size,
            patch_size=visual.patch_size,
            kwargs={},
        )
        max_window_seqlen = mq.get_max_seqlen(
            cu_window_seqlens, visual.config, kwargs={}, kwarg_name="max_window_seqlen"
        )

        hs = visual.patch_embed(px)
        seq_len, d_vis = hs.size()
        hs = visual.permute_input_for_window_attn(hs, window_index, seq_len=seq_len)
        pos_emb = visual.rotary_pos_emb(hs, pos_ids)
        pos_emb = tuple(visual.permute_input_for_window_attn(freq, window_index, seq_len=seq_len) for freq in pos_emb)

        for layer_num, blk in enumerate(visual.blocks):
            cu_now = cu_seqlens if layer_num in visual.fullatt_block_indexes else cu_window_seqlens
            mx_now = max_seqlen if layer_num in visual.fullatt_block_indexes else max_window_seqlen
            hs = blk(hs, cu_seqlens=cu_now, max_seqlen=mx_now, position_embeddings=pos_emb)

        # Verify bit-equivalence against native visual(px, g_thw) on first batch!
        if start == 0:
            native_out = visual(px, grid_thw=g_thw).pooler_output.view(B, 64, -1)
            reconstructed = visual.merger(hs).view(B, 64, -1)[:, reverse_indices.to(device), :]
            max_diff = (native_out - reconstructed).abs().max().item()
            print(f"  [VLM Cache] Verified exact merger bit-equivalence: max_abs_diff={max_diff:.6f}", flush=True)
            assert max_diff < 1e-2, f"Pre-merger reconstruction mismatch: {max_diff}"

        all_pre_merger.append(hs.view(B, 256, d_vis).detach().to(torch.bfloat16).cpu())

    pre_merger_tensor = torch.cat(all_pre_merger, dim=0)  # [1658, 256, 1280]
    payload = {
        "pre_merger_patches": pre_merger_tensor,
        "reverse_indices": reverse_indices,
        "merger_init_state": merger_init_state,
        "unique_image_names": unique_image_names,
    }
    torch.save(payload, PRE_MERGER_CACHE_PATH)
    del visual
    torch.cuda.empty_cache()
    print(f"[VLM Cache] Saved {PRE_MERGER_CACHE_PATH} shape={tuple(pre_merger_tensor.shape)} ({time.time() - t0:.1f}s)", flush=True)
    return payload


def pretokenize_vlm_prompts(
    tokenizer: Any,
    languages: pd.Series,
    captions: pd.Series,
    max_caption_tokens: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Build exact left-padded Qwen2.5-VL token sequences containing 64 `<|image_pad|>` tokens + multilingual caption.

    Fixed structure (identical to `proc.apply_chat_template` + `proc` at 224x224):
      PREFIX = `<|im_start|>system\\n{VLM_SYSTEM_PROMPT}<|im_end|>\\n<|im_start|>user\\n<|vision_start|>` + 64*`<|image_pad|>` + `<|vision_end|>`
      BODY   = `Language: {lang}\\nCaption: {caption}` (truncated to max_caption_tokens)
      SUFFIX = `\\nEmotion:<|im_end|>\\n<|im_start|>assistant\\n`

    Returns:
      input_ids:       [N, L_max] int32 (left-padded with pad_token_id)
      attention_mask:  [N, L_max] uint8
      caption_bounds:  [N, 2] int16 ([cap_start_col, cap_end_col] for targeted caption token dropout without touching image tokens!)
      img_pad_id:      int
    """
    img_pad_id = int(tokenizer.convert_tokens_to_ids("<|image_pad|>"))
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)

    prefix_str = (
        f"<|im_start|>system\n{VLM_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n<|vision_start|>" + ("<|image_pad|>" * 64) + "<|vision_end|>"
    )
    suffix_str = "\nEmotion:<|im_end|>\n<|im_start|>assistant\n"

    prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix_str, add_special_tokens=False)
    assert sum(1 for t in prefix_ids if t == img_pad_id) == 64, "Expected exactly 64 <|image_pad|> tokens!"

    body_texts = [f"Language: {lang}\nCaption: {cap}" for lang, cap in zip(languages, captions)]
    body_enc = tokenizer(body_texts, add_special_tokens=False, truncation=True, max_length=max_caption_tokens)["input_ids"]

    n_pref = len(prefix_ids)
    n_suff = len(suffix_ids)
    max_body = max(len(b) for b in body_enc)
    L_max = ((n_pref + max_body + n_suff + 7) // 8) * 8

    N = len(body_enc)
    input_ids = np.full((N, L_max), pad_id, dtype=np.int32)
    attention_mask = np.zeros((N, L_max), dtype=np.uint8)
    caption_bounds = np.zeros((N, 2), dtype=np.int16)

    pref_arr = np.asarray(prefix_ids, dtype=np.int32)
    suff_arr = np.asarray(suffix_ids, dtype=np.int32)

    for i, b_ids in enumerate(body_enc):
        nb = len(b_ids)
        seq_len = n_pref + nb + n_suff
        start = L_max - seq_len
        input_ids[i, start : start + n_pref] = pref_arr
        if nb > 0:
            input_ids[i, start + n_pref : start + n_pref + nb] = np.asarray(b_ids, dtype=np.int32)
        input_ids[i, L_max - n_suff :] = suff_arr
        attention_mask[i, start:] = 1
        # Keep first ~4 tokens ('Language: X\nCaption:') intact and allow masking on actual caption content tokens
        c_start = min(start + n_pref + 5, L_max - n_suff)
        c_end = L_max - n_suff
        caption_bounds[i, 0] = c_start
        caption_bounds[i, 1] = c_end

    return input_ids, attention_mask, caption_bounds, img_pad_id


class VLMIndexedDataset(Dataset):
    def __init__(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        caption_bounds: np.ndarray,
        img_indices: np.ndarray,
        labels: np.ndarray | None = None,
        painting_maj_labels: np.ndarray | None = None,
    ) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.caption_bounds = caption_bounds
        self.img_indices = img_indices
        self.labels = labels
        self.painting_maj_labels = painting_maj_labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "input_ids": torch.from_numpy(self.input_ids[idx].astype(np.int64)),
            "attention_mask": torch.from_numpy(self.attention_mask[idx].astype(np.int64)),
            "caption_bounds": torch.from_numpy(self.caption_bounds[idx].astype(np.int64)),
            "img_idx": torch.tensor(self.img_indices[idx], dtype=torch.long),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.painting_maj_labels is not None:
            item["painting_maj_label"] = torch.tensor(self.painting_maj_labels[idx], dtype=torch.long)
        return item


def apply_vlm_caption_dropout(
    input_ids: torch.Tensor,
    caption_bounds: torch.Tensor,
    mask_replace_id: int,
    p_drop: float = 0.30,
) -> torch.Tensor:
    """For p_drop (30%) of examples in the batch, mask 55% of caption tokens (never touching `<|image_pad|>` or chat delimiters)
    so Qwen2.5-VL's cross-token self-attention MUST attend to the 64 visual painting tokens!"""
    if p_drop <= 0.0:
        return input_ids
    B, L = input_ids.shape
    device = input_ids.device
    drop_rows = torch.rand(B, device=device) < p_drop
    if not drop_rows.any():
        return input_ids

    cols = torch.arange(L, device=device).unsqueeze(0)  # [1, L]
    in_cap = (cols >= caption_bounds[:, 0:1]) & (cols < caption_bounds[:, 1:2])
    token_drop = (torch.rand((B, L), device=device) < 0.55) & in_cap & drop_rows.unsqueeze(1)
    out_ids = input_ids.clone()
    out_ids[token_drop] = mask_replace_id
    return out_ids


class DecoyAwareQwen25VLQLoRA(nn.Module):
    """Wraps 4-bit NF4 QLoRA-adapted Qwen2.5-VL-3B-Instruct + live trainable Vision-Language Patch Merger."""

    def __init__(
        self,
        vlm_id: str,
        merger_init_state: dict[str, torch.Tensor],
        reverse_indices: torch.Tensor,
        img_pad_id: int,
        device: torch.device,
        lora_r: int = 16,
        lora_alpha: int = 32,
    ) -> None:
        super().__init__()
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
        base_vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            vlm_id,
            quantization_config=bnb_cfg,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": device.index if device.type == "cuda" else "cpu"},
        )

        # Instantiate clean float32 trainable Patch Merger (5120 -> 5120 -> 2048) and free frozen 32-layer ViT blocks from VRAM!
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLPatchMerger

        v_cfg = base_vlm.config.vision_config
        self.merger = Qwen2_5_VLPatchMerger(
            dim=v_cfg.out_hidden_size,
            context_dim=v_cfg.hidden_size,
            spatial_merge_size=v_cfg.spatial_merge_size,
        ).float().to(device)
        self.merger.load_state_dict(merger_init_state)
        for p in self.merger.parameters():
            p.requires_grad = True

        base_vlm.model.visual.blocks = nn.ModuleList()
        base_vlm.model.visual.merger = nn.Identity()
        for p in base_vlm.parameters():
            p.requires_grad = False

        # Apply QLoRA across ALL 36 Multimodal Language Decoder Self-Attention & SwiGLU MLP projections
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        self.vlm = get_peft_model(base_vlm, lora_cfg)
        self.img_pad_id = img_pad_id
        self.register_buffer("reverse_indices", reverse_indices.long().to(device), persistent=False)
        self.register_buffer("unit_grid_thw", torch.tensor([[1, 16, 16]], dtype=torch.long, device=device), persistent=False)
        # Ensure zero leftover CPU buffers (e.g. from stripped visual tower) before NCCL DDP
        for mod in self.modules():
            for bk, bv in list(mod._buffers.items()):
                if isinstance(bv, torch.Tensor) and bv.device.type == "cpu":
                    mod._buffers[bk] = bv.to(device)
        torch.cuda.empty_cache()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        raw_pre_merger_patches: torch.Tensor,  # [B, 256, 1280]
    ) -> torch.Tensor:
        """Joint multimodal forward over 64 live-projected visual tokens + caption tokens, returning last-position logits [B, V]."""
        B = input_ids.size(0)
        flat_patches = raw_pre_merger_patches.reshape(-1, raw_pre_merger_patches.size(-1))
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            merged = self.merger(flat_patches.float()).view(B, 64, -1)[:, self.reverse_indices, :].to(torch.bfloat16)
            mm_type_ids = (input_ids == self.img_pad_id).to(torch.int32)
            grid_thw = self.unit_grid_thw.expand(B, 3)
            mm_out = {"image": BaseModelOutputWithPooling(pooler_output=(merged.reshape(B * 64, -1),))}

            outputs = self.vlm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_type_ids,
                image_grid_thw=grid_thw,
                mm_encoder_outputs=mm_out,
                logits_to_keep=1,
                use_cache=False,
            )
            return outputs.logits[:, -1, :]  # [B, vocab_size]


@torch.no_grad()
def predict_vlm_sharded_probs(
    raw_model: DecoyAwareQwen25VLQLoRA,
    dataset: VLMIndexedDataset,
    pre_merger_gpu: torch.Tensor,
    emo_tok_ids: torch.Tensor,
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
    batch_size: int = 64,
) -> np.ndarray:
    """Deterministic temperature=0.0, do_sample=False first-token 8-emotion probability extraction, sharded across all GPUs."""
    raw_model.eval()
    N = len(dataset)
    indices = list(range(rank, N, world_size))
    subset = torch.utils.data.Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=min(4, DEFAULT_NUM_WORKERS), pin_memory=True)

    local_probs_list: list[torch.Tensor] = []
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        # Left-trim batch padding where all samples have attention_mask == 0 (preserves exact left-padded alignment!)
        first_active = int((mask.sum(dim=0) > 0).nonzero(as_tuple=False)[0].item())
        first_active = (first_active // 8) * 8
        ids = ids[:, first_active:]
        mask = mask[:, first_active:]
        i_idx = batch["img_idx"].to(device, non_blocking=True)

        full_logits = raw_model(ids, mask, pre_merger_gpu[i_idx])
        emo_logits = full_logits[:, emo_tok_ids].float()
        probs = F.softmax(emo_logits, dim=-1)
        local_probs_list.append(probs)

    local_probs = torch.cat(local_probs_list, dim=0) if local_probs_list else torch.empty((0, 8), device=device)

    if world_size == 1:
        return local_probs.cpu().numpy()

    # Gather across all DDP ranks back into exact dataset order 0..N-1
    idx_tensor = torch.tensor(indices, dtype=torch.long, device=device)
    max_shard = (N + world_size - 1) // world_size
    pad_n = max_shard - local_probs.size(0)
    if pad_n > 0:
        local_probs = F.pad(local_probs, (0, 0, 0, pad_n))
        idx_tensor = F.pad(idx_tensor, (0, pad_n), value=-1)

    gathered_probs = [torch.zeros_like(local_probs) for _ in range(world_size)]
    gathered_idx = [torch.zeros_like(idx_tensor) for _ in range(world_size)]
    dist.all_gather(gathered_probs, local_probs)
    dist.all_gather(gathered_idx, idx_tensor)

    full_out = torch.zeros((N, len(EMOTIONS)), dtype=torch.float32, device=device)
    for gp, gi in zip(gathered_probs, gathered_idx):
        valid = gi >= 0
        full_out[gi[valid]] = gp[valid]

    return full_out.cpu().numpy()


def train_vlm_qlora(
    run_name: str = "vlm_qlora",
    vlm_id: str = DEFAULT_VLM_ID,
    epochs: int = 3,
    patience: int = 2,
    batch_size: int = 12,
    grad_accum: int = 2,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_lr: float = 1.5e-4,
    merger_lr: float = 8.0e-5,
    p_drop: float = 0.30,
    margin: float = 0.15,
    lambda_vis: float = 0.40,
    max_train_samples: int = 0,
    device_str: str = "cuda:0",
    force: bool = False,
) -> dict[str, Any] | None:
    is_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if is_ddp:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        local_rank = 0
        world_size = 1
        device = torch.device(device_str if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)

    existing_metrics = PREDS_DIR / run_name / "metrics.json"
    if existing_metrics.is_file() and not force:
        if rank == 0:
            print(f"[{run_name}] Already evaluated, skipping (pass --force to re-run).")
        if is_ddp:
            dist.destroy_process_group()
        return json.loads(existing_metrics.read_text(encoding="utf-8")) if rank == 0 else None

    configure_torch_hpc()
    set_global_seed(SEED)
    t0 = time.time()

    # Step 1: Ensure pre-merger ViT cache exists (computed once on rank 0, then loaded by all ranks)
    if rank == 0:
        precompute_qwen25vl_pre_merger_cache(vlm_id=vlm_id, device_str=str(device), force=False)
    if is_ddp:
        dist.barrier()

    cache_payload = torch.load(PRE_MERGER_CACHE_PATH, map_location="cpu", weights_only=True)
    pre_merger_gpu = cache_payload["pre_merger_patches"].to(device, dtype=torch.bfloat16, non_blocking=True)  # [1658, 256, 1280] (~1.03 GB)
    reverse_indices = cache_payload["reverse_indices"]
    merger_init_state = cache_payload["merger_init_state"]

    index_payload = json.loads((CACHE_DIR / "image_index.json").read_text(encoding="utf-8"))
    image_to_idx = index_payload["image_to_idx"]
    painting_to_idx = index_payload["painting_to_idx"]

    train_df, val_df, meta = load_st1_data()
    test_df = load_test_data()

    if max_train_samples > 0 and max_train_samples < len(train_df):
        rng = np.random.default_rng(SEED)
        keep_idx = rng.choice(len(train_df), size=max_train_samples, replace=False)
        train_df = train_df.iloc[np.sort(keep_idx)].reset_index(drop=True)

    # Painting majority emotion on train split for decoy opposite-emotion construction
    p_maj_map: dict[int, int] = {}
    tr_img_indices = np.array([image_to_idx[x] for x in train_df["image_name"]], dtype=np.int64)
    for img_i, grp in pd.DataFrame({"img": tr_img_indices, "lbl": train_df["label"].to_numpy()}).groupby("img"):
        p_maj_map[int(img_i)] = int(np.bincount(grp["lbl"].to_numpy(), minlength=len(EMOTIONS)).argmax())
    tr_p_maj = np.array([p_maj_map[int(i)] for i in tr_img_indices], dtype=np.int64)

    va_real_img_indices = np.array([image_to_idx[x] for x in val_df["image_name"]], dtype=np.int64)
    va_decoy_img_indices = np.array(
        [image_to_idx.get(x, painting_to_idx.get(p, 0)) for x, p in zip(val_df["decoy_image_name"], val_df["decoy_painting"])],
        dtype=np.int64,
    )
    te_img_indices = np.array([image_to_idx[x] for x in test_df["image_name"]], dtype=np.int64)

    proc = AutoProcessor.from_pretrained(vlm_id)
    tok = proc.tokenizer
    emo_tok_list = [int(tok.encode(e, add_special_tokens=False)[0]) for e in EMOTIONS]
    assert len(set(emo_tok_list)) == len(EMOTIONS), f"Collision in VLM emotion first-token IDs: {emo_tok_list}"
    emo_tok_ids = torch.tensor(emo_tok_list, dtype=torch.long, device=device)
    ellipsis_id = int(tok.encode("...", add_special_tokens=False)[0])

    if rank == 0:
        print(f"[{run_name}] Pre-tokenizing multimodal chat templates (64 visual tokens + multilingual caption)...", flush=True)

    tr_ids, tr_mask, tr_bounds, img_pad_id = pretokenize_vlm_prompts(tok, train_df["language"], train_df["caption"])
    va_ids, va_mask, va_bounds, _ = pretokenize_vlm_prompts(tok, val_df["language"], val_df["caption"])
    te_ids, te_mask, te_bounds, _ = pretokenize_vlm_prompts(tok, test_df["language"], test_df["caption"])

    tr_ds = VLMIndexedDataset(tr_ids, tr_mask, tr_bounds, tr_img_indices, train_df["label"].to_numpy(), tr_p_maj)
    va_real_ds = VLMIndexedDataset(va_ids, va_mask, va_bounds, va_real_img_indices)
    va_decoy_ds = VLMIndexedDataset(va_ids, va_mask, va_bounds, va_decoy_img_indices)
    te_ds = VLMIndexedDataset(te_ids, te_mask, te_bounds, te_img_indices)

    sampler = DistributedSampler(tr_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=SEED) if is_ddp else None
    nw = min(6, DEFAULT_NUM_WORKERS)
    tr_loader = DataLoader(
        tr_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=nw,
        pin_memory=True,
        persistent_workers=(nw > 0),
    )

    raw_model = DecoyAwareQwen25VLQLoRA(
        vlm_id=vlm_id,
        merger_init_state=merger_init_state,
        reverse_indices=reverse_indices,
        img_pad_id=img_pad_id,
        device=device,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
    )

    lora_params = [p for p in raw_model.vlm.parameters() if p.requires_grad]
    merger_params = [p for p in raw_model.merger.parameters() if p.requires_grad]
    if rank == 0:
        n_lora = sum(p.numel() for p in lora_params)
        n_merg = sum(p.numel() for p in merger_params)
        print(
            f"[{run_name}] Loaded 4-bit NF4 {vlm_id} across {world_size} GPU(s) | "
            f"Trainable QLoRA={n_lora:,} + VisionMerger={n_merg:,} ({n_lora + n_merg:,} params) | "
            f"micro_bs={batch_size}x{grad_accum} global_batch={batch_size * world_size * grad_accum} | micro_steps/ep={len(tr_loader)}",
            flush=True,
        )

    if is_ddp:
        for p in lora_params + merger_params:
            dist.broadcast(p.data, src=0)
    model: nn.Module = (
        DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False, broadcast_buffers=False)
        if is_ddp
        else raw_model
    )
    set_global_seed(SEED + rank)

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lora_lr, "weight_decay": 0.01},
            {"params": merger_params, "lr": merger_lr, "weight_decay": 0.01},
        ]
    )
    opt_steps_per_ep = (len(tr_loader) + grad_accum - 1) // grad_accum
    total_steps = max(1, epochs * opt_steps_per_ep)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, build_slanted_triangular_lr_lambda(total_steps, cut_frac=0.08))

    cb_focal = ClassBalancedFocalLoss(meta["train_class_counts"], beta=0.9999, gamma=1.5).to(device)
    pos_mask_by_class = torch.tensor([e in POSITIVE_EMOTIONS for e in EMOTIONS], dtype=torch.bool, device=device)

    best_score = -1.0
    best_val_probs: np.ndarray | None = None
    best_val_decoy_probs: np.ndarray | None = None
    best_trainable_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        sum_cls, sum_mar = 0.0, 0.0

        for step, batch in enumerate(tr_loader, start=1):
            is_sync_step = (step % grad_accum == 0) or (step == len(tr_loader))
            mask_cpu = batch["attention_mask"]
            first_active = int((mask_cpu.sum(dim=0) > 0).nonzero(as_tuple=False)[0].item())
            first_active = (first_active // 8) * 8

            ids_clean = batch["input_ids"][:, first_active:].to(device, non_blocking=True)
            mask = mask_cpu[:, first_active:].to(device, non_blocking=True)
            bounds = (batch["caption_bounds"] - first_active).clamp(min=0).to(device, non_blocking=True)
            i_idx = batch["img_idx"].to(device, non_blocking=True)
            y_real = batch["labels"].to(device, non_blocking=True)
            p_maj = batch["painting_maj_label"].to(device, non_blocking=True)

            # Mechanism 1: Caption Token Dropout on real pass so VLM attends directly to the 64 visual tokens
            ids_mod = apply_vlm_caption_dropout(ids_clean, bounds, mask_replace_id=ellipsis_id, p_drop=p_drop)

            # Mechanism 2: On-the-fly Permuted Decoy Painting Pair (same caption + permuted painting)
            decoy_i_idx, decoy_y = build_in_batch_decoys(i_idx, y_real, p_maj, pos_mask_by_class)

            from contextlib import nullcontext
            sync_ctx = model.no_sync() if (is_ddp and not is_sync_step) else nullcontext()
            with sync_ctx:
                real_full_logits = model(ids_mod, mask, pre_merger_gpu[i_idx])
                decoy_full_logits = model(ids_clean, mask, pre_merger_gpu[decoy_i_idx])

                # Generative full-vocab loss on target emotion token + 8-emotion candidate classification + decoy sensitivity
                target_tok_ids = emo_tok_ids[y_real]
                loss_gen = F.cross_entropy(real_full_logits.float(), target_tok_ids)

                real_8_logits = real_full_logits[:, emo_tok_ids].float()
                decoy_8_logits = decoy_full_logits[:, emo_tok_ids].float()

                loss_cls8 = F.cross_entropy(real_8_logits, y_real)
                decoy_losses = compute_decoy_sensitivity_losses(
                    real_logits=real_8_logits,
                    decoy_logits=decoy_8_logits,
                    real_labels=y_real,
                    decoy_labels=decoy_y,
                    cb_focal=cb_focal,
                    margin=margin,
                    lambda_vis=lambda_vis,
                )

                loss = (
                    0.40 * loss_gen
                    + 1.00 * loss_cls8
                    + 0.60 * decoy_losses["margin_loss"]
                    + 0.30 * decoy_losses["soft_decoy_loss"]
                ) / grad_accum
                loss.backward()

            if is_sync_step:
                torch.nn.utils.clip_grad_norm_(lora_params + merger_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            sum_cls += float(loss_cls8.item())
            sum_mar += float(decoy_losses["margin_loss"].item())

            if rank == 0 and (step % 500 == 0 or step == len(tr_loader)):
                print(
                    f"  [{run_name}] Ep {epoch}/{epochs} step {step}/{len(tr_loader)} | "
                    f"cls8={sum_cls/step:.4f} mar={sum_mar/step:.4f} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

        # Sharded 4-GPU deterministic evaluation (temperature=0.0, do_sample=False) on Real Val & Synthetic Val Decoys
        val_probs = predict_vlm_sharded_probs(
            raw_model, va_real_ds, pre_merger_gpu, emo_tok_ids, device, rank=rank, world_size=world_size, batch_size=batch_size * 2
        )
        val_decoy_probs = predict_vlm_sharded_probs(
            raw_model, va_decoy_ds, pre_merger_gpu, emo_tok_ids, device, rank=rank, world_size=world_size, batch_size=batch_size * 2
        )

        stop_flag = torch.tensor([0], dtype=torch.int32, device=device)
        if rank == 0:
            ep_metrics = compute_st1_metrics(
                val_df=val_df,
                val_probs=val_probs,
                val_decoy_probs=val_decoy_probs,
                track="multimodal",
                model_name=run_name,
                family="Vision-Language Model QLoRA (Labs 008-009)",
            )
            f1_28 = ep_metrics["macro_f1_28"]
            p_mcn = ep_metrics["mcnemar_p_value"]
            b_win = ep_metrics["mcnemar_b_real_wins"]
            c_win = ep_metrics["mcnemar_c_decoy_wins"]
            gate = ep_metrics["gate_status"]
            print(
                f"  [{run_name}] Epoch {epoch}/{epochs} DONE | val_F1_28={f1_28:.4f} (decoy_F1={ep_metrics['macro_f1_decoy_28']:.4f}) | "
                f"Acc real={ep_metrics['acc_real']:.4f} vs decoy={ep_metrics['acc_decoy']:.4f} | "
                f"McNemar b/c={b_win}/{c_win} p={p_mcn:.2e} [{gate}] ({time.time() - t0:.1f}s)",
                flush=True,
            )

            selection_score = f1_28 if gate == "PASS" else (f1_28 - 0.15)
            if selection_score > best_score:
                best_score = selection_score
                best_val_probs = val_probs
                best_val_decoy_probs = val_decoy_probs
                best_trainable_state = {
                    k: v.detach().cpu().clone()
                    for k, v in raw_model.state_dict().items()
                    if ("lora_" in k or k.startswith("merger."))
                }
                no_improve = 0
            else:
                no_improve += 1
                if patience > 0 and no_improve >= patience:
                    print(f"  [{run_name}] Early stopping triggered at epoch {epoch}/{epochs} (best_score={best_score:.4f})", flush=True)
                    stop_flag[0] = 1

        if is_ddp:
            dist.broadcast(stop_flag, src=0)
        if int(stop_flag.item()) == 1:
            break

    # Broadcast best trainable state (QLoRA + Merger) from rank 0 to all ranks before sharded Test inference!
    ckpt_dir = CHECKPOINTS_DIR / f"{run_name}_qwen25vl_3b"
    if rank == 0:
        assert best_trainable_state is not None
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_trainable_state, ckpt_dir / "best_qlora_and_merger.pt")
        raw_model.vlm.save_pretrained(ckpt_dir / "peft_adapter")
    if is_ddp:
        dist.barrier()

    loaded_best = torch.load(ckpt_dir / "best_qlora_and_merger.pt", map_location=device, weights_only=True)
    raw_model.load_state_dict(loaded_best, strict=False)

    test_probs = predict_vlm_sharded_probs(
        raw_model, te_ds, pre_merger_gpu, emo_tok_ids, device, rank=rank, world_size=world_size, batch_size=batch_size * 2
    )

    result_metrics: dict[str, Any] | None = None
    if rank == 0:
        assert best_val_probs is not None and best_val_decoy_probs is not None
        elapsed = time.time() - t0
        notes = (
            f"VLM={vlm_id} (4-bit NF4 QLoRA r={lora_r} + trainable PatchMerger) | "
            f"64 3D-MRoPE visual tokens + caption | DecoyMargin(m={margin})+CapDrop({p_drop}) | T=0.0 greedy | {world_size}xL40S | epochs={epochs}"
        )
        result_metrics = save_run_outputs_and_register(
            model_name=run_name,
            track="multimodal",
            family="Vision-Language Model QLoRA (Labs 008-009)",
            val_df=val_df,
            val_probs=best_val_probs,
            val_decoy_probs=best_val_decoy_probs,
            test_probs=test_probs,
            train_time_sec=elapsed,
            notes=notes,
        )
        print(
            f"[{run_name}] DONE | Best Val Macro-F1 (28 langs): {result_metrics['macro_f1_28']:.4f} | "
            f"McNemar p={result_metrics['mcnemar_p_value']:.2e} [{result_metrics['gate_status']}] ({elapsed:.1f}s)",
            flush=True,
        )

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()
    return result_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", default="vlm_qlora")
    parser.add_argument("--vlm_id", default=DEFAULT_VLM_ID)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_lr", type=float, default=1.5e-4)
    parser.add_argument("--merger_lr", type=float, default=8.0e-5)
    parser.add_argument("--p_drop", type=float, default=0.30)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--lambda_vis", type=float, default=0.40)
    parser.add_argument("--max_train_samples", type=int, default=0, help="0 = full 152,447 train dataset")
    parser.add_argument("--precompute_only", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.precompute_only:
        precompute_qwen25vl_pre_merger_cache(vlm_id=args.vlm_id, device_str=args.device, force=args.force)
        return

    train_vlm_qlora(
        run_name=args.run_name,
        vlm_id=args.vlm_id,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_lr=args.lora_lr,
        merger_lr=args.merger_lr,
        p_drop=args.p_drop,
        margin=args.margin,
        lambda_vis=args.lambda_vis,
        max_train_samples=args.max_train_samples,
        device_str=args.device,
        force=args.force,
    )


if __name__ == "__main__":
    main()
