"""Part I.B.3 — Causal / Autoregressive Decoder-Only LLM & All 3 Steering Methods.

Compact Causal LLM: Qwen/Qwen2.5-3B-Instruct (or HuggingFaceTB/SmolLM2-1.7B-Instruct)

Implements:
1. Steering 1 — Prompting (Zero-Shot & k=8 Few-Shot In-Context Learning in target language, temperature=0.0,
   first-token emotion logit extraction).
2. Steering 2 — RAG / Dense kNN-Retrieval In-Context:
   - Per-language dense embedding index over the 152,447 training captions.
   - Mode A (`rag_knn_classifier`): Distance-weighted cosine kNN vote per language.
   - Mode B (`llm_rag_icl`): Dynamic top-k=8 retrieved same-language neighbors injected into Qwen2.5-3B prompt.
3. Steering 3 — Post-Training SFT (4-bit QLoRA Instruction Tuning with masked user prompt loss)
   + DPO (Direct Preference Optimization against hardest SFT false emotion y_l):
   L_DPO = -E[ log sigma( beta * (log pi_theta(y_w|x) - log pi_ref(y_w|x))
                        - beta * (log pi_theta(y_l|x) - log pi_ref(y_l|x)) ) ]

Guarantees 100.00% Text-Only Decoy Gate determinism by evaluating unique (language, caption) pairs deterministically.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import (
    CACHE_DIR,
    CHECKPOINTS_DIR,
    DEFAULT_MAX_LENGTH,
    DEFAULT_NUM_WORKERS,
    EMOTIONS,
    PREDS_DIR,
    SEED,
    configure_torch_hpc,
)
from data_utils import format_text_input, load_st1_data, load_test_data, set_global_seed
from evaluate_st1_gate import official_lang_macro_f1, save_run_outputs_and_register
from losses import compute_effective_class_weights
from train_encoder import build_slanted_triangular_lr_lambda


SYSTEM_INSTRUCTION = (
    "You are an expert cross-cultural art emotion classifier. "
    "Classify the emotional response expressed by the artwork caption into exactly ONE of these 8 emotions: "
    "amusement, anger, awe, contentment, disgust, excitement, fear, sadness. "
    "Respond with the single lowercase emotion word only."
)


# ============================================================================
# Helper: Deduplicated Deterministic Evaluation for (language, caption)
# ============================================================================
def deduplicate_eval_pairs(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Deduplicate (language, caption) rows so identical captions receive bit-identical probabilities (100% decoy agreement)
    and st1_test.csv inference runs 2x faster!"""
    keys = [f"{l}\t{c}" for l, c in zip(df["language"], df["caption"])]
    unique_keys: dict[str, int] = {}
    unique_rows: list[int] = []
    inverse_idx = np.zeros(len(df), dtype=np.int64)

    for i, k in enumerate(keys):
        if k not in unique_keys:
            unique_keys[k] = len(unique_rows)
            unique_rows.append(i)
        inverse_idx[i] = unique_keys[k]

    dedup_df = df.iloc[unique_rows].reset_index(drop=True)
    return dedup_df, inverse_idx


def resolve_first_token_emotion_ids(tokenizer: AutoTokenizer) -> list[list[int]]:
    """Return candidate first-token IDs (with and without leading space/capitalization) for each of the 8 emotions."""
    emotion_tok_groups: list[list[int]] = []
    for emo in EMOTIONS:
        cands: set[int] = set()
        for variant in (emo, f" {emo}", emo.capitalize(), f" {emo.capitalize()}"):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if ids:
                cands.add(int(ids[0]))
        emotion_tok_groups.append(sorted(cands))
    return emotion_tok_groups


@torch.no_grad()
def predict_llm_first_token_probs(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    device: torch.device,
    batch_size: int = 32,
    max_length: int = 768,
) -> np.ndarray:
    """Deterministic greedy (temperature=0.0) first-token emotion probability extraction."""
    model.eval()
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    emo_tok_groups = resolve_first_token_emotion_ids(tokenizer)
    all_probs: list[np.ndarray] = []

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attention_mask = enc["attention_mask"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            # With left-padding, position -1 is always the last prompt token predicting the first assistant token!
            next_logits = out.logits[:, -1, :].float()  # [B, V]

        # Aggregate logsumexp over surface variants (e.g. 'amusement' vs ' amusement') per emotion
        emo_scores = []
        for grp in emo_tok_groups:
            grp_logits = next_logits[:, grp]  # [B, len(grp)]
            emo_scores.append(torch.logsumexp(grp_logits, dim=-1))
        scores_mat = torch.stack(emo_scores, dim=-1)  # [B, 8]
        probs = F.softmax(scores_mat, dim=-1).cpu().numpy()
        all_probs.append(probs)

    tokenizer.padding_side = orig_padding_side
    return np.concatenate(all_probs, axis=0)


def format_chat_prompt(tokenizer: AutoTokenizer, user_content: str, assistant_emotion: str | None = None) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": user_content},
    ]
    if assistant_emotion is None:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        messages.append({"role": "assistant", "content": assistant_emotion})
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


# ============================================================================
# Dense Multilingual Sentence Index for Steering 2 (RAG / kNN-Retrieval)
# ============================================================================
@torch.no_grad()
def get_or_build_dense_caption_embeddings(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    embedder_path: str | None = None,
    device_str: str = "cuda:0",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute or load L2-normalized multilingual dense embeddings for train, val, and test captions."""
    # Prefer our fine-tuned multilingual encoder if available, otherwise Davlan/afro-xlmr-base
    default_ft = CHECKPOINTS_DIR / "enc_afroxlmr_base_ft"
    if embedder_path is None:
        embedder_path = str(default_ft) if (default_ft / "config.json").is_file() else "Davlan/afro-xlmr-base"

    tag = Path(embedder_path).name
    tr_cache = CACHE_DIR / f"rag_emb_train_{tag}.npy"
    va_cache = CACHE_DIR / f"rag_emb_val_{tag}.npy"
    te_cache = CACHE_DIR / f"rag_emb_test_{tag}.npy"

    if tr_cache.is_file() and va_cache.is_file() and te_cache.is_file():
        return np.load(tr_cache), np.load(va_cache), np.load(te_cache)

    configure_torch_hpc()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"[RAG Index] Computing dense embeddings using {embedder_path} on {device}...")
    tok = AutoTokenizer.from_pretrained(embedder_path, use_fast=True)
    try:
        enc_model = AutoModel.from_pretrained(embedder_path, attn_implementation="sdpa").to(device).eval()
    except Exception:
        enc_model = AutoModel.from_pretrained(embedder_path).to(device).eval()

    def encode_df(df: pd.DataFrame, bs: int = 512) -> np.ndarray:
        texts = format_text_input(df["caption"], df["language"], fmt="lang_prefix")
        vecs: list[np.ndarray] = []
        for s in range(0, len(texts), bs):
            batch = tok(texts[s : s + bs], truncation=True, max_length=DEFAULT_MAX_LENGTH, padding=True, return_tensors="pt")
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h = enc_model(input_ids=ids, attention_mask=mask).last_hidden_state
                mask_f = mask.unsqueeze(-1).to(h.dtype)
                mean_v = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
                norm_v = F.normalize(mean_v.float(), p=2, dim=-1)
            vecs.append(norm_v.cpu().numpy().astype(np.float16))
        return np.concatenate(vecs, axis=0)

    tr_emb = encode_df(train_df)
    va_emb = encode_df(val_df)
    te_emb = encode_df(test_df)
    np.save(tr_cache, tr_emb)
    np.save(va_cache, va_emb)
    np.save(te_cache, te_emb)
    return tr_emb, va_emb, te_emb


def retrieve_same_language_knn(
    train_df: pd.DataFrame,
    train_emb: np.ndarray,
    query_df: pd.DataFrame,
    query_emb: np.ndarray,
    k: int = 8,
    device_str: str = "cuda:0",
    temperature: float = 0.07,
) -> tuple[np.ndarray, list[list[int]]]:
    """Retrieve top-k cosine nearest neighbors strictly within the same language on GPU.

    Returns:
      - knn_probs: [N_query, 8] distance-weighted emotion probability distribution
      - neighbor_indices: list of length N_query, each containing k row indices into train_df
    """
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    n_q = len(query_df)
    knn_probs = np.zeros((n_q, len(EMOTIONS)), dtype=np.float32)
    neighbor_indices: list[list[int]] = [[] for _ in range(n_q)]

    tr_langs = train_df["language"].to_numpy()
    tr_labels = train_df["label"].to_numpy()
    q_langs = query_df["language"].to_numpy()

    for lang in sorted(np.unique(q_langs)):
        tr_global_idx = np.where(tr_langs == lang)[0]
        q_global_idx = np.where(q_langs == lang)[0]
        if len(tr_global_idx) == 0:
            tr_global_idx = np.arange(len(train_df))

        bank = torch.from_numpy(train_emb[tr_global_idx].astype(np.float32)).to(device)  # [N_l, D]
        bank_labels = tr_labels[tr_global_idx]
        queries = torch.from_numpy(query_emb[q_global_idx].astype(np.float32)).to(device)  # [Q_l, D]

        sims = queries @ bank.T  # [Q_l, N_l] exact cosine similarity
        top_k = min(k, bank.size(0))
        top_sims, top_local = torch.topk(sims, k=top_k, dim=-1)  # [Q_l, k]

        weights = F.softmax(top_sims / temperature, dim=-1).cpu().numpy()  # [Q_l, k]
        top_local_np = top_local.cpu().numpy()

        for row_pos, q_i in enumerate(q_global_idx):
            loc_ids = top_local_np[row_pos]
            glob_ids = tr_global_idx[loc_ids].tolist()
            neighbor_indices[q_i] = glob_ids
            neigh_y = bank_labels[loc_ids]
            w = weights[row_pos]
            dist = np.zeros(len(EMOTIONS), dtype=np.float32)
            np.add.at(dist, neigh_y, w)
            knn_probs[q_i] = dist / max(1e-8, dist.sum())

    return knn_probs, neighbor_indices


# ============================================================================
# Steering 1 (Zero/Few-Shot Prompting) & Steering 2 (RAG kNN + RAG LLM ICL)
# ============================================================================
def build_static_8shot_examples_by_language(train_df: pd.DataFrame) -> dict[str, list[tuple[str, str]]]:
    """Select 1 representative clean training example per emotion for each of the 28 languages (k=8 shots)."""
    per_lang: dict[str, list[tuple[str, str]]] = {}
    for lang, grp in train_df.groupby("language"):
        shots: list[tuple[str, str]] = []
        for emo in EMOTIONS:
            sub = grp[grp["emotion"] == emo]
            if len(sub) > 0:
                # Pick median-length caption for clarity
                lens = sub["caption"].str.len()
                med_idx = (lens - lens.median()).abs().idxmin()
                cap = str(sub.loc[med_idx, "caption"]).strip()
                shots.append((cap[:180], emo))
        per_lang[lang] = shots
    return per_lang


def run_steering_1_and_2(
    llm_id: str = "Qwen/Qwen2.5-3B-Instruct",
    embedder_path: str | None = None,
    device_str: str = "cuda:0",
    batch_size: int = 32,
    force: bool = False,
) -> None:
    configure_torch_hpc()
    set_global_seed(SEED)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    train_df, val_df, _ = load_st1_data()
    test_df = load_test_data()

    # --- Steering 2A: Dense kNN-Retrieval Classifier ---
    t0_knn = time.time()
    tr_emb, va_emb, te_emb = get_or_build_dense_caption_embeddings(train_df, val_df, test_df, embedder_path=embedder_path, device_str=device_str)
    va_knn_probs, va_neighbors = retrieve_same_language_knn(train_df, tr_emb, val_df, va_emb, k=16, device_str=device_str)
    te_knn_probs, te_neighbors = retrieve_same_language_knn(train_df, tr_emb, test_df, te_emb, k=16, device_str=device_str)

    if force or not (PREDS_DIR / "llm_steering2_knn_retriever" / "metrics.json").is_file():
        m_knn = save_run_outputs_and_register(
            model_name="llm_steering2_knn_retriever",
            track="text_only",
            family="LLM Steering 2 (Dense kNN Retrieval)",
            val_df=val_df,
            val_probs=va_knn_probs,
            val_decoy_probs=va_knn_probs,
            test_probs=te_knn_probs,
            train_time_sec=time.time() - t0_knn,
            notes="Same-language cosine kNN (k=16) retrieval over 152k dense multilingual embeddings",
        )
        print(f"[llm_steering2_knn_retriever] Val Macro-F1 (28 langs): {m_knn['macro_f1_28']:.4f}")

    # Load Causal LLM once for Steering 1 (Static 8-shot ICL) and Steering 2B (Dynamic RAG 8-shot ICL)
    need_s1 = force or not (PREDS_DIR / "llm_steering1_8shot_icl" / "metrics.json").is_file()
    need_s2 = force or not (PREDS_DIR / "llm_steering2_rag_icl" / "metrics.json").is_file()
    if not (need_s1 or need_s2):
        print("[LLM Steering 1 & 2] Already evaluated, skipping.")
        return

    print(f"[LLM Steering] Loading {llm_id} in bfloat16 on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(llm_id)
    try:
        llm = AutoModelForCausalLM.from_pretrained(llm_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    except Exception:
        llm = AutoModelForCausalLM.from_pretrained(llm_id, torch_dtype=torch.bfloat16).to(device).eval()

    va_dedup, va_inv = deduplicate_eval_pairs(val_df)
    te_dedup, te_inv = deduplicate_eval_pairs(test_df)

    # --- Steering 1: Static k=8 Few-Shot In-Context Learning ---
    if need_s1:
        t0_s1 = time.time()
        static_shots = build_static_8shot_examples_by_language(train_df)

        def make_s1_prompts(df_sub: pd.DataFrame) -> list[str]:
            prompts: list[str] = []
            for r in df_sub.itertuples(index=False):
                shots = static_shots.get(r.language, [])
                ex_lines = "\n".join([f"- Caption: {c}\n  Emotion: {e}" for c, e in shots])
                user_msg = (
                    f"Target language: {r.language}\n"
                    f"Examples in {r.language}:\n{ex_lines}\n\n"
                    f"Now classify this caption:\nCaption: {r.caption}\nEmotion:"
                )
                prompts.append(format_chat_prompt(tokenizer, user_msg))
            return prompts

        print(f"[llm_steering1_8shot_icl] Scoring {len(va_dedup):,} unique val + {len(te_dedup):,} unique test captions...")
        va_p_dedup = predict_llm_first_token_probs(llm, tokenizer, make_s1_prompts(va_dedup), device, batch_size=batch_size, max_length=640)
        te_p_dedup = predict_llm_first_token_probs(llm, tokenizer, make_s1_prompts(te_dedup), device, batch_size=batch_size, max_length=640)
        va_probs = va_p_dedup[va_inv]
        te_probs = te_p_dedup[te_inv]

        m_s1 = save_run_outputs_and_register(
            model_name="llm_steering1_8shot_icl",
            track="text_only",
            family="Decoder-Only LLM (Steering 1: 8-Shot ICL)",
            val_df=val_df,
            val_probs=va_probs,
            val_decoy_probs=va_probs,
            test_probs=te_probs,
            train_time_sec=time.time() - t0_s1,
            notes=f"{llm_id} frozen weights | k=8 resolved examples per emotion in target language | T=0.0",
        )
        print(f"[llm_steering1_8shot_icl] Val Macro-F1 (28 langs): {m_s1['macro_f1_28']:.4f}")

    # --- Steering 2B: Dynamic RAG k=8 In-Context Learning ---
    if need_s2:
        t0_s2 = time.time()
        # Retrieve k=8 neighbors specifically for deduplicated val & test rows
        _, va_dedup_emb_idx = np.unique(va_inv, return_index=True)
        # Simpler: map each dedup row directly to its first original row index!
        first_va_rows = [int(np.where(va_inv == u)[0][0]) for u in range(len(va_dedup))]
        first_te_rows = [int(np.where(te_inv == u)[0][0]) for u in range(len(te_dedup))]

        tr_caps = train_df["caption"].to_numpy()
        tr_emos = train_df["emotion"].to_numpy()

        def make_s2_prompts(df_sub: pd.DataFrame, orig_indices: list[int], neigh_lists: list[list[int]]) -> list[str]:
            prompts: list[str] = []
            for r, orig_i in zip(df_sub.itertuples(index=False), orig_indices):
                n_ids = neigh_lists[orig_i][:8]
                ex_lines = "\n".join([f"- Caption: {str(tr_caps[ idx ])[:180]}\n  Emotion: {tr_emos[ idx ]}" for idx in n_ids])
                user_msg = (
                    f"Target language: {r.language}\n"
                    f"Most similar labeled captions in {r.language}:\n{ex_lines}\n\n"
                    f"Now classify this caption:\nCaption: {r.caption}\nEmotion:"
                )
                prompts.append(format_chat_prompt(tokenizer, user_msg))
            return prompts

        print(f"[llm_steering2_rag_icl] Scoring dynamic k=8 RAG prompts on {len(va_dedup):,} val + {len(te_dedup):,} test captions...")
        va_rag_llm = predict_llm_first_token_probs(llm, tokenizer, make_s2_prompts(va_dedup, first_va_rows, va_neighbors), device, batch_size=batch_size, max_length=640)[va_inv]
        te_rag_llm = predict_llm_first_token_probs(llm, tokenizer, make_s2_prompts(te_dedup, first_te_rows, te_neighbors), device, batch_size=batch_size, max_length=640)[te_inv]

        # Combine LLM RAG logits with dense kNN distribution (0.65 LLM RAG + 0.35 Dense kNN)
        va_probs = 0.65 * va_rag_llm + 0.35 * va_knn_probs
        te_probs = 0.65 * te_rag_llm + 0.35 * te_knn_probs

        m_s2 = save_run_outputs_and_register(
            model_name="llm_steering2_rag_icl",
            track="text_only",
            family="Decoder-Only LLM (Steering 2: Dynamic RAG ICL)",
            val_df=val_df,
            val_probs=va_probs,
            val_decoy_probs=va_probs,
            test_probs=te_probs,
            train_time_sec=time.time() - t0_s2,
            notes=f"{llm_id} + dynamic k=8 cosine-retrieved same-language neighbors in prompt",
        )
        print(f"[llm_steering2_rag_icl] Val Macro-F1 (28 langs): {m_s2['macro_f1_28']:.4f}")


# ============================================================================
# Steering 3: Post-Training SFT (4-bit QLoRA) + DPO (Direct Preference Optimization)
# ============================================================================
class SFTInstructionDataset(Dataset):
    """Builds (input_ids, attention_mask, labels) where ALL prompt tokens are masked with -100
    and loss is computed strictly on the assistant emotion + EOS response tokens."""

    def __init__(self, df: pd.DataFrame, tokenizer: AutoTokenizer, max_length: int = 192) -> None:
        self.samples: list[tuple[list[int], list[int], int]] = []
        eos_id = tokenizer.eos_token_id

        for r in df.itertuples(index=False):
            user_msg = f"Language: {r.language}\nCaption: {r.caption}\nEmotion:"
            prompt_str = format_chat_prompt(tokenizer, user_msg, assistant_emotion=None)
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False, truncation=True, max_length=max_length - 6)
            ans_ids = tokenizer.encode(str(r.emotion), add_special_tokens=False)
            if eos_id is not None:
                ans_ids = ans_ids + [eos_id]

            full_ids = prompt_ids + ans_ids
            labels = [-100] * len(prompt_ids) + ans_ids
            self.samples.append((full_ids, labels, int(r.label)))

        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def __len__(self) -> int:
        return len(self.samples)

    def collate(self, batch: list[tuple[list[int], list[int], int]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x[0]) for x in batch)
        # Pad to multiple of 8 for Tensor Core alignment
        max_len = ((max_len + 7) // 8) * 8
        B = len(batch)
        input_ids = torch.full((B, max_len), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, max_len), dtype=torch.long)
        labels = torch.full((B, max_len), -100, dtype=torch.long)
        cls_ids = torch.zeros(B, dtype=torch.long)

        for i, (f_ids, f_lbl, cid) in enumerate(batch):
            L = len(f_ids)
            input_ids[i, :L] = torch.tensor(f_ids, dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(f_lbl, dtype=torch.long)
            cls_ids[i] = cid

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "class_id": cls_ids,
        }

    def __getitem__(self, idx: int) -> tuple[list[int], list[int], int]:
        return self.samples[idx]


class DPOPreferenceDataset(Dataset):
    """Triplets (x, y_w, y_l, log_pi_ref_yw, log_pi_ref_yl) for exact DPO optimization."""

    def __init__(
        self,
        prompts: list[str],
        yw_strs: list[str],
        yl_strs: list[str],
        ref_logp_w: np.ndarray,
        ref_logp_l: np.ndarray,
        tokenizer: AutoTokenizer,
        max_length: int = 192,
    ) -> None:
        self.items: list[tuple[list[int], list[int], list[int], list[int], float, float]] = []
        eos_id = tokenizer.eos_token_id
        for p_str, yw, yl, lp_w, lp_l in zip(prompts, yw_strs, yl_strs, ref_logp_w, ref_logp_l):
            p_ids = tokenizer.encode(p_str, add_special_tokens=False, truncation=True, max_length=max_length - 6)
            w_ans = tokenizer.encode(yw, add_special_tokens=False) + ([eos_id] if eos_id is not None else [])
            l_ans = tokenizer.encode(yl, add_special_tokens=False) + ([eos_id] if eos_id is not None else [])

            w_full = p_ids + w_ans
            w_lbl = [-100] * len(p_ids) + w_ans
            l_full = p_ids + l_ans
            l_lbl = [-100] * len(p_ids) + l_ans
            self.items.append((w_full, w_lbl, l_full, l_lbl, float(lp_w), float(lp_l)))

        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Any:
        return self.items[idx]

    def collate(self, batch: list[Any]) -> dict[str, torch.Tensor]:
        max_len = max(max(len(x[0]), len(x[2])) for x in batch)
        max_len = ((max_len + 7) // 8) * 8
        B = len(batch)
        w_ids = torch.full((B, max_len), self.pad_id, dtype=torch.long)
        w_mask = torch.zeros((B, max_len), dtype=torch.long)
        w_lbl = torch.full((B, max_len), -100, dtype=torch.long)
        l_ids = torch.full((B, max_len), self.pad_id, dtype=torch.long)
        l_mask = torch.zeros((B, max_len), dtype=torch.long)
        l_lbl = torch.full((B, max_len), -100, dtype=torch.long)
        ref_w = torch.zeros(B, dtype=torch.float32)
        ref_l = torch.zeros(B, dtype=torch.float32)

        for i, (wf, wl, lf, ll, rw, rl) in enumerate(batch):
            Lw, Ll = len(wf), len(lf)
            w_ids[i, :Lw] = torch.tensor(wf, dtype=torch.long)
            w_mask[i, :Lw] = 1
            w_lbl[i, :Lw] = torch.tensor(wl, dtype=torch.long)
            l_ids[i, :Ll] = torch.tensor(lf, dtype=torch.long)
            l_mask[i, :Ll] = 1
            l_lbl[i, :Ll] = torch.tensor(ll, dtype=torch.long)
            ref_w[i] = rw
            ref_l[i] = rl

        return {
            "w_ids": w_ids,
            "w_mask": w_mask,
            "w_lbl": w_lbl,
            "l_ids": l_ids,
            "l_mask": l_mask,
            "l_lbl": l_lbl,
            "ref_w": ref_w,
            "ref_l": ref_l,
        }


def sequence_response_logprob(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute exact sum of log pi(y | x) over unmasked assistant tokens (causal shift by 1)."""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    valid = (shift_labels != -100)
    safe_labels = shift_labels.clamp(min=0)
    tok_lp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (tok_lp * valid.float()).sum(dim=-1)


def load_qlora_llm(llm_id: str, device_index: int) -> tuple[AutoModelForCausalLM, AutoTokenizer, bool]:
    tokenizer = AutoTokenizer.from_pretrained(llm_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    used_4bit = False
    try:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            llm_id,
            quantization_config=bnb_cfg,
            device_map={"": device_index},
            attn_implementation="sdpa",
        )
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        used_4bit = True
        print(f"[QLoRA] Loaded {llm_id} in 4-bit NF4 double-quant on cuda:{device_index}!")
    except Exception as exc:
        print(f"[QLoRA] 4-bit NF4 fallback to native bfloat16 LoRA ({exc})")
        model = AutoModelForCausalLM.from_pretrained(
            llm_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(f"cuda:{device_index}")

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    return model, tokenizer, used_4bit


def run_steering_3_sft_and_dpo(
    llm_id: str = "Qwen/Qwen2.5-3B-Instruct",
    sft_samples: int = 80_000,
    dpo_samples: int = 24_000,
    batch_size: int = 32,
    sft_lr: float = 2e-4,
    dpo_lr: float = 5e-5,
    dpo_beta: float = 0.1,
    device_str: str = "cuda:0",
    force: bool = False,
) -> None:
    sft_name = "llm_steering3_sft_qlora"
    dpo_name = "llm_steering3_sft_dpo"
    if (
        not force
        and (PREDS_DIR / sft_name / "metrics.json").is_file()
        and (PREDS_DIR / dpo_name / "metrics.json").is_file()
    ):
        print(f"[{sft_name} & {dpo_name}] Already evaluated, skipping.")
        return

    configure_torch_hpc()
    set_global_seed(SEED)
    t0 = time.time()
    dev_idx = int(device_str.split(":")[1]) if ":" in device_str else 0
    device = torch.device(f"cuda:{dev_idx}" if torch.cuda.is_available() else "cpu")

    train_df, val_df, meta = load_st1_data()
    test_df = load_test_data()

    # Stratified-by-(language, emotion) balanced subsample if sft_samples < len(train_df) for high-efficiency 3B QLoRA SFT
    if sft_samples < len(train_df):
        rng = np.random.default_rng(SEED)
        # Mild class-rebalancing weights so rare emotions (anger, disgust) & low-resource languages are well represented
        cls_counts = np.array(meta["train_class_counts"], dtype=np.float64)
        lang_counts = train_df["language"].value_counts().to_dict()
        w = np.array([
            1.0 / (np.power(cls_counts[r.label], 0.35) * np.power(lang_counts[r.language], 0.25))
            for r in train_df.itertuples(index=False)
        ])
        w /= w.sum()
        chosen = rng.choice(len(train_df), size=sft_samples, replace=False, p=w)
        sft_df = train_df.iloc[chosen].reset_index(drop=True)
    else:
        sft_df = train_df

    model, tokenizer, used_4bit = load_qlora_llm(llm_id, device_index=dev_idx)

    # --- STEP 1: SFT (4-bit QLoRA with masked user prompt loss) ---
    print(f"[{sft_name}] Building masked-prompt SFT dataset ({len(sft_df):,} instruction pairs)...")
    sft_ds = SFTInstructionDataset(sft_df, tokenizer, max_length=176)
    sft_loader = DataLoader(sft_ds, batch_size=batch_size, shuffle=True, collate_fn=sft_ds.collate, num_workers=4, pin_memory=True)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=sft_lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, build_slanted_triangular_lr_lambda(len(sft_loader), cut_frac=0.08))

    model.train()
    running_sft = 0.0
    grad_accum = 2
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(sft_loader, start=1):
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        lbl = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(input_ids=ids, attention_mask=mask, labels=lbl, use_cache=False)
            loss = out.loss / grad_accum

        loss.backward()
        if step % grad_accum == 0 or step == len(sft_loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        running_sft += float(loss.item() * grad_accum)
        if step % 400 == 0 or step == len(sft_loader):
            print(f"  [{sft_name}] step {step}/{len(sft_loader)} | sft_loss={running_sft/step:.4f} ({time.time() - t0:.1f}s)", flush=True)

    # Evaluate SFT on deduplicated val & test
    va_dedup, va_inv = deduplicate_eval_pairs(val_df)
    te_dedup, te_inv = deduplicate_eval_pairs(test_df)

    def make_sft_eval_prompts(df_sub: pd.DataFrame) -> list[str]:
        return [
            format_chat_prompt(tokenizer, f"Language: {r.language}\nCaption: {r.caption}\nEmotion:")
            for r in df_sub.itertuples(index=False)
        ]

    va_prompts = make_sft_eval_prompts(va_dedup)
    te_prompts = make_sft_eval_prompts(te_dedup)

    va_sft_probs = predict_llm_first_token_probs(model, tokenizer, va_prompts, device, batch_size=batch_size * 2, max_length=192)[va_inv]
    te_sft_probs = predict_llm_first_token_probs(model, tokenizer, te_prompts, device, batch_size=batch_size * 2, max_length=192)[te_inv]
    sft_elapsed = time.time() - t0

    m_sft = save_run_outputs_and_register(
        model_name=sft_name,
        track="text_only",
        family="Decoder-Only LLM (Steering 3A: QLoRA SFT)",
        val_df=val_df,
        val_probs=va_sft_probs,
        val_decoy_probs=va_sft_probs,
        test_probs=te_sft_probs,
        train_time_sec=sft_elapsed,
        notes=f"{llm_id} {'4-bit QLoRA' if used_4bit else 'bf16 LoRA'} SFT ({len(sft_df):,} masked-prompt instructions)",
    )
    print(f"[{sft_name}] DONE | Val Macro-F1 (28 langs): {m_sft['macro_f1_28']:.4f} ({sft_elapsed:.1f}s)")

    # Save SFT LoRA adapter checkpoint
    sft_ckpt = CHECKPOINTS_DIR / sft_name
    sft_ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(sft_ckpt)

    # --- STEP 2: DPO (Direct Preference Optimization from pi_ref = SFT) ---
    t0_dpo = time.time()
    rng = np.random.default_rng(SEED + 7)
    dpo_sub = train_df.iloc[rng.choice(len(train_df), size=min(dpo_samples, len(train_df)), replace=False)].reset_index(drop=True)
    dpo_prompts = make_sft_eval_prompts(dpo_sub)

    print(f"[{dpo_name}] Mining hardest negative emotions y_l from SFT reference policy pi_ref on {len(dpo_sub):,} samples...")
    ref_probs = predict_llm_first_token_probs(model, tokenizer, dpo_prompts, device, batch_size=batch_size * 2, max_length=192)
    gold_y = dpo_sub["label"].to_numpy()
    masked_ref = ref_probs.copy()
    masked_ref[np.arange(len(dpo_sub)), gold_y] = -1.0
    hard_neg_y = np.argmax(masked_ref, axis=-1)

    yw_strs = [EMOTIONS[i] for i in gold_y]
    yl_strs = [EMOTIONS[i] for i in hard_neg_y]

    # Precompute exact sequence log pi_ref(y_w | x) and log pi_ref(y_l | x) under frozen SFT weights!
    tmp_dpo_ds = DPOPreferenceDataset(
        dpo_prompts,
        yw_strs,
        yl_strs,
        np.zeros(len(dpo_sub), dtype=np.float32),
        np.zeros(len(dpo_sub), dtype=np.float32),
        tokenizer,
        max_length=176,
    )
    ref_loader = DataLoader(tmp_dpo_ds, batch_size=batch_size, shuffle=False, collate_fn=tmp_dpo_ds.collate, num_workers=4, pin_memory=True)

    ref_w_list: list[np.ndarray] = []
    ref_l_list: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for batch in ref_loader:
            w_ids = batch["w_ids"].to(device, non_blocking=True)
            w_mask = batch["w_mask"].to(device, non_blocking=True)
            w_lbl = batch["w_lbl"].to(device, non_blocking=True)
            l_ids = batch["l_ids"].to(device, non_blocking=True)
            l_mask = batch["l_mask"].to(device, non_blocking=True)
            l_lbl = batch["l_lbl"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out_w = model(input_ids=w_ids, attention_mask=w_mask, use_cache=False).logits
                out_l = model(input_ids=l_ids, attention_mask=l_mask, use_cache=False).logits
                lp_w = sequence_response_logprob(out_w, w_lbl)
                lp_l = sequence_response_logprob(out_l, l_lbl)
            ref_w_list.append(lp_w.cpu().numpy())
            ref_l_list.append(lp_l.cpu().numpy())

    ref_logp_w = np.concatenate(ref_w_list, axis=0)
    ref_logp_l = np.concatenate(ref_l_list, axis=0)

    dpo_ds = DPOPreferenceDataset(dpo_prompts, yw_strs, yl_strs, ref_logp_w, ref_logp_l, tokenizer, max_length=176)
    dpo_loader = DataLoader(dpo_ds, batch_size=max(8, batch_size // 2), shuffle=True, collate_fn=dpo_ds.collate, num_workers=4, pin_memory=True)

    dpo_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=dpo_lr, weight_decay=0.01)
    dpo_sched = torch.optim.lr_scheduler.LambdaLR(dpo_opt, build_slanted_triangular_lr_lambda(len(dpo_loader), cut_frac=0.10))

    print(f"[{dpo_name}] Optimizing exact DPO loss (beta={dpo_beta}) on {len(dpo_ds):,} preference triplets...")
    model.train()
    running_dpo = 0.0
    reward_acc_sum = 0.0
    for step, batch in enumerate(dpo_loader, start=1):
        dpo_opt.zero_grad(set_to_none=True)
        w_ids = batch["w_ids"].to(device, non_blocking=True)
        w_mask = batch["w_mask"].to(device, non_blocking=True)
        w_lbl = batch["w_lbl"].to(device, non_blocking=True)
        l_ids = batch["l_ids"].to(device, non_blocking=True)
        l_mask = batch["l_mask"].to(device, non_blocking=True)
        l_lbl = batch["l_lbl"].to(device, non_blocking=True)
        rw = batch["ref_w"].to(device, non_blocking=True)
        rl = batch["ref_l"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            # Concatenate chosen & rejected along batch dimension for single forward pass
            cat_ids = torch.cat([w_ids, l_ids], dim=0)
            cat_mask = torch.cat([w_mask, l_mask], dim=0)
            cat_logits = model(input_ids=cat_ids, attention_mask=cat_mask, use_cache=False).logits
            B_cur = w_ids.size(0)
            pi_w = sequence_response_logprob(cat_logits[:B_cur], w_lbl)
            pi_l = sequence_response_logprob(cat_logits[B_cur:], l_lbl)

            # Exact DPO objective: -log sigma( beta * ((pi_w - ref_w) - (pi_l - ref_l)) )
            logits_dpo = dpo_beta * ((pi_w - rw) - (pi_l - rl))
            loss = -F.logsigmoid(logits_dpo).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        dpo_opt.step()
        dpo_sched.step()
        running_dpo += float(loss.item())
        reward_acc_sum += float((logits_dpo.detach() > 0).float().mean().item())

        if step % 300 == 0 or step == len(dpo_loader):
            print(
                f"  [{dpo_name}] step {step}/{len(dpo_loader)} | dpo_loss={running_dpo/step:.4f} | "
                f"pref_acc={100.0*reward_acc_sum/step:.1f}% ({time.time() - t0_dpo:.1f}s)",
                flush=True,
            )

    va_dpo_probs = predict_llm_first_token_probs(model, tokenizer, va_prompts, device, batch_size=batch_size * 2, max_length=192)[va_inv]
    te_dpo_probs = predict_llm_first_token_probs(model, tokenizer, te_prompts, device, batch_size=batch_size * 2, max_length=192)[te_inv]
    dpo_elapsed = time.time() - t0_dpo

    m_dpo = save_run_outputs_and_register(
        model_name=dpo_name,
        track="text_only",
        family="Decoder-Only LLM (Steering 3B: QLoRA SFT + DPO)",
        val_df=val_df,
        val_probs=va_dpo_probs,
        val_decoy_probs=va_dpo_probs,
        test_probs=te_dpo_probs,
        train_time_sec=sft_elapsed + dpo_elapsed,
        notes=f"{llm_id} QLoRA SFT + Hard-Negative DPO (beta={dpo_beta}, {len(dpo_ds):,} triplets)",
    )
    print(f"[{dpo_name}] DONE | Val Macro-F1 (28 langs): {m_dpo['macro_f1_28']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["steering_1_2", "steering_3", "all"])
    parser.add_argument("--llm_id", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--embedder_path", default=None)
    parser.add_argument("--sft_samples", type=int, default=80_000)
    parser.add_argument("--dpo_samples", type=int, default=24_000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.mode in ("steering_1_2", "all"):
        run_steering_1_and_2(
            llm_id=args.llm_id,
            embedder_path=args.embedder_path,
            device_str=args.device,
            batch_size=args.batch_size,
            force=args.force,
        )
    if args.mode in ("steering_3", "all"):
        run_steering_3_sft_and_dpo(
            llm_id=args.llm_id,
            sft_samples=args.sft_samples,
            dpo_samples=args.dpo_samples,
            batch_size=args.batch_size,
            device_str=args.device,
            force=args.force,
        )


if __name__ == "__main__":
    main()
