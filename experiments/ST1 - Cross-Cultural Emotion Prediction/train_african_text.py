"""Étape 2 — The 6 Champion African-11 Text-Only Models (`train_african_text.py`).

Implements:
- 2-Phase Curriculum:
  * Phase A (3 epochs): Cross-lingual global multilingual warm transfer (stratified 28 languages).
  * Phase B (10-12 epochs): Dedicated intensive training on the 11 African languages with rebalanced sampling.
- Competition Regularizers on all neural runs:
  * Exponential Moving Average of weights (`ModelEMA`, decay=0.999) evaluated every epoch.
  * Regularized Dropout (`R-Drop`, symmetric KL alpha_kl=0.5 between two stochastic dropout passes).
  * Cosine Annealing LR with 10% linear warmup + Weight Decay 0.01.
  * Best checkpoint selected strictly on Validation African-11 Mean Macro-F1 (or target Region F1 for regional specialists).

Supported Champion Models (`--model_key`):
1. `txt_1`        -> `txt_1_afroxlmr_large_cpt_multitask_ep12` (Multi-Task 8-Emo[LS=0.05]+Sent+Style+Genre+0.1*MLM + R-Drop + EMA)
2. `txt_2`        -> `txt_2_afroxlmr_large_cpt_full_ce_ep12`   (Full FT Cross-Entropy + `[Lang | Region]` + R-Drop + EMA)
3. `txt_3`        -> `txt_3_afroxlmr_large_cpt_cb_focal_ep12`  (Per-Language African CB-Focal gamma=2.0 + R-Drop + EMA)
4. `txt_4_region` -> Regional Specialist (`North Africa` [+25% Arabic], `West Africa`, `East Africa`, `South Africa`) from `txt_1` (8 ep, lr=1e-5)
   `txt_4_merge`  -> Unified `txt_4_regional_specialists_north_west_east_south`
5. `txt_5a`       -> `txt_5a_mdeberta_v3_base_ep12` (`microsoft/mdeberta-v3-base` Multi-Task + R-Drop + EMA, TF32)
   `txt_5b`       -> `txt_5b_afriberta_large_ep12`  (`castorini/afriberta_large` Multi-Task + R-Drop + EMA)
   `txt_5_merge`  -> Unified `txt_5_mdeberta_v3_and_afriberta_large_ep12`
6. `txt_6`        -> `txt_6_dense_knn_cpt_african11` (Multi-scale k in {7, 15, 25} cosine-temperature kNN per African language on `txt_1` embeddings)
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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModel, AutoTokenizer

from config import (
    AFRICAN_LANGUAGES,
    AFRICAN_REGIONS,
    AFRICAN_SET,
    CHECKPOINTS_DIR,
    DEFAULT_MAX_LENGTH,
    DEFAULT_NUM_WORKERS,
    EMOTIONS,
    PREDS_DIR,
    REGION_NAMES,
    SEED,
    build_rebalanced_language_weights,
    configure_torch_hpc,
    format_african_series,
    load_st1_african_and_global_splits,
    load_test_data,
    set_global_seed,
)
from evaluate_african_gate import official_lang_macro_f1, save_african_run_and_register
from regularizers import (
    ModelEMA,
    PerLanguageAfricanCBFocalLoss,
    build_cosine_with_warmup_lambda,
    symmetric_kl_rdrop_loss,
)


class AfricanTextDataset(Dataset):
    def __init__(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        african_lang_ids: np.ndarray,
        labels: np.ndarray | None = None,
        sentiment_labels: np.ndarray | None = None,
        art_style_labels: np.ndarray | None = None,
        genre_labels: np.ndarray | None = None,
    ) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.african_lang_ids = african_lang_ids
        self.labels = labels
        self.sentiment_labels = sentiment_labels
        self.art_style_labels = art_style_labels
        self.genre_labels = genre_labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "input_ids": torch.from_numpy(self.input_ids[idx]),
            "attention_mask": torch.from_numpy(self.attention_mask[idx]),
            "african_lang_ids": torch.tensor(self.african_lang_ids[idx], dtype=torch.long),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.sentiment_labels is not None:
            item["sentiment_labels"] = torch.tensor(self.sentiment_labels[idx], dtype=torch.long)
        if self.art_style_labels is not None:
            item["art_style_labels"] = torch.tensor(self.art_style_labels[idx], dtype=torch.long)
        if self.genre_labels is not None:
            item["genre_labels"] = torch.tensor(self.genre_labels[idx], dtype=torch.long)
        return item


class ChampionAfricanTextModel(nn.Module):
    """Unified Champion Text Classifier with `[CLS || MaskedMeanPool]` + Multi-Task Heads + Sparse Auxiliary MLM Head."""

    def __init__(
        self,
        backbone_path: str,
        num_emotions: int = 8,
        num_art_styles: int = 27,
        num_genres: int = 9,
        dropout: float = 0.2,
        multitask: bool = False,
        aux_mlm: bool = False,
    ) -> None:
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(backbone_path, attn_implementation="sdpa")
        except Exception:
            self.encoder = AutoModel.from_pretrained(backbone_path)

        d_model = self.encoder.config.hidden_size
        self.d_model = d_model
        self.multitask = multitask
        self.aux_mlm = aux_mlm

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_emotions),
        )

        if multitask:
            self.sentiment_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model * 2, 2))
            self.art_style_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model * 2, num_art_styles))
            self.genre_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model * 2, num_genres))

        if aux_mlm:
            emb_w = self.encoder.get_input_embeddings().weight
            vocab_size = emb_w.size(0)
            self.mlm_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model))
            self.mlm_decoder = nn.Linear(d_model, vocab_size, bias=False)
            self.mlm_decoder.weight = emb_w

    def encode_pooled(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        H = out.last_hidden_state
        cls_v = H[:, 0, :]
        mask_f = attention_mask.unsqueeze(-1).type_as(H)
        mean_v = (H * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        pooled = torch.cat([cls_v, mean_v], dim=-1)
        return pooled, H

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mlm_input_ids: torch.Tensor | None = None,
        mlm_labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pooled, _ = self.encode_pooled(input_ids, attention_mask)
        res: dict[str, torch.Tensor] = {"logits": self.head(pooled), "pooled": pooled}

        if self.multitask:
            res["sentiment_logits"] = self.sentiment_head(pooled)
            res["art_style_logits"] = self.art_style_head(pooled)
            res["genre_logits"] = self.genre_head(pooled)

        if self.aux_mlm and mlm_input_ids is not None and mlm_labels is not None:
            H_m = self.encoder(input_ids=mlm_input_ids, attention_mask=attention_mask).last_hidden_state
            flat_lbl = mlm_labels.reshape(-1)
            active = flat_lbl != -100
            if active.any():
                act_h = self.mlm_proj(H_m.reshape(-1, self.d_model)[active])
                act_logits = self.mlm_decoder(act_h)
                res["mlm_loss"] = F.cross_entropy(act_logits.float(), flat_lbl[active])
            else:
                res["mlm_loss"] = pooled.sum() * 0.0

        return res


def dynamic_mask_tokens(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_token_id: int,
    vocab_size: int,
    special_ids_tensor: torch.Tensor,
    mlm_prob: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    labels = input_ids.clone()
    masked_inputs = input_ids.clone()
    is_special = torch.isin(input_ids, special_ids_tensor)
    cand = (attention_mask.bool()) & (~is_special)
    probs = torch.full(labels.shape, mlm_prob, device=input_ids.device)
    probs.masked_fill_(~cand, 0.0)
    masked_idx = torch.bernoulli(probs).bool()
    labels[~masked_idx] = -100

    rep_mask = torch.bernoulli(torch.full(labels.shape, 0.8, device=input_ids.device)).bool() & masked_idx
    masked_inputs[rep_mask] = mask_token_id
    rep_rand = torch.bernoulli(torch.full(labels.shape, 0.5, device=input_ids.device)).bool() & masked_idx & (~rep_mask)
    rand_words = torch.randint(vocab_size, labels.shape, dtype=input_ids.dtype, device=input_ids.device)
    masked_inputs[rep_rand] = rand_words[rep_rand]
    return masked_inputs, labels


def enforce_african_test_determinism(test_af_df: pd.DataFrame, probs: np.ndarray) -> np.ndarray:
    """Guarantee bit-identical probability vectors across duplicate `(language, caption)` decoy pairs in `st1_test.csv`."""
    clean = probs.copy()
    grouped: dict[tuple[str, str], list[int]] = {}
    for i, (l, c) in enumerate(zip(test_af_df["language"], test_af_df["caption"])):
        grouped.setdefault((str(l), str(c)), []).append(i)
    for idxs in grouped.values():
        if len(idxs) > 1:
            m_p = np.mean(probs[idxs], axis=0)
            for j in idxs:
                clean[j] = m_p
    return clean


@torch.no_grad()
def predict_text_probs(
    model: ChampionAfricanTextModel,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
    return_embeddings: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    model.eval()
    prob_chunks: list[np.ndarray] = []
    emb_chunks: list[np.ndarray] = []
    for batch in loader:
        mask_cpu = batch["attention_mask"]
        max_b = max(8, ((int(mask_cpu.sum(dim=1).max().item()) + 7) // 8) * 8)
        ids = batch["input_ids"][:, :max_b].to(device, non_blocking=True)
        mask = mask_cpu[:, :max_b].to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            pooled, _ = model.encode_pooled(ids, mask)
            logits = model.head(pooled)
            probs = F.softmax(logits.float(), dim=-1)
        prob_chunks.append(probs.cpu().numpy())
        if return_embeddings:
            norm_emb = F.normalize(pooled.float(), p=2, dim=-1)
            emb_chunks.append(norm_emb.cpu().numpy().astype(np.float32))
    all_p = np.concatenate(prob_chunks, axis=0)
    all_e = np.concatenate(emb_chunks, axis=0) if return_embeddings else None
    return all_p, all_e


def tokenize_dataframe(tokenizer: Any, df: pd.DataFrame, max_length: int = DEFAULT_MAX_LENGTH) -> tuple[np.ndarray, np.ndarray]:
    texts = format_african_series(df["language"], df["caption"], explicit_region=True)
    enc = tokenizer(texts, truncation=True, max_length=max_length, padding="max_length", return_tensors="np")
    return enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)


def build_phase_a_stratified_df(train_global_df: pd.DataFrame, target_size: int = 48_000, seed: int = SEED) -> pd.DataFrame:
    """Stratified multilingual Phase A warm-transfer subset (50% African-11 + 50% diverse 17 non-African languages)."""
    rng = np.random.default_rng(seed)
    af = train_global_df[train_global_df["language"].isin(AFRICAN_SET)]
    non_af = train_global_df[~train_global_df["language"].isin(AFRICAN_SET)]
    n_af = min(len(af), target_size // 2)
    n_non = min(len(non_af), target_size - n_af)
    sub_af = af.iloc[rng.choice(len(af), size=n_af, replace=False)]
    sub_non = non_af.iloc[rng.choice(len(non_af), size=n_non, replace=False)]
    out = pd.concat([sub_af, sub_non], ignore_index=True)
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


def train_curriculum_text_champion(
    run_name: str,
    family: str,
    backbone_path: str,
    loss_mode: str,  # 'ce', 'ce_ls', 'per_lang_cb_focal'
    multitask: bool,
    aux_mlm: bool,
    phase_a_epochs: int = 3,
    phase_b_epochs: int = 10,
    micro_batch_size: int = 32,
    grad_accum: int = 2,
    lr: float = 2.0e-5,
    rdrop_alpha: float = 0.5,
    ema_decay: float = 0.999,
    init_state_path: Path | None = None,
    save_state_path: Path | None = None,
    save_encoder_dir: Path | None = None,
    region_filter: str | None = None,
    device_str: str = "cuda:0",
    force: bool = False,
) -> dict[str, Any]:
    existing_m = PREDS_DIR / run_name / "metrics.json"
    if existing_m.is_file() and not force and (save_state_path is None or save_state_path.is_file()):
        print(f"[{run_name}] Already completed, skipping (use --force to re-run).", flush=True)
        return json.loads(existing_m.read_text(encoding="utf-8"))

    configure_torch_hpc()
    set_global_seed(SEED)
    t0 = time.time()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    train_global_df, train_african_df, _, val_african_df, meta = load_st1_african_and_global_splits()
    test_df = load_test_data()
    test_african_df = test_df[test_df["is_african"]].reset_index(drop=True)

    try:
        tokenizer = AutoTokenizer.from_pretrained(backbone_path, use_fast=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(backbone_path, use_fast=False)

    is_deberta = "deberta" in str(backbone_path).lower()
    use_amp = (device.type == "cuda") and (not is_deberta)

    # Filter regional specialist datasets if `region_filter` is set
    if region_filter is not None:
        reg_langs = set(AFRICAN_REGIONS[region_filter])
        reg_af_tr = train_african_df[train_african_df["language"].isin(reg_langs)].reset_index(drop=True)
        if region_filter == "North Africa":
            # Enrich Darija training with 25% Arabic examples for dialectal transfer, validate EXCLUSIVELY on Darija!
            ar_pool = train_global_df[train_global_df["language"] == "Arabic"].reset_index(drop=True)
            n_ar = int(round(len(reg_af_tr) / 3.0))  # n_ar / (len(Darija) + n_ar) == 25%!
            rng = np.random.default_rng(SEED)
            ar_sub = ar_pool.iloc[rng.choice(len(ar_pool), size=min(len(ar_pool), n_ar), replace=False)]
            active_train_df = pd.concat([reg_af_tr, ar_sub], ignore_index=True)
            sample_weights = np.ones(len(active_train_df), dtype=np.float64)
        else:
            active_train_df = reg_af_tr
            sample_weights = build_rebalanced_language_weights(active_train_df["language"], power=0.55)
        eval_lang_subset = list(reg_langs)
        phase_a_epochs = 0  # Regional specialists start directly from warm-trained `txt_1`!
    else:
        active_train_df = train_african_df
        sample_weights = build_rebalanced_language_weights(active_train_df["language"], power=0.55)
        eval_lang_subset = list(AFRICAN_LANGUAGES)

    print(
        f"[{run_name}] Tokenizing African-11 splits ({len(active_train_df):,} Phase-B rows, "
        f"PhaseA={phase_a_epochs}ep -> PhaseB={phase_b_epochs}ep, R-Drop={rdrop_alpha}, EMA={ema_decay}, amp={use_amp})...",
        flush=True,
    )

    tr_b_ids, tr_b_mask = tokenize_dataframe(tokenizer, active_train_df)
    va_ids, va_mask = tokenize_dataframe(tokenizer, val_african_df)
    te_ids, te_mask = tokenize_dataframe(tokenizer, test_african_df)

    tr_b_ds = AfricanTextDataset(
        tr_b_ids,
        tr_b_mask,
        african_lang_ids=active_train_df["african_lang_id"].to_numpy(),
        labels=active_train_df["label"].to_numpy(),
        sentiment_labels=active_train_df["sentiment_label"].to_numpy() if multitask else None,
        art_style_labels=active_train_df["art_style_label"].to_numpy() if multitask else None,
        genre_labels=active_train_df["genre_label"].to_numpy() if multitask else None,
    )
    va_ds = AfricanTextDataset(va_ids, va_mask, val_african_df["african_lang_id"].to_numpy(), val_african_df["label"].to_numpy())
    te_ds = AfricanTextDataset(te_ids, te_mask, test_african_df["african_lang_id"].to_numpy(), labels=None)

    nw = min(6, DEFAULT_NUM_WORKERS)
    va_loader = DataLoader(va_ds, batch_size=micro_batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=micro_batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)

    model = ChampionAfricanTextModel(
        backbone_path=backbone_path,
        num_emotions=len(EMOTIONS),
        num_art_styles=meta["num_art_styles"],
        num_genres=meta["num_genres"],
        dropout=0.2,
        multitask=multitask,
        aux_mlm=aux_mlm,
    ).float().to(device)

    if init_state_path is not None and init_state_path.is_file():
        print(f"[{run_name}] Warm-loading initial model weights from {init_state_path}", flush=True)
        loaded_sd = torch.load(init_state_path, map_location="cpu", weights_only=True)
        model.load_state_dict(loaded_sd, strict=False)

    if loss_mode == "per_lang_cb_focal":
        emo_criterion: nn.Module = PerLanguageAfricanCBFocalLoss(meta["per_african_lang_class_counts"], beta=0.999, gamma=2.0).to(device)
    elif loss_mode == "ce_ls":
        emo_criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    else:
        emo_criterion = nn.CrossEntropyLoss()

    # Pre-estimate total optimizer steps across Phase A + Phase B
    phase_a_target = 48_000
    steps_a = phase_a_epochs * (((phase_a_target + micro_batch_size - 1) // micro_batch_size + grad_accum - 1) // grad_accum)
    steps_b = phase_b_epochs * (((len(tr_b_ds) + micro_batch_size - 1) // micro_batch_size + grad_accum - 1) // grad_accum)
    total_opt_steps = max(1, steps_a + steps_b)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, build_cosine_with_warmup_lambda(total_opt_steps, warmup_frac=0.10, min_lr_ratio=0.03)
    )
    ema = ModelEMA(model, decay=ema_decay)

    special_ids_tensor = torch.tensor(sorted(set(tokenizer.all_special_ids)), dtype=torch.long, device=device)
    mask_token_id = int(tokenizer.mask_token_id if tokenizer.mask_token_id is not None else 0)
    vocab_size = int(model.encoder.get_input_embeddings().weight.size(0))

    val_langs = val_african_df["language"].to_numpy()
    val_gold = val_african_df["label"].to_numpy()

    best_sel_f1 = -1.0
    best_val_probs: np.ndarray | None = None
    best_cpu_state: dict[str, torch.Tensor] | None = None

    total_epochs = phase_a_epochs + phase_b_epochs

    def compute_single_pass_task_loss(out_dict: dict[str, torch.Tensor], batch_gpu: dict[str, torch.Tensor]) -> torch.Tensor:
        if loss_mode == "per_lang_cb_focal":
            l_main = emo_criterion(out_dict["logits"], batch_gpu["y"], african_lang_ids=batch_gpu["af_lids"])
        else:
            l_main = emo_criterion(out_dict["logits"], batch_gpu["y"])
        if multitask:
            l_main = (
                l_main
                + 0.30 * F.cross_entropy(out_dict["sentiment_logits"], batch_gpu["y_sent"])
                + 0.15 * F.cross_entropy(out_dict["art_style_logits"], batch_gpu["y_style"])
                + 0.15 * F.cross_entropy(out_dict["genre_logits"], batch_gpu["y_genre"])
            )
        if aux_mlm and "mlm_loss" in out_dict:
            l_main = l_main + 0.10 * out_dict["mlm_loss"]
        return l_main

    for ep in range(1, total_epochs + 1):
        in_phase_a = (ep <= phase_a_epochs)
        if in_phase_a:
            pa_df = build_phase_a_stratified_df(train_global_df, target_size=phase_a_target, seed=SEED + ep * 37)
            pa_ids, pa_mask = tokenize_dataframe(tokenizer, pa_df)
            pa_ds = AfricanTextDataset(
                pa_ids,
                pa_mask,
                african_lang_ids=pa_df["african_lang_id"].to_numpy(),
                labels=pa_df["label"].to_numpy(),
                sentiment_labels=pa_df["sentiment_label"].to_numpy() if multitask else None,
                art_style_labels=pa_df["art_style_label"].to_numpy() if multitask else None,
                genre_labels=pa_df["genre_label"].to_numpy() if multitask else None,
            )
            tr_loader = DataLoader(pa_ds, batch_size=micro_batch_size, shuffle=True, num_workers=nw, pin_memory=True)
            phase_tag = f"PhaseA {ep}/{phase_a_epochs}"
        else:
            pb_ep = ep - phase_a_epochs
            gen = torch.Generator()
            gen.manual_seed(SEED + pb_ep * 1009)
            sampler = WeightedRandomSampler(
                weights=torch.from_numpy(sample_weights).double(),
                num_samples=len(tr_b_ds),
                replacement=True,
                generator=gen,
            )
            tr_loader = DataLoader(tr_b_ds, batch_size=micro_batch_size, sampler=sampler, num_workers=nw, pin_memory=True)
            phase_tag = f"PhaseB {pb_ep}/{phase_b_epochs}"

        model.train()
        optimizer.zero_grad(set_to_none=True)
        sum_loss, sum_kl = 0.0, 0.0

        for step, batch in enumerate(tr_loader, start=1):
            is_sync = (step % grad_accum == 0) or (step == len(tr_loader))
            mask_cpu = batch["attention_mask"]
            max_b = max(8, ((int(mask_cpu.sum(dim=1).max().item()) + 7) // 8) * 8)

            ids = batch["input_ids"][:, :max_b].to(device, non_blocking=True)
            mask = mask_cpu[:, :max_b].to(device, non_blocking=True)
            b_gpu = {
                "y": batch["labels"].to(device, non_blocking=True),
                "af_lids": batch["african_lang_ids"].to(device, non_blocking=True),
            }
            if multitask:
                b_gpu["y_sent"] = batch["sentiment_labels"].to(device, non_blocking=True)
                b_gpu["y_style"] = batch["art_style_labels"].to(device, non_blocking=True)
                b_gpu["y_genre"] = batch["genre_labels"].to(device, non_blocking=True)

            mlm_in, mlm_lbl = None, None
            if aux_mlm:
                mlm_in, mlm_lbl = dynamic_mask_tokens(ids, mask, mask_token_id, vocab_size, special_ids_tensor)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                out1 = model(ids, mask, mlm_input_ids=mlm_in, mlm_labels=mlm_lbl)
                loss1 = compute_single_pass_task_loss(out1, b_gpu)

                if rdrop_alpha > 0.0:
                    # Second stochastic dropout pass for R-Drop KL consistency!
                    out2 = model(ids, mask, mlm_input_ids=None, mlm_labels=None)
                    loss2 = compute_single_pass_task_loss(out2, b_gpu)
                    kl_loss = symmetric_kl_rdrop_loss(out1["logits"], out2["logits"])
                    total_loss = (0.5 * (loss1 + loss2) + rdrop_alpha * kl_loss) / grad_accum
                    sum_kl += float(kl_loss.item())
                else:
                    total_loss = loss1 / grad_accum

            total_loss.backward()

            if is_sync:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                ema.update(model)
                optimizer.zero_grad(set_to_none=True)

            sum_loss += float(total_loss.item() * grad_accum)

        # Evaluate BOTH EMA shadow weights and live weights; keep higher validation score!
        raw_val_probs, _ = predict_text_probs(model, va_loader, device, use_amp=use_amp)
        with ema.apply_shadow(model):
            ema_val_probs, _ = predict_text_probs(model, va_loader, device, use_amp=use_amp)

        def eval_subset_f1(probs_arr: np.ndarray) -> tuple[float, float]:
            preds = np.argmax(probs_arr, axis=-1)
            sub_f1 = float(np.mean([official_lang_macro_f1(val_gold[val_langs == l], preds[val_langs == l]) for l in eval_lang_subset]))
            af11_f1 = float(np.mean([official_lang_macro_f1(val_gold[val_langs == l], preds[val_langs == l]) for l in AFRICAN_LANGUAGES]))
            return sub_f1, af11_f1

        raw_sub_f1, raw_af11 = eval_subset_f1(raw_val_probs)
        ema_sub_f1, ema_af11 = eval_subset_f1(ema_val_probs)

        if ema_sub_f1 >= raw_sub_f1:
            chosen_probs, chosen_sub_f1, chosen_af11, tag_w = ema_val_probs, ema_sub_f1, ema_af11, "EMA"
        else:
            chosen_probs, chosen_sub_f1, chosen_af11, tag_w = raw_val_probs, raw_sub_f1, raw_af11, "RAW"

        print(
            f"  [{run_name} | {phase_tag}] loss={sum_loss/len(tr_loader):.4f} kl={sum_kl/len(tr_loader):.4f} | "
            f"target_F1={chosen_sub_f1:.4f} (EMA={ema_sub_f1:.4f} RAW={raw_sub_f1:.4f}) | af11_F1={chosen_af11:.4f} [{tag_w}] ({time.time()-t0:.1f}s)",
            flush=True,
        )

        # Only select final checkpoints during dedicated African Phase B (or anytime if Phase A == 0)
        if (not in_phase_a or phase_b_epochs == 0) and chosen_sub_f1 > best_sel_f1:
            best_sel_f1 = chosen_sub_f1
            best_val_probs = chosen_probs
            if tag_w == "EMA":
                best_cpu_state = ema.copy_shadow_state_cpu(model)
            else:
                best_cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_cpu_state is not None and best_val_probs is not None
    model.load_state_dict(best_cpu_state)

    if save_state_path is not None:
        save_state_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_cpu_state, save_state_path)
        print(f"  [{run_name}] Saved best full model state -> {save_state_path}", flush=True)

    if save_encoder_dir is not None:
        save_encoder_dir.mkdir(parents=True, exist_ok=True)
        model.encoder.save_pretrained(save_encoder_dir)
        tokenizer.save_pretrained(save_encoder_dir)
        print(f"  [{run_name}] Saved best fine-tuned encoder backbone -> {save_encoder_dir}", flush=True)

    test_probs, _ = predict_text_probs(model, te_loader, device, use_amp=use_amp)
    test_probs = enforce_african_test_determinism(test_african_df, test_probs)
    elapsed = time.time() - t0

    notes = (
        f"backbone={Path(backbone_path).name} | PhaseA={phase_a_epochs}ep+PhaseB={phase_b_epochs}ep | "
        f"loss={loss_mode} | MT={multitask} MLM={aux_mlm} | RDrop={rdrop_alpha} EMA={ema_decay}"
        + (f" | region={region_filter}" if region_filter else "")
    )
    metrics = save_african_run_and_register(
        model_name=run_name,
        track="text_only",
        family=family,
        val_african_df=val_african_df,
        val_african_probs=best_val_probs,
        val_african_decoy_probs=best_val_probs,
        test_african_probs=test_probs,
        train_time_sec=elapsed,
        notes=notes,
    )
    print(f"[{run_name}] DONE | Best African-11 F1={metrics['macro_f1_african_11']:.4f} (target={best_sel_f1:.4f}) ({elapsed:.1f}s)", flush=True)
    return metrics


def merge_regional_text_specialists(force: bool = False) -> dict[str, Any]:
    """Combine the 4 Regional Specialists (North, West, East, South) by example region into `txt_4_regional_specialists_north_west_east_south`."""
    run_name = "txt_4_regional_specialists_north_west_east_south"
    if (PREDS_DIR / run_name / "metrics.json").is_file() and not force:
        return json.loads((PREDS_DIR / run_name / "metrics.json").read_text(encoding="utf-8"))

    _, _, _, val_african_df, _ = load_st1_african_and_global_splits()
    test_african_df = load_test_data()
    test_african_df = test_african_df[test_african_df["is_african"]].reset_index(drop=True)

    merged_val = np.zeros((len(val_african_df), len(EMOTIONS)), dtype=np.float32)
    merged_test = np.zeros((len(test_african_df), len(EMOTIONS)), dtype=np.float32)
    total_time = 0.0

    for reg in REGION_NAMES:
        slug = reg.lower().replace(" ", "_")
        sub_name = f"txt_4_spec_{slug}"
        sub_dir = PREDS_DIR / sub_name
        vp = np.load(sub_dir / "val_african_probs.npy")
        tp = np.load(sub_dir / "test_african_probs.npy")
        m_sub = json.loads((sub_dir / "metrics.json").read_text(encoding="utf-8"))
        total_time += float(m_sub.get("train_time_sec", 0.0))

        reg_langs = set(AFRICAN_REGIONS[reg])
        v_mask = val_african_df["language"].isin(reg_langs).to_numpy()
        t_mask = test_african_df["language"].isin(reg_langs).to_numpy()
        merged_val[v_mask] = vp[v_mask]
        merged_test[t_mask] = tp[t_mask]

    merged_test = enforce_african_test_determinism(test_african_df, merged_test)
    return save_african_run_and_register(
        model_name=run_name,
        track="text_only",
        family="Regional African Specialists (North/West/East/South, 8ep from txt_1)",
        val_african_df=val_african_df,
        val_african_probs=merged_val,
        val_african_decoy_probs=merged_val,
        test_african_probs=merged_test,
        train_time_sec=total_time,
        notes="4 dedicated regional specialists: North(Darija+25%AR), West(Hausa/Igbo/Yoruba), East(Swahili/Kinyarwanda/Emakhuwa), South(Zulu/Xhosa/Setswana/Ndebele)",
    )


def merge_diversity_mdeberta_afriberta(force: bool = False) -> dict[str, Any]:
    """Combine `txt_5a_mdeberta_v3_base_ep12` and `txt_5b_afriberta_large_ep12` into `txt_5_mdeberta_v3_and_afriberta_large_ep12`."""
    run_name = "txt_5_mdeberta_v3_and_afriberta_large_ep12"
    if (PREDS_DIR / run_name / "metrics.json").is_file() and not force:
        return json.loads((PREDS_DIR / run_name / "metrics.json").read_text(encoding="utf-8"))

    _, _, _, val_african_df, _ = load_st1_african_and_global_splits()
    test_african_df = load_test_data()
    test_african_df = test_african_df[test_african_df["is_african"]].reset_index(drop=True)

    d_a = PREDS_DIR / "txt_5a_mdeberta_v3_base_ep12"
    d_b = PREDS_DIR / "txt_5b_afriberta_large_ep12"
    vp_a, tp_a = np.load(d_a / "val_african_probs.npy"), np.load(d_a / "test_african_probs.npy")
    vp_b, tp_b = np.load(d_b / "val_african_probs.npy"), np.load(d_b / "test_african_probs.npy")
    t_a = json.loads((d_a / "metrics.json").read_text())["train_time_sec"]
    t_b = json.loads((d_b / "metrics.json").read_text())["train_time_sec"]

    gold = val_african_df["label"].to_numpy()
    langs = val_african_df["language"].to_numpy()
    best_alpha, best_f1 = 0.5, -1.0
    for alpha in np.linspace(0.0, 1.0, 41):
        blend = alpha * vp_a + (1.0 - alpha) * vp_b
        preds = np.argmax(blend, axis=-1)
        f1 = float(np.mean([official_lang_macro_f1(gold[langs == l], preds[langs == l]) for l in AFRICAN_LANGUAGES]))
        if f1 > best_f1:
            best_f1 = f1
            best_alpha = float(alpha)

    val_blend = best_alpha * vp_a + (1.0 - best_alpha) * vp_b
    test_blend = enforce_african_test_determinism(test_african_df, best_alpha * tp_a + (1.0 - best_alpha) * tp_b)
    return save_african_run_and_register(
        model_name=run_name,
        track="text_only",
        family="Architectural Diversity Blend (mDeBERTa-v3 + AfriBERTa-Large)",
        val_african_df=val_african_df,
        val_african_probs=val_blend,
        val_african_decoy_probs=val_blend,
        test_african_probs=test_blend,
        train_time_sec=t_a + t_b,
        notes=f"Optimal blend: {best_alpha:.2f}*mDeBERTa-v3-ep12 + {1.0 - best_alpha:.2f}*AfriBERTa-Large-ep12",
    )


def run_txt6_multiscale_dense_knn(device_str: str = "cuda:0", force: bool = False) -> dict[str, Any]:
    """Champion 6: `txt_6_dense_knn_cpt_african11` — Multi-Scale Cosine-Temperature Dense kNN Retriever (k in {7, 15, 25})
    per African language over L2-normalized `txt_1_afroxlmr_large_cpt_multitask_ep12` embeddings!"""
    run_name = "txt_6_dense_knn_cpt_african11"
    if (PREDS_DIR / run_name / "metrics.json").is_file() and not force:
        return json.loads((PREDS_DIR / run_name / "metrics.json").read_text(encoding="utf-8"))

    configure_torch_hpc()
    t0 = time.time()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    _, train_african_df, _, val_african_df, meta = load_st1_african_and_global_splits()
    test_df = load_test_data()
    test_african_df = test_df[test_df["is_african"]].reset_index(drop=True)

    cpt_backbone = str(CHECKPOINTS_DIR / "afroxlmr_large_cpt_african11")
    txt1_state = CHECKPOINTS_DIR / "txt_1_best_state.pt"
    assert txt1_state.is_file(), f"txt_6 requires {txt1_state} from txt_1!"

    tokenizer = AutoTokenizer.from_pretrained(cpt_backbone, use_fast=True)
    model = ChampionAfricanTextModel(
        backbone_path=cpt_backbone,
        num_emotions=len(EMOTIONS),
        num_art_styles=meta["num_art_styles"],
        num_genres=meta["num_genres"],
        multitask=True,
        aux_mlm=True,
    ).float().to(device)
    model.load_state_dict(torch.load(txt1_state, map_location="cpu", weights_only=True), strict=False)
    model.eval()

    print(f"[{run_name}] Extracting normalized txt_1 embeddings for 57,778 train / 3,022 val / 6,044 test African captions...", flush=True)
    tr_ids, tr_mask = tokenize_dataframe(tokenizer, train_african_df)
    va_ids, va_mask = tokenize_dataframe(tokenizer, val_african_df)
    te_ids, te_mask = tokenize_dataframe(tokenizer, test_african_df)

    nw = min(6, DEFAULT_NUM_WORKERS)
    tr_loader = DataLoader(AfricanTextDataset(tr_ids, tr_mask, train_african_df["african_lang_id"].to_numpy()), batch_size=128, shuffle=False, num_workers=nw, pin_memory=True)
    va_loader = DataLoader(AfricanTextDataset(va_ids, va_mask, val_african_df["african_lang_id"].to_numpy()), batch_size=128, shuffle=False, num_workers=nw, pin_memory=True)
    te_loader = DataLoader(AfricanTextDataset(te_ids, te_mask, test_african_df["african_lang_id"].to_numpy()), batch_size=128, shuffle=False, num_workers=nw, pin_memory=True)

    _, tr_emb = predict_text_probs(model, tr_loader, device, use_amp=(device.type == "cuda"), return_embeddings=True)
    _, va_emb = predict_text_probs(model, va_loader, device, use_amp=(device.type == "cuda"), return_embeddings=True)
    _, te_emb = predict_text_probs(model, te_loader, device, use_amp=(device.type == "cuda"), return_embeddings=True)
    assert tr_emb is not None and va_emb is not None and te_emb is not None

    tr_langs = train_african_df["language"].to_numpy()
    tr_labels = train_african_df["label"].to_numpy()
    va_langs = val_african_df["language"].to_numpy()
    te_langs = test_african_df["language"].to_numpy()

    val_probs = np.zeros((len(val_african_df), len(EMOTIONS)), dtype=np.float32)
    test_probs = np.zeros((len(test_african_df), len(EMOTIONS)), dtype=np.float32)
    scales = (7, 15, 25)

    for lang in AFRICAN_LANGUAGES:
        tr_m = (tr_langs == lang)
        va_m = (va_langs == lang)
        te_m = (te_langs == lang)

        bank_e = torch.from_numpy(tr_emb[tr_m]).to(device)  # [N_l, D]
        bank_y = torch.from_numpy(tr_labels[tr_m]).to(device)
        bank_oh = F.one_hot(bank_y, num_classes=len(EMOTIONS)).float()  # [N_l, 8]

        # Select optimal cosine temperature tau on train leave-one-out retrieval (zero val leakage!)
        sub_n = min(1500, bank_e.size(0))
        sim_loo = torch.matmul(bank_e[:sub_n], bank_e.T)
        sim_loo[:, :sub_n].fill_diagonal_(-1e4)
        best_tau, best_loo_f1 = 0.07, -1.0
        for cand_tau in (0.04, 0.07, 0.10, 0.15):
            agg_p = torch.zeros((sub_n, len(EMOTIONS)), device=device)
            for k in scales:
                kk = min(k, bank_e.size(0) - 1)
                top_s, top_i = torch.topk(sim_loo, k=kk, dim=-1)
                w = F.softmax(top_s / cand_tau, dim=-1).unsqueeze(-1)
                agg_p += (w * bank_oh[top_i]).sum(dim=1) / len(scales)
            loo_pred = agg_p.argmax(dim=-1).cpu().numpy()
            f1_loo = official_lang_macro_f1(tr_labels[tr_m][:sub_n], loo_pred)
            if f1_loo > best_loo_f1:
                best_loo_f1 = f1_loo
                best_tau = cand_tau

        for split_mask, split_emb, out_arr in ((va_m, va_emb, val_probs), (te_m, te_emb, test_probs)):
            if not np.any(split_mask):
                continue
            q_e = torch.from_numpy(split_emb[split_mask]).to(device)
            sims = torch.matmul(q_e, bank_e.T)
            agg = torch.zeros((q_e.size(0), len(EMOTIONS)), device=device)
            for k in scales:
                kk = min(k, bank_e.size(0))
                top_s, top_i = torch.topk(sims, k=kk, dim=-1)
                w = F.softmax(top_s / best_tau, dim=-1).unsqueeze(-1)
                agg += (w * bank_oh[top_i]).sum(dim=1) / len(scales)
            out_arr[split_mask] = agg.cpu().numpy().astype(np.float32)

    test_probs = enforce_african_test_determinism(test_african_df, test_probs)
    elapsed = time.time() - t0
    metrics = save_african_run_and_register(
        model_name=run_name,
        track="text_only",
        family="Multi-Scale Dense kNN Retriever (k={7,15,25} on txt_1)",
        val_african_df=val_african_df,
        val_african_probs=val_probs,
        val_african_decoy_probs=val_probs,
        test_african_probs=test_probs,
        train_time_sec=elapsed,
        notes="Same-language multi-scale k in {7, 15, 25} cosine-temperature kNN over L2-normalized txt_1 embeddings (LOO tau tuning)",
    )
    print(f"[{run_name}] DONE | African-11 F1={metrics['macro_f1_african_11']:.4f} ({elapsed:.1f}s)", flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_key",
        required=True,
        choices=["txt_1", "txt_2", "txt_3", "txt_4_region", "txt_4_merge", "txt_5a", "txt_5b", "txt_5_merge", "txt_6"],
    )
    parser.add_argument("--region", default=None, choices=REGION_NAMES)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cpt_large_dir = str(CHECKPOINTS_DIR / "afroxlmr_large_cpt_african11")

    if args.model_key == "txt_1":
        train_curriculum_text_champion(
            run_name="txt_1_afroxlmr_large_cpt_multitask_ep12",
            family="AfroXLMR-Large CPT + Multi-Task + AuxMLM + R-Drop + EMA (12+ ep)",
            backbone_path=cpt_large_dir,
            loss_mode="ce_ls",
            multitask=True,
            aux_mlm=True,
            phase_a_epochs=3,
            phase_b_epochs=10,
            micro_batch_size=32,
            grad_accum=2,
            lr=2.0e-5,
            save_state_path=CHECKPOINTS_DIR / "txt_1_best_state.pt",
            save_encoder_dir=CHECKPOINTS_DIR / "txt_1_encoder_backbone",
            device_str=args.device,
            force=args.force,
        )
    elif args.model_key == "txt_2":
        train_curriculum_text_champion(
            run_name="txt_2_afroxlmr_large_cpt_full_ce_ep12",
            family="AfroXLMR-Large CPT + Full CE + [Lang|Region] + R-Drop + EMA (12+ ep)",
            backbone_path=cpt_large_dir,
            loss_mode="ce",
            multitask=False,
            aux_mlm=False,
            phase_a_epochs=3,
            phase_b_epochs=10,
            micro_batch_size=32,
            grad_accum=2,
            lr=1.8e-5,
            save_encoder_dir=CHECKPOINTS_DIR / "txt_2_encoder_backbone",
            device_str=args.device,
            force=args.force,
        )
    elif args.model_key == "txt_3":
        train_curriculum_text_champion(
            run_name="txt_3_afroxlmr_large_cpt_cb_focal_ep12",
            family="AfroXLMR-Large CPT + Per-Lang African CB-Focal(g=2.0) + R-Drop + EMA (12+ ep)",
            backbone_path=cpt_large_dir,
            loss_mode="per_lang_cb_focal",
            multitask=False,
            aux_mlm=False,
            phase_a_epochs=3,
            phase_b_epochs=10,
            micro_batch_size=32,
            grad_accum=2,
            lr=1.8e-5,
            device_str=args.device,
            force=args.force,
        )
    elif args.model_key == "txt_4_region":
        assert args.region in REGION_NAMES, "--region required for txt_4_region"
        slug = args.region.lower().replace(" ", "_")
        train_curriculum_text_champion(
            run_name=f"txt_4_spec_{slug}",
            family=f"Regional African Specialist ({args.region}, 8ep from txt_1)",
            backbone_path=cpt_large_dir,
            loss_mode="ce_ls",
            multitask=True,
            aux_mlm=False,
            phase_a_epochs=0,
            phase_b_epochs=8,
            micro_batch_size=32,
            grad_accum=1,
            lr=1.0e-5,
            init_state_path=CHECKPOINTS_DIR / "txt_1_best_state.pt",
            region_filter=args.region,
            device_str=args.device,
            force=args.force,
        )
    elif args.model_key == "txt_4_merge":
        merge_regional_text_specialists(force=args.force)
    elif args.model_key == "txt_5a":
        train_curriculum_text_champion(
            run_name="txt_5a_mdeberta_v3_base_ep12",
            family="mDeBERTa-v3-base + Multi-Task + R-Drop + EMA (12+ ep TF32)",
            backbone_path="microsoft/mdeberta-v3-base",
            loss_mode="ce_ls",
            multitask=True,
            aux_mlm=False,
            phase_a_epochs=3,
            phase_b_epochs=10,
            micro_batch_size=32,
            grad_accum=2,
            lr=2.5e-5,
            device_str=args.device,
            force=args.force,
        )
    elif args.model_key == "txt_5b":
        train_curriculum_text_champion(
            run_name="txt_5b_afriberta_large_ep12",
            family="AfriBERTa-Large + Multi-Task + R-Drop + EMA (12 ep African-11)",
            backbone_path="castorini/afriberta_large",
            loss_mode="ce_ls",
            multitask=True,
            aux_mlm=False,
            phase_a_epochs=0,
            phase_b_epochs=12,
            micro_batch_size=64,
            grad_accum=1,
            lr=3.0e-5,
            device_str=args.device,
            force=args.force,
        )
    elif args.model_key == "txt_5_merge":
        merge_diversity_mdeberta_afriberta(force=args.force)
    elif args.model_key == "txt_6":
        run_txt6_multiscale_dense_knn(device_str=args.device, force=args.force)


if __name__ == "__main__":
    main()
