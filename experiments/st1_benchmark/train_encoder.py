"""Part I.B.1 & Part I.D — Unified Multilingual Encoder-Only Trainer & All 6 Supervised Fine-Tuning Strategies.

Supported Encoder Backbones:
- xlm-roberta-base
- Davlan/afro-xlmr-base & Davlan/afro-xlmr-large
- microsoft/mdeberta-v3-base
- distilbert-base-multilingual-cased
- Any Continual Pretraining (LAPT / DAPT / TAPT / Stacked) checkpoint directory

Supported Fine-Tuning Strategies (--ft_strategy):
1. feature_extraction  : Frozen encoder + 2-layer MLP head on [CLS || MaskedMeanPool]
2. full_finetuning     : Uniform LR across encoder + classification head
3. discriminative_ft   : Full ULMFiT recipe (Discriminative Layer-wise LR + Gradual Unfreezing + Slanted Triangular LR)
4. sequential_stilts   : Phase 1 Intermediate-Task Transfer (Sentiment + Genre) -> Phase 2 ST1 8-Emotion FT
5. multitask_ft        : Joint MTDNN Loss (Emotion + 0.3*Sentiment + 0.2*(ArtStyle+Genre) + 0.1*Auxiliary MLM)
6. peft_adapters       : Frozen encoder + Houlsby Bottleneck Adapters (bottleneck=64, near-zero W_up init)
7. peft_lora           : Frozen encoder + LoRA (r=16, alpha=32) across all Attention & FFN projections
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from config import (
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
from losses import ClassBalancedFocalLoss


class EncoderTokenDataset(Dataset):
    def __init__(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        labels: np.ndarray | None = None,
        sentiment_labels: np.ndarray | None = None,
        art_style_labels: np.ndarray | None = None,
        genre_labels: np.ndarray | None = None,
    ) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask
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


class HoulsbyBottleneckAdapter(nn.Module):
    """Exact Houlsby Bottleneck Adapter: h <- h + W_up(GELU(W_down(h))) with W_up initialized near zero."""

    def __init__(self, d_model: int, bottleneck: int = 64) -> None:
        super().__init__()
        self.down = nn.Linear(d_model, bottleneck)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck, d_model)
        nn.init.normal_(self.up.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.up.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.up(self.act(self.down(h)))


class AdaptedTransformerLayerWrapper(nn.Module):
    """Wraps an existing HuggingFace Transformer layer and appends a Houlsby Bottleneck Adapter to hidden states."""

    def __init__(self, base_layer: nn.Module, d_model: int, bottleneck: int = 64) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.adapter = HoulsbyBottleneckAdapter(d_model, bottleneck=bottleneck)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_layer, name)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        out = self.base_layer(*args, **kwargs)
        if isinstance(out, tuple):
            adapted_first = self.adapter(out[0])
            return (adapted_first,) + out[1:]
        elif isinstance(out, torch.Tensor):
            return self.adapter(out)
        return out


def get_encoder_transformer_layers(encoder: nn.Module) -> nn.ModuleList:
    """Locate the transformer layer ModuleList across XLM-R, Afro-XLMR, DeBERTa-v3, and DistilBERT."""
    if hasattr(encoder, "encoder") and hasattr(encoder.encoder, "layer"):
        return encoder.encoder.layer
    if hasattr(encoder, "transformer") and hasattr(encoder.transformer, "layer"):
        return encoder.transformer.layer
    raise ValueError(f"Cannot locate transformer layers on {type(encoder)}")


def inject_houlsby_adapters(encoder: nn.Module, d_model: int, bottleneck: int = 64) -> int:
    for p in encoder.parameters():
        p.requires_grad = False
    layers = get_encoder_transformer_layers(encoder)
    for i in range(len(layers)):
        layers[i] = AdaptedTransformerLayerWrapper(layers[i], d_model=d_model, bottleneck=bottleneck)
    trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    return trainable


def inject_lora(encoder: nn.Module, r: int = 16, alpha: int = 32) -> nn.Module:
    """Inject LoRA across all attention (query/key/value/out) and feed-forward linear modules."""
    target_names: set[str] = set()
    for name, module in encoder.named_modules():
        if isinstance(module, nn.Linear):
            leaf = name.split(".")[-1]
            if any(k in leaf for k in ("query", "key", "value", "dense", "q_lin", "k_lin", "v_lin", "out_lin", "lin1", "lin2", "proj")):
                target_names.add(leaf)
    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=0.1,
        bias="none",
        target_modules=sorted(target_names),
    )
    return get_peft_model(encoder, lora_cfg)


class UnifiedMultilingualEncoderClassifier(nn.Module):
    def __init__(
        self,
        backbone_name_or_path: str,
        num_emotions: int = 8,
        num_art_styles: int = 27,
        num_genres: int = 9,
        dropout: float = 0.2,
        enable_multitask_heads: bool = False,
        enable_mlm_aux: bool = False,
    ) -> None:
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(backbone_name_or_path, attn_implementation="sdpa")
        except Exception:
            self.encoder = AutoModel.from_pretrained(backbone_name_or_path)

        d_model = self.encoder.config.hidden_size
        self.d_model = d_model

        # 2-layer MLP head over [CLS || MaskedMeanPool] (2 * d_model -> d_model -> num_emotions)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_emotions),
        )

        self.enable_multitask_heads = enable_multitask_heads
        if enable_multitask_heads:
            self.sentiment_head = nn.Linear(d_model * 2, 2)
            self.style_head = nn.Linear(d_model * 2, num_art_styles)
            self.genre_head = nn.Linear(d_model * 2, num_genres)

        self.enable_mlm_aux = enable_mlm_aux
        if enable_mlm_aux:
            self.mlm_transform = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.LayerNorm(d_model),
            )
            vocab_size = self.encoder.get_input_embeddings().weight.size(0)
            self.mlm_bias = nn.Parameter(torch.zeros(vocab_size))

    def pool_features(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        cls_vec = last_hidden[:, 0, :]
        mask_f = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        mean_vec = (last_hidden * mask_f).sum(dim=1) / denom
        return torch.cat([cls_vec, mean_vec], dim=-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_hidden: bool = False,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state
        pooled = self.pool_features(last_hidden, attention_mask)
        out: dict[str, torch.Tensor] = {"logits": self.head(pooled), "pooled": pooled}

        if self.enable_multitask_heads:
            out["sentiment_logits"] = self.sentiment_head(pooled)
            out["style_logits"] = self.style_head(pooled)
            out["genre_logits"] = self.genre_head(pooled)
        if return_hidden:
            out["last_hidden"] = last_hidden
        return out

    def compute_auxiliary_mlm_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mask_token_id: int,
        vocab_size: int,
        special_ids: set[int],
        sub_batch: int = 32,
    ) -> torch.Tensor:
        """Compute lightweight 15% Masked LM loss tied to input word embeddings to prevent catastrophic forgetting."""
        B = min(sub_batch, input_ids.size(0))
        ids = input_ids[:B].clone()
        amask = attention_mask[:B]
        labels = ids.clone()

        prob_matrix = torch.full(labels.shape, 0.15, device=ids.device)
        for sp_id in special_ids:
            prob_matrix.masked_fill_(ids == sp_id, 0.0)
        prob_matrix.masked_fill_(amask == 0, 0.0)

        masked_indices = torch.bernoulli(prob_matrix).bool()
        if not masked_indices.any():
            return torch.tensor(0.0, device=ids.device)

        labels[~masked_indices] = -100

        # 80% [MASK], 10% random token, 10% unchanged
        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8, device=ids.device)).bool() & masked_indices
        ids[indices_replaced] = mask_token_id
        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5, device=ids.device)).bool() & masked_indices & (~indices_replaced)
        random_words = torch.randint(vocab_size, labels.shape, dtype=torch.long, device=ids.device)
        ids[indices_random] = random_words[indices_random]

        enc_out = self.encoder(input_ids=ids, attention_mask=amask).last_hidden_state
        active_pos = masked_indices.view(-1)
        active_h = self.mlm_transform(enc_out.reshape(-1, self.d_model)[active_pos])
        emb_weight = self.encoder.get_input_embeddings().weight  # [V, D]
        logits_mlm = F.linear(active_h, emb_weight, self.mlm_bias)
        active_labels = labels.view(-1)[active_pos]
        return F.cross_entropy(logits_mlm.float(), active_labels)


def build_slanted_triangular_lr_lambda(total_steps: int, cut_frac: float = 0.10):
    """ULMFiT Slanted Triangular LR: linear ramp 0 -> 1 over first 10% steps, linear decay 1 -> 0 over remaining 90%."""
    cut = max(1, int(total_steps * cut_frac))

    def lr_lambda(step: int) -> float:
        if step < cut:
            return float(step + 1) / float(cut)
        return max(0.0, 1.0 - float(step - cut) / float(max(1, total_steps - cut)))

    return lr_lambda


def build_discriminative_optimizer(
    model: UnifiedMultilingualEncoderClassifier,
    top_lr: float = 3e-5,
    head_lr: float = 1.5e-4,
    decay: float = 1.35,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    """Assign layer-wise learning rate eta_l = eta_top / (decay^{L - 1 - l})."""
    layers = get_encoder_transformer_layers(model.encoder)
    L = len(layers)
    param_groups: list[dict[str, Any]] = []
    assigned_ids: set[int] = set()

    for l_idx, layer in enumerate(layers):
        layer_lr = top_lr / (decay ** (L - 1 - l_idx))
        params = list(layer.parameters())
        assigned_ids.update(id(p) for p in params)
        param_groups.append({"params": params, "lr": layer_lr, "weight_decay": weight_decay})

    # Remaining encoder parameters (embeddings, final norm) get lowest LR
    emb_lr = top_lr / (decay ** L)
    other_enc_params = [p for p in model.encoder.parameters() if id(p) not in assigned_ids]
    if other_enc_params:
        assigned_ids.update(id(p) for p in other_enc_params)
        param_groups.append({"params": other_enc_params, "lr": emb_lr, "weight_decay": weight_decay})

    # Classification head(s)
    head_params = [p for p in model.parameters() if id(p) not in assigned_ids]
    param_groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})
    return torch.optim.AdamW(param_groups)


def apply_gradual_unfreezing(model: UnifiedMultilingualEncoderClassifier, epoch: int) -> int:
    """ULMFiT Gradual Unfreezing:
    Epoch 1: only head + top 2 layers; Epoch 2: + next 4 layers; Epoch 3+: full network unfrozen.
    """
    layers = get_encoder_transformer_layers(model.encoder)
    L = len(layers)
    if epoch == 1:
        for p in model.encoder.parameters():
            p.requires_grad = False
        for layer in layers[max(0, L - 2) :]:
            for p in layer.parameters():
                p.requires_grad = True
    elif epoch == 2:
        for p in model.encoder.parameters():
            p.requires_grad = False
        for layer in layers[max(0, L - 6) :]:
            for p in layer.parameters():
                p.requires_grad = True
    else:
        for p in model.encoder.parameters():
            p.requires_grad = True

    for p in model.head.parameters():
        p.requires_grad = True
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict_probs(model: UnifiedMultilingualEncoderClassifier, loader: DataLoader, device: torch.device, use_amp: bool = True) -> np.ndarray:
    model.eval()
    probs_all: list[np.ndarray] = []
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda" and use_amp)):
            logits = model(ids, mask)["logits"]
        probs_all.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(probs_all, axis=0)


def run_stilts_phase1(
    model: UnifiedMultilingualEncoderClassifier,
    tr_loader: DataLoader,
    device: torch.device,
    epochs: int = 2,
    lr: float = 2.5e-5,
) -> None:
    """STILTs Phase 1: Intermediate-task fine-tuning on Sentiment (binary) + Artistic Genre (9 classes)."""
    print(f"  [STILTs Phase 1] Pre-finetuning encoder on Binary Sentiment + Artistic Genre for {epochs} epochs...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * len(tr_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, build_slanted_triangular_lr_lambda(total_steps))

    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            mask = batch["attention_mask"]
            max_b = max(8, ((int(mask.sum(dim=1).max().item()) + 7) // 8) * 8)
            ids = batch["input_ids"][:, :max_b].to(device, non_blocking=True)
            mask = mask[:, :max_b].to(device, non_blocking=True)
            y_sent = batch["sentiment_labels"].to(device, non_blocking=True)
            y_genre = batch["genre_labels"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(ids, mask)
                loss = F.cross_entropy(out["sentiment_logits"], y_sent) + 0.5 * F.cross_entropy(out["genre_logits"], y_genre)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += float(loss.item())
        print(f"    [STILTs Phase 1] Epoch {ep}/{epochs} | intermediate_loss={running/len(tr_loader):.4f}", flush=True)

    # Re-initialize the 8-emotion head cleanly for Phase 2 ST1 target fine-tuning
    for m in model.head.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    model.enable_multitask_heads = False


def train_encoder_experiment(
    run_name: str,
    backbone: str,
    ft_strategy: str = "full_finetuning",
    text_format: str = "lang_prefix",
    loss_type: str = "cb_focal",
    epochs: int = 4,
    batch_size: int = 128,
    lr: float = 2.5e-5,
    lr_decay: float = 1.35,
    max_length: int = DEFAULT_MAX_LENGTH,
    device_str: str = "cuda:0",
    save_cls_cache_as: str | None = None,
    patience: int = 0,
    force: bool = False,
) -> dict[str, Any]:
    existing_metrics = PREDS_DIR / run_name / "metrics.json"
    if existing_metrics.is_file() and not force:
        import json

        print(f"[{run_name}] Already evaluated, skipping (pass --force to re-run).")
        return json.loads(existing_metrics.read_text(encoding="utf-8"))

    configure_torch_hpc()
    set_global_seed(SEED)
    t0 = time.time()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    train_df, val_df, meta = load_st1_data()
    test_df = load_test_data()

    print(f"[{run_name}] Loading tokenizer for {backbone} (format={text_format}, strategy={ft_strategy})...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(backbone, use_fast=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(backbone, use_fast=False)

    tr_texts = format_text_input(train_df["caption"], train_df["language"], fmt=text_format)
    va_texts = format_text_input(val_df["caption"], val_df["language"], fmt=text_format)
    te_texts = format_text_input(test_df["caption"], test_df["language"], fmt=text_format)

    def tok_np(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        enc = tokenizer(texts, truncation=True, max_length=max_length, padding="max_length", return_tensors="np")
        return enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)

    tr_ids, tr_mask = tok_np(tr_texts)
    va_ids, va_mask = tok_np(va_texts)
    te_ids, te_mask = tok_np(te_texts)

    need_aux = ft_strategy in ("sequential_stilts", "multitask_ft")
    tr_ds = EncoderTokenDataset(
        tr_ids,
        tr_mask,
        labels=train_df["label"].to_numpy(),
        sentiment_labels=train_df["sentiment_label"].to_numpy() if need_aux else None,
        art_style_labels=train_df["art_style_label"].to_numpy() if need_aux else None,
        genre_labels=train_df["genre_label"].to_numpy() if need_aux else None,
    )
    va_ds = EncoderTokenDataset(va_ids, va_mask, labels=val_df["label"].to_numpy())
    te_ds = EncoderTokenDataset(te_ids, te_mask, labels=None)

    nw = min(8, DEFAULT_NUM_WORKERS)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=True, persistent_workers=(nw > 0), prefetch_factor=4 if nw > 0 else None)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)

    model = UnifiedMultilingualEncoderClassifier(
        backbone_name_or_path=backbone,
        num_emotions=len(EMOTIONS),
        num_art_styles=meta["num_art_styles"],
        num_genres=meta["num_genres"],
        enable_multitask_heads=need_aux,
        enable_mlm_aux=(ft_strategy == "multitask_ft"),
    )

    # Configure FT Strategy
    if ft_strategy == "feature_extraction":
        for p in model.encoder.parameters():
            p.requires_grad = False
        effective_lr = max(lr, 1e-3)
    elif ft_strategy == "peft_adapters":
        n_tr = inject_houlsby_adapters(model.encoder, d_model=model.d_model, bottleneck=64)
        print(f"  [{run_name}] Injected Houlsby Bottleneck Adapters (64d): {n_tr:,} trainable adapter params")
        effective_lr = max(lr, 4e-4)
    elif ft_strategy == "peft_lora":
        model.encoder = inject_lora(model.encoder, r=16, alpha=32)
        effective_lr = max(lr, 3e-4)
    else:
        effective_lr = lr

    # Always keep master weights in float32 (preventing fp16-saved HF checkpoints like Davlan/afro-xlmr-large
    # from underflowing AdamW eps=1e-8 to 0 -> NaN!), while using bfloat16 autocast for non-DeBERTa models!
    is_deberta = "deberta" in backbone.lower()
    model = model.float()
    use_amp = (device.type == "cuda") and (not is_deberta)
    model = model.to(device)

    if ft_strategy == "sequential_stilts":
        run_stilts_phase1(model, tr_loader, device=device, epochs=2, lr=effective_lr)

    if loss_type == "cb_focal":
        emotion_criterion: nn.Module = ClassBalancedFocalLoss(meta["train_class_counts"], beta=0.9999, gamma=2.0).to(device)
    else:
        emotion_criterion = nn.CrossEntropyLoss()

    total_steps = epochs * len(tr_loader)
    if ft_strategy == "discriminative_ft":
        optimizer = build_discriminative_optimizer(model, top_lr=effective_lr, head_lr=effective_lr * 5.0, decay=lr_decay)
    else:
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=effective_lr, weight_decay=0.01)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, build_slanted_triangular_lr_lambda(total_steps, cut_frac=0.10))

    special_ids = set(tokenizer.all_special_ids)
    mask_token_id = tokenizer.mask_token_id if tokenizer.mask_token_id is not None else 0
    vocab_size = model.encoder.get_input_embeddings().weight.size(0)

    best_f1 = -1.0
    best_val_probs = None
    best_state = None
    no_improve = 0
    val_langs = val_df["language"].to_numpy()
    val_gold = val_df["label"].to_numpy()

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[{run_name}] Trainable params: {n_trainable:,} / {n_total:,} ({100.0*n_trainable/n_total:.2f}%) on {device}")

    for epoch in range(1, epochs + 1):
        if ft_strategy == "discriminative_ft":
            unfrozen = apply_gradual_unfreezing(model, epoch)
            print(f"  [{run_name}] Gradual Unfreezing Epoch {epoch}: {unfrozen:,} active params", flush=True)

        model.train()
        running_loss = 0.0
        for step, batch in enumerate(tr_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            mask = batch["attention_mask"]
            max_b = max(8, ((int(mask.sum(dim=1).max().item()) + 7) // 8) * 8)
            ids = batch["input_ids"][:, :max_b].to(device, non_blocking=True)
            mask = mask[:, :max_b].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(ids, mask)
                loss = emotion_criterion(out["logits"], y)

                if ft_strategy == "multitask_ft":
                    y_sent = batch["sentiment_labels"].to(device, non_blocking=True)
                    y_style = batch["art_style_labels"].to(device, non_blocking=True)
                    y_genre = batch["genre_labels"].to(device, non_blocking=True)
                    l_sent = F.cross_entropy(out["sentiment_logits"], y_sent)
                    l_style = F.cross_entropy(out["style_logits"], y_style)
                    l_genre = F.cross_entropy(out["genre_logits"], y_genre)
                    l_mlm = model.compute_auxiliary_mlm_loss(ids, mask, mask_token_id, vocab_size, special_ids, sub_batch=32)
                    loss = loss + 0.3 * l_sent + 0.2 * (l_style + l_genre) + 0.1 * l_mlm

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        val_probs = predict_probs(model, va_loader, device, use_amp=use_amp)
        preds = np.argmax(val_probs, axis=-1)
        cur_f1 = float(np.mean([official_lang_macro_f1(val_gold[val_langs == l], preds[val_langs == l]) for l in np.unique(val_langs)]))
        print(
            f"  [{run_name}] Epoch {epoch}/{epochs} | train_loss={running_loss/len(tr_loader):.4f} | "
            f"val_macro_f1_28={cur_f1:.4f} ({time.time() - t0:.1f}s)",
            flush=True,
        )

        if cur_f1 > best_f1:
            best_f1 = cur_f1
            best_val_probs = val_probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f"  [{run_name}] Early stopping triggered at epoch {epoch}/{epochs} (best_f1={best_f1:.4f})", flush=True)
                break

    assert best_state is not None and best_val_probs is not None
    model.load_state_dict(best_state)
    test_probs = predict_probs(model, te_loader, device, use_amp=use_amp)

    # Optionally save the adapted encoder checkpoint for Multimodal Fusion reuse!
    if save_cls_cache_as:
        ckpt_out = CHECKPOINTS_DIR / save_cls_cache_as
        ckpt_out.mkdir(parents=True, exist_ok=True)
        if hasattr(model.encoder, "merge_and_unload"):
            merged = model.encoder.merge_and_unload()
            merged.save_pretrained(ckpt_out)
        elif ft_strategy != "peft_adapters":
            model.encoder.save_pretrained(ckpt_out)
        tokenizer.save_pretrained(ckpt_out)
        print(f"  [{run_name}] Saved fine-tuned encoder weights -> {ckpt_out}")

    elapsed = time.time() - t0
    family = f"Encoder-Only ({ft_strategy})"
    notes = f"backbone={Path(backbone).name} | fmt={text_format} | loss={loss_type} | epochs={epochs}"
    metrics = save_run_outputs_and_register(
        model_name=run_name,
        track="text_only",
        family=family,
        val_df=val_df,
        val_probs=best_val_probs,
        val_decoy_probs=best_val_probs,
        test_probs=test_probs,
        train_time_sec=elapsed,
        notes=notes,
    )
    print(f"[{run_name}] DONE | Best Val Macro-F1 (28 langs): {metrics['macro_f1_28']:.4f} ({elapsed:.1f}s)")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--backbone", required=True)
    parser.add_argument(
        "--ft_strategy",
        default="full_finetuning",
        choices=[
            "feature_extraction",
            "full_finetuning",
            "discriminative_ft",
            "sequential_stilts",
            "multitask_ft",
            "peft_adapters",
            "peft_lora",
        ],
    )
    parser.add_argument("--text_format", default="lang_prefix", choices=["caption_only", "lang_prefix"])
    parser.add_argument("--loss_type", default="cb_focal", choices=["ce", "cb_focal"])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--lr_decay", type=float, default=1.35)
    parser.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save_encoder_as", default=None)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    train_encoder_experiment(
        run_name=args.run_name,
        backbone=args.backbone,
        ft_strategy=args.ft_strategy,
        text_format=args.text_format,
        loss_type=args.loss_type,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_decay=args.lr_decay,
        max_length=args.max_length,
        device_str=args.device,
        save_cls_cache_as=args.save_encoder_as,
        patience=args.patience,
        force=args.force,
    )


if __name__ == "__main__":
    main()
