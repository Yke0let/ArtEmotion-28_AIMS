"""Part I.B.2 & Part I.B.4 — Encoder-Decoder Seq2Seq (mT5 / AfriTeVa) & Beyond-Transformer State-Space Model (Mamba SSM).

1. Seq2Seq Text-to-Text (`google/mt5-base` / `castorini/afriteva_v2_base`):
   - Encoder input: 'classify emotion [{language}]: {caption}' -> Decoder target: exact emotion name ('amusement', ...)
   - Exact deterministic inference by scoring teacher-forced decoder log-likelihoods of the 8 candidate emotions
     (equivalent to constrained greedy ranking over the 8 valid label strings, producing calibrated probabilities).
2. State-Space Model (`state-spaces/mamba-130m-hf` / `state-spaces/mamba-370m-hf`):
   - Selective SSM in O(L) linear time with classification head on the last valid sequence state + masked mean state.
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

from config import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_NUM_WORKERS,
    EMOTIONS,
    PREDS_DIR,
    SEED,
    configure_torch_hpc,
)
from data_utils import format_text_input, load_st1_data, load_test_data, set_global_seed
from evaluate_st1_gate import official_lang_macro_f1, save_run_outputs_and_register
from losses import ClassBalancedFocalLoss, compute_effective_class_weights
from train_encoder import build_slanted_triangular_lr_lambda


# ============================================================================
# 1. Seq2Seq Text-to-Text (mT5 / AfriTeVa)
# ============================================================================
class Seq2SeqEmotionDataset(Dataset):
    def __init__(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        decoder_labels: np.ndarray | None = None,
        class_ids: np.ndarray | None = None,
    ) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.decoder_labels = decoder_labels
        self.class_ids = class_ids

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "input_ids": torch.from_numpy(self.input_ids[idx]),
            "attention_mask": torch.from_numpy(self.attention_mask[idx]),
        }
        if self.decoder_labels is not None:
            item["labels"] = torch.from_numpy(self.decoder_labels[idx])
        if self.class_ids is not None:
            item["class_id"] = torch.tensor(self.class_ids[idx], dtype=torch.long)
        return item


@torch.no_grad()
def score_seq2seq_candidates(
    model: AutoModelForSeq2SeqLM,
    loader: DataLoader,
    candidate_labels: torch.Tensor,  # [8, L_dec] with -100 for pad
    device: torch.device,
) -> np.ndarray:
    """Deterministic log-likelihood ranking over the 8 official emotion target sequences.

    Encodes each input sequence ONCE with model.get_encoder(), repeats encoder hidden states 8x,
    and scores all 8 target emotion sequences in parallel in a single decoder forward pass!
    """
    model.eval()
    num_cands, dec_len = candidate_labels.shape
    cand_dev = candidate_labels.to(device)
    valid_mask = (cand_dev != -100).float()  # [8, L_dec]
    lengths = valid_mask.sum(dim=-1).clamp(min=1.0)  # [8]

    encoder = model.get_encoder()
    all_probs: list[np.ndarray] = []

    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        B = ids.size(0)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            enc_out = encoder(input_ids=ids, attention_mask=mask)
            # Repeat each encoder state 8 times: [B*8, L_src, D]
            rep_hidden = enc_out.last_hidden_state.repeat_interleave(num_cands, dim=0)
            rep_mask = mask.repeat_interleave(num_cands, dim=0)
            rep_labels = cand_dev.unsqueeze(0).expand(B, -1, -1).reshape(B * num_cands, dec_len)

            from transformers.modeling_outputs import BaseModelOutput

            dec_out = model(
                encoder_outputs=BaseModelOutput(last_hidden_state=rep_hidden),
                attention_mask=rep_mask,
                labels=rep_labels,
            )
            logits = dec_out.logits.float()  # [B*8, L_dec, V]
            log_probs = F.log_softmax(logits, dim=-1)

            safe_targets = rep_labels.clamp(min=0)
            tok_lp = log_probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)  # [B*8, L_dec]
            rep_valid = valid_mask.unsqueeze(0).expand(B, -1, -1).reshape(B * num_cands, dec_len)
            seq_scores = (tok_lp * rep_valid).sum(dim=-1).view(B, num_cands) / lengths.unsqueeze(0)

        probs = F.softmax(seq_scores * 2.0, dim=-1).cpu().numpy()
        all_probs.append(probs)

    return np.concatenate(all_probs, axis=0)


def train_seq2seq_experiment(
    run_name: str,
    backbone: str = "google/mt5-base",
    epochs: int = 4,
    batch_size: int = 64,
    lr: float = 1e-4,
    device_str: str = "cuda:0",
    force: bool = False,
) -> dict[str, Any]:
    existing_metrics = PREDS_DIR / run_name / "metrics.json"
    if existing_metrics.is_file() and not force:
        print(f"[{run_name}] Already evaluated, skipping.")
        return json.loads(existing_metrics.read_text(encoding="utf-8"))

    configure_torch_hpc()
    set_global_seed(SEED)
    t0 = time.time()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    train_df, val_df, meta = load_st1_data()
    test_df = load_test_data()

    print(f"[{run_name}] Loading Seq2Seq {backbone} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = AutoModelForSeq2SeqLM.from_pretrained(backbone).to(device)

    tr_texts = format_text_input(train_df["caption"], train_df["language"], fmt="seq2seq")
    va_texts = format_text_input(val_df["caption"], val_df["language"], fmt="seq2seq")
    te_texts = format_text_input(test_df["caption"], test_df["language"], fmt="seq2seq")

    def tok_src(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        enc = tokenizer(texts, truncation=True, max_length=DEFAULT_MAX_LENGTH, padding="max_length", return_tensors="np")
        return enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)

    tr_ids, tr_mask = tok_src(tr_texts)
    va_ids, va_mask = tok_src(va_texts)
    te_ids, te_mask = tok_src(te_texts)

    # Tokenize the 8 candidate emotion strings once
    cand_enc = tokenizer(EMOTIONS, padding=True, truncation=True, max_length=8, return_tensors="np")
    cand_ids = cand_enc["input_ids"].astype(np.int64)
    cand_ids[cand_ids == tokenizer.pad_token_id] = -100
    candidate_tensor = torch.from_numpy(cand_ids)  # [8, L_dec]

    tr_dec_labels = cand_ids[train_df["label"].to_numpy()]  # [N_train, L_dec]

    tr_ds = Seq2SeqEmotionDataset(tr_ids, tr_mask, decoder_labels=tr_dec_labels, class_ids=train_df["label"].to_numpy())
    va_ds = Seq2SeqEmotionDataset(va_ids, va_mask)
    te_ds = Seq2SeqEmotionDataset(te_ids, te_mask)

    nw = min(8, DEFAULT_NUM_WORKERS)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=True, persistent_workers=(nw > 0))
    va_loader = DataLoader(va_ds, batch_size=min(32, batch_size), shuffle=False, num_workers=nw, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=min(32, batch_size), shuffle=False, num_workers=nw, pin_memory=True)

    cb_weights = compute_effective_class_weights(meta["train_class_counts"], beta=0.9999).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * len(tr_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, build_slanted_triangular_lr_lambda(total_steps, cut_frac=0.10))

    best_f1 = -1.0
    best_val_probs = None
    best_state = None
    val_langs = val_df["language"].to_numpy()
    val_gold = val_df["label"].to_numpy()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            mask_cpu = batch["attention_mask"]
            max_b = max(8, ((int(mask_cpu.sum(dim=1).max().item()) + 7) // 8) * 8)
            ids = batch["input_ids"][:, :max_b].to(device, non_blocking=True)
            mask = mask_cpu[:, :max_b].to(device, non_blocking=True)
            dec_y = batch["labels"].to(device, non_blocking=True)
            cls_y = batch["class_id"].to(device, non_blocking=True)

            # NOTE: T5/mT5 requires bfloat16 (never fp16) to avoid activation overflow
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(input_ids=ids, attention_mask=mask, labels=dec_y)
                logits = out.logits.float()  # [B, L_dec, V]
                per_tok_loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    dec_y.view(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view(ids.size(0), -1)
                tok_mask = (dec_y != -100).float()
                seq_loss = (per_tok_loss * tok_mask).sum(dim=-1) / tok_mask.sum(dim=-1).clamp(min=1.0)
                sample_w = cb_weights[cls_y]
                loss = (seq_loss * sample_w).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        val_probs = score_seq2seq_candidates(model, va_loader, candidate_tensor, device)
        preds = np.argmax(val_probs, axis=-1)
        cur_f1 = float(np.mean([official_lang_macro_f1(val_gold[val_langs == l], preds[val_langs == l]) for l in np.unique(val_langs)]))
        print(
            f"  [{run_name}] Epoch {epoch}/{epochs} | seq2seq_loss={running_loss/len(tr_loader):.4f} | "
            f"val_macro_f1_28={cur_f1:.4f} ({time.time() - t0:.1f}s)",
            flush=True,
        )

        if cur_f1 > best_f1:
            best_f1 = cur_f1
            best_val_probs = val_probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None and best_val_probs is not None
    model.load_state_dict(best_state)
    test_probs = score_seq2seq_candidates(model, te_loader, candidate_tensor, device)
    elapsed = time.time() - t0

    metrics = save_run_outputs_and_register(
        model_name=run_name,
        track="text_only",
        family="Encoder-Decoder Seq2Seq",
        val_df=val_df,
        val_probs=best_val_probs,
        val_decoy_probs=best_val_probs,
        test_probs=test_probs,
        train_time_sec=elapsed,
        notes=f"Seq2Seq {backbone} | Text-to-Text candidate log-likelihood ranking",
    )
    print(f"[{run_name}] DONE | Best Val Macro-F1 (28 langs): {metrics['macro_f1_28']:.4f} ({elapsed:.1f}s)")
    return metrics


# ============================================================================
# 2. Beyond-Transformer Selective State-Space Model (Mamba SSM)
# ============================================================================
@torch.jit.script
def _jit_ssm_loop(
    u: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-efficient O(L) C++ TorchScript bfloat16 selective scan (~7GB VRAM)."""
    bsz, dim, seqlen = u.shape
    nstate = A.shape[1]
    state = torch.zeros((bsz, dim, nstate), dtype=u.dtype, device=u.device)
    outs: list[torch.Tensor] = []
    A_exp = A.unsqueeze(0)
    for t in range(seqlen):
        dt_t = dt[:, :, t]
        u_t = u[:, :, t]
        dA = torch.exp(dt_t.unsqueeze(-1) * A_exp)
        dBu = (dt_t * u_t).unsqueeze(-1) * B[:, t, :].unsqueeze(1)
        state = dA * state + dBu
        out_t = (state * C[:, t, :].unsqueeze(1)).sum(dim=-1)
        outs.append(out_t)
    return torch.stack(outs, dim=-1), state


def _install_fast_mamba_selective_scan() -> None:
    from transformers.models.mamba import modeling_mamba

    def fast_selective_scan(
        hidden_states: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor | None = None,
        z: torch.Tensor | None = None,
        delta_bias: torch.Tensor | None = None,
        delta_softplus: bool = False,
        return_last_state: bool = False,
        **kwargs: Any,
    ) -> Any:
        in_dtype = hidden_states.dtype
        work_dtype = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        dt_w = dt.to(work_dtype)
        if delta_bias is not None:
            dt_w = dt_w + delta_bias.to(work_dtype).unsqueeze(0).unsqueeze(-1)
        if delta_softplus:
            dt_w = F.softplus(dt_w)
        B_t = B.transpose(1, 2).to(work_dtype)
        C_t = C.transpose(1, 2).to(work_dtype)
        out_w, last_state = _jit_ssm_loop(hidden_states.to(work_dtype), dt_w, A.to(work_dtype), B_t, C_t)
        out = out_w.to(in_dtype)
        if D is not None:
            out = out + hidden_states * D.unsqueeze(0).unsqueeze(-1).to(in_dtype)
        if z is not None:
            out = out * F.silu(z)
        if return_last_state:
            return out, last_state.to(in_dtype)
        return out

    modeling_mamba.mamba_selective_scan = fast_selective_scan


class MambaSSMClassifier(nn.Module):
    def __init__(self, backbone: str = "state-spaces/mamba-130m-hf", num_langs: int = 28, num_classes: int = 8, dropout: float = 0.2) -> None:
        super().__init__()
        _install_fast_mamba_selective_scan()
        self.ssm = AutoModel.from_pretrained(backbone).float()
        d_model = self.ssm.config.hidden_size
        self.lang_emb = nn.Embedding(num_langs, 64)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2 + 64, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, lang_ids: torch.Tensor) -> torch.Tensor:
        out = self.ssm(input_ids=input_ids)
        h = out.last_hidden_state  # [B, L, D]
        # Last valid non-padding state in causal O(L) scan + masked mean state
        last_idx = attention_mask.sum(dim=1).clamp(min=1) - 1
        batch_arange = torch.arange(h.size(0), device=h.device)
        h_last = h[batch_arange, last_idx]

        mask_f = attention_mask.unsqueeze(-1).to(h.dtype)
        h_mean = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        feat = torch.cat([h_last, h_mean, self.lang_emb(lang_ids)], dim=-1)
        return self.head(feat)


class SSMTokenDataset(Dataset):
    def __init__(self, input_ids: np.ndarray, attention_mask: np.ndarray, lang_ids: np.ndarray, labels: np.ndarray | None = None) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.lang_ids = lang_ids
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "input_ids": torch.from_numpy(self.input_ids[idx]),
            "attention_mask": torch.from_numpy(self.attention_mask[idx]),
            "lang_ids": torch.tensor(self.lang_ids[idx], dtype=torch.long),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def train_mamba_ssm_experiment(
    run_name: str = "ssm_mamba_130m",
    backbone: str = "state-spaces/mamba-130m-hf",
    epochs: int = 4,
    batch_size: int = 128,
    lr: float = 5e-5,
    device_str: str = "cuda:0",
    force: bool = False,
) -> dict[str, Any]:
    existing_metrics = PREDS_DIR / run_name / "metrics.json"
    if existing_metrics.is_file() and not force:
        print(f"[{run_name}] Already evaluated, skipping.")
        return json.loads(existing_metrics.read_text(encoding="utf-8"))

    configure_torch_hpc()
    set_global_seed(SEED)
    t0 = time.time()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    train_df, val_df, meta = load_st1_data()
    test_df = load_test_data()

    print(f"[{run_name}] Loading Selective State-Space Model {backbone} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    tr_texts = format_text_input(train_df["caption"], train_df["language"], fmt="lang_prefix")
    va_texts = format_text_input(val_df["caption"], val_df["language"], fmt="lang_prefix")
    te_texts = format_text_input(test_df["caption"], test_df["language"], fmt="lang_prefix")

    def tok_ssm(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        enc = tokenizer(texts, truncation=True, max_length=64, padding="max_length", return_tensors="np")
        return enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)

    tr_ids, tr_mask = tok_ssm(tr_texts)
    va_ids, va_mask = tok_ssm(va_texts)
    te_ids, te_mask = tok_ssm(te_texts)

    tr_ds = SSMTokenDataset(tr_ids, tr_mask, train_df["lang_id"].to_numpy(), train_df["label"].to_numpy())
    va_ds = SSMTokenDataset(va_ids, va_mask, val_df["lang_id"].to_numpy(), val_df["label"].to_numpy())
    te_ds = SSMTokenDataset(te_ids, te_mask, test_df["lang_id"].to_numpy(), None)

    nw = min(8, DEFAULT_NUM_WORKERS)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=True, persistent_workers=(nw > 0))
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)

    model = MambaSSMClassifier(backbone=backbone).to(device)
    criterion = ClassBalancedFocalLoss(meta["train_class_counts"], beta=0.9999, gamma=2.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * len(tr_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, build_slanted_triangular_lr_lambda(total_steps, cut_frac=0.10))

    best_f1 = -1.0
    best_val_probs = None
    best_state = None
    val_langs = val_df["language"].to_numpy()
    val_gold = val_df["label"].to_numpy()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        ep_t0 = time.time()
        for batch in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            mask_cpu = batch["attention_mask"]
            max_b = max(8, ((int(mask_cpu.sum(dim=1).max().item()) + 7) // 8) * 8)
            ids = batch["input_ids"][:, :max_b].to(device, non_blocking=True)
            mask = mask_cpu[:, :max_b].to(device, non_blocking=True)
            lids = batch["lang_ids"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(ids, mask, lids)
                loss = criterion(logits, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        throughput = len(tr_ds) / max(1e-3, time.time() - ep_t0)
        model.eval()
        vp_list = []
        with torch.no_grad():
            for batch in va_loader:
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                lids = batch["lang_ids"].to(device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(ids, mask, lids)
                vp_list.append(F.softmax(logits.float(), dim=-1).cpu().numpy())

        val_probs = np.concatenate(vp_list, axis=0)
        preds = np.argmax(val_probs, axis=-1)
        cur_f1 = float(np.mean([official_lang_macro_f1(val_gold[val_langs == l], preds[val_langs == l]) for l in np.unique(val_langs)]))
        peak_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
        print(
            f"  [{run_name}] Epoch {epoch}/{epochs} | loss={running_loss/len(tr_loader):.4f} | "
            f"val_macro_f1_28={cur_f1:.4f} | {throughput:.0f} samples/s | peak_VRAM={peak_gb:.2f}GB",
            flush=True,
        )

        if cur_f1 > best_f1:
            best_f1 = cur_f1
            best_val_probs = val_probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None and best_val_probs is not None
    model.load_state_dict(best_state)
    model.eval()
    tp_list = []
    with torch.no_grad():
        for batch in te_loader:
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            lids = batch["lang_ids"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(ids, mask, lids)
            tp_list.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
    test_probs = np.concatenate(tp_list, axis=0)
    elapsed = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0

    metrics = save_run_outputs_and_register(
        model_name=run_name,
        track="text_only",
        family="Beyond-Transformer SSM (Linear O(L))",
        val_df=val_df,
        val_probs=best_val_probs,
        val_decoy_probs=best_val_probs,
        test_probs=test_probs,
        train_time_sec=elapsed,
        notes=f"Selective State-Space {backbone} | peak_VRAM={peak_gb:.2f}GB",
    )
    print(f"[{run_name}] DONE | Best Val Macro-F1 (28 langs): {metrics['macro_f1_28']:.4f} ({elapsed:.1f}s)")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", required=True, choices=["seq2seq", "mamba"])
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.arch == "seq2seq":
        train_seq2seq_experiment(
            run_name=args.run_name,
            backbone=args.backbone,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device_str=args.device,
            force=args.force,
        )
    else:
        train_mamba_ssm_experiment(
            run_name=args.run_name,
            backbone=args.backbone,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device_str=args.device,
            force=args.force,
        )


if __name__ == "__main__":
    main()
