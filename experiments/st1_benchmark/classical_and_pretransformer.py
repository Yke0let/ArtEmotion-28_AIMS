"""Part I.A — Statistical N-Gram TF-IDF + L2 Logistic Regression, BiLSTM + Bahdanau Attention (2015), and Kim CNN.

Implements fast, high-throughput pre-Transformer baselines with subword embeddings, AMP, and full Decoy Gate evaluation.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from config import (
    CPU_COUNT,
    DEFAULT_MAX_LENGTH,
    DEFAULT_NUM_WORKERS,
    EMOTIONS,
    SEED,
    configure_torch_hpc,
)
from data_utils import format_text_input, load_st1_data, load_test_data, set_global_seed
from evaluate_st1_gate import official_lang_macro_f1, save_run_outputs_and_register
from losses import ClassBalancedFocalLoss


# ============================================================================
# 1. Statistical N-Gram TF-IDF (Word 1-3 + Char 3-5) + L2 Regularized LogReg
# ============================================================================
def run_ngram_tfidf_logreg() -> None:
    t0 = time.time()
    set_global_seed(SEED)
    train_df, val_df, _ = load_st1_data()
    test_df = load_test_data()

    train_texts = format_text_input(train_df["caption"], train_df["language"], fmt="lang_prefix")
    val_texts = format_text_input(val_df["caption"], val_df["language"], fmt="lang_prefix")
    test_texts = format_text_input(test_df["caption"], test_df["language"], fmt="lang_prefix")

    print("[ngram_tfidf_logreg] Extracting sublinear Word (1-3) + Char (3-5) TF-IDF features...")
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 3),
        sublinear_tf=True,
        max_features=180_000,
        min_df=2,
        dtype=np.float32,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        max_features=220_000,
        min_df=3,
        dtype=np.float32,
    )

    X_tr = hstack([word_vec.fit_transform(train_texts), char_vec.fit_transform(train_texts)]).tocsr()
    X_va = hstack([word_vec.transform(val_texts), char_vec.transform(val_texts)]).tocsr()
    X_te = hstack([word_vec.transform(test_texts), char_vec.transform(test_texts)]).tocsr()
    print(f"[ngram_tfidf_logreg] Feature matrix: {X_tr.shape}")

    y_tr = train_df["label"].to_numpy()
    clf = LogisticRegression(
        C=2.0,
        solver="lbfgs",
        class_weight="balanced",
        max_iter=600,
        n_jobs=-1,
        random_state=SEED,
    )
    clf.fit(X_tr, y_tr)

    val_probs = clf.predict_proba(X_va).astype(np.float32)
    test_probs = clf.predict_proba(X_te).astype(np.float32)
    elapsed = time.time() - t0

    metrics = save_run_outputs_and_register(
        model_name="ngram_tfidf_logreg",
        track="text_only",
        family="Statistical Count/TF-IDF",
        val_df=val_df,
        val_probs=val_probs,
        val_decoy_probs=val_probs,
        test_probs=test_probs,
        train_time_sec=elapsed,
        notes="Word (1-3) + Char (3-5) sublinear TF-IDF + L2 balanced LogisticRegression",
    )
    print(f"[ngram_tfidf_logreg] Val Macro-F1 (28 langs): {metrics['macro_f1_28']:.4f} ({elapsed:.1f}s)")


# ============================================================================
# 2. Pre-Transformer Neural Architectures: BiLSTM + Bahdanau Attention & Kim CNN
# ============================================================================
class SubwordTokenDataset(Dataset):
    def __init__(self, input_ids: np.ndarray, attention_mask: np.ndarray, lang_ids: np.ndarray, labels: np.ndarray | None = None):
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


class BahdanauAttention(nn.Module):
    """Exact Bahdanau (2015) Soft Alignment Attention:
    e_i = v^T tanh(W_h h_i + b), alpha_i = exp(e_i) / sum_j exp(e_j), c = sum_i alpha_i h_i
    """

    def __init__(self, hidden_dim: int, attn_dim: int = 256) -> None:
        super().__init__()
        self.W_h = nn.Linear(hidden_dim, attn_dim, bias=True)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # h: [B, T, H], mask: [B, T]
        energy = self.v(torch.tanh(self.W_h(h))).squeeze(-1)  # [B, T]
        energy = energy.masked_fill(mask == 0, -1e4)
        alpha = F.softmax(energy, dim=-1)  # [B, T]
        context = torch.bmm(alpha.unsqueeze(1), h).squeeze(1)  # [B, H]
        return context


class BiLSTMBahdanauClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 300,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_langs: int = 28,
        num_classes: int = 8,
        dropout: float = 0.3,
        pretrained_embeddings: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=1)
        if pretrained_embeddings is not None:
            with torch.no_grad():
                self.embedding.weight.copy_(pretrained_embeddings)
        self.embed_drop = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = BahdanauAttention(hidden_dim * 2, attn_dim=hidden_dim)
        self.lang_emb = nn.Embedding(num_langs, 32)
        self.norm = nn.LayerNorm(hidden_dim * 2 + 32)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2 + 32, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, lang_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_drop(self.embedding(input_ids))
        h, _ = self.bilstm(x)  # [B, T, 2*H]
        c = self.attention(h, attention_mask)  # [B, 2*H]
        l_vec = self.lang_emb(lang_ids)
        feat = self.norm(torch.cat([c, l_vec], dim=-1))
        return self.classifier(self.drop(feat))


class KimCNNClassifier(nn.Module):
    """Kim (2014) Multi-Scale 1D Text CNN with filter widths k in {2, 3, 4, 5} + Global Max-Over-Time Pooling."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 300,
        num_filters: int = 160,
        kernel_sizes: tuple[int, ...] = (2, 3, 4, 5),
        num_langs: int = 28,
        num_classes: int = 8,
        dropout: float = 0.35,
        pretrained_embeddings: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=1)
        if pretrained_embeddings is not None:
            with torch.no_grad():
                self.embedding.weight.copy_(pretrained_embeddings)
        self.embed_drop = nn.Dropout(dropout)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=k, padding=k // 2)
            for k in kernel_sizes
        ])
        self.lang_emb = nn.Embedding(num_langs, 32)
        total_dim = num_filters * len(kernel_sizes) + 32
        self.norm = nn.LayerNorm(total_dim)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(total_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, lang_ids: torch.Tensor) -> torch.Tensor:
        # Mask out padding tokens before convolution
        x = self.embed_drop(self.embedding(input_ids)) * attention_mask.unsqueeze(-1).to(dtype=self.embedding.weight.dtype)
        x_t = x.transpose(1, 2)  # [B, D, T]
        pooled = [F.gelu(conv(x_t)).amax(dim=-1) for conv in self.convs]
        cat = torch.cat(pooled + [self.lang_emb(lang_ids)], dim=-1)
        return self.classifier(self.drop(self.norm(cat)))


def _tokenize_fast(tokenizer: AutoTokenizer, texts: list[str], max_length: int = DEFAULT_MAX_LENGTH) -> tuple[np.ndarray, np.ndarray]:
    enc = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="np",
    )
    return enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)


def _extract_projected_static_embeddings(embed_dim: int = 300) -> torch.Tensor | None:
    """Initialize static subword table via truncated SVD / random orthogonal projection of XLM-R token embeddings
    so all 28 scripts (African/Asian scripts) start with non-degenerate multilingual subword geometry."""
    try:
        from transformers import AutoModel

        base = AutoModel.from_pretrained("xlm-roberta-base")
        w = base.embeddings.word_embeddings.weight.detach().float()  # [250002, 768]
        if embed_dim == w.shape[1]:
            return w.clone()
        gen = torch.Generator().manual_seed(SEED)
        proj = torch.randn(w.shape[1], embed_dim, generator=gen) / np.sqrt(w.shape[1])
        return (w @ proj).contiguous()
    except Exception:
        return None


def train_pretransformer_neural(arch: str, device_str: str = "cuda:0", epochs: int = 8, batch_size: int = 256) -> None:
    assert arch in ("bilstm_bahdanau_attn", "kim_cnn")
    configure_torch_hpc()
    set_global_seed(SEED)
    t0 = time.time()

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    train_df, val_df, meta = load_st1_data()
    test_df = load_test_data()

    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base", use_fast=True)
    tr_texts = format_text_input(train_df["caption"], train_df["language"], fmt="lang_prefix")
    va_texts = format_text_input(val_df["caption"], val_df["language"], fmt="lang_prefix")
    te_texts = format_text_input(test_df["caption"], test_df["language"], fmt="lang_prefix")

    print(f"[{arch}] Fast parallel Rust tokenization on {len(tr_texts):,} train / {len(va_texts):,} val / {len(te_texts):,} test...")
    tr_ids, tr_mask = _tokenize_fast(tokenizer, tr_texts)
    va_ids, va_mask = _tokenize_fast(tokenizer, va_texts)
    te_ids, te_mask = _tokenize_fast(tokenizer, te_texts)

    tr_ds = SubwordTokenDataset(tr_ids, tr_mask, train_df["lang_id"].to_numpy(), train_df["label"].to_numpy())
    va_ds = SubwordTokenDataset(va_ids, va_mask, val_df["lang_id"].to_numpy(), val_df["label"].to_numpy())
    te_ds = SubwordTokenDataset(te_ids, te_mask, test_df["lang_id"].to_numpy(), None)

    nw = min(8, DEFAULT_NUM_WORKERS)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=True, persistent_workers=(nw > 0), prefetch_factor=4 if nw > 0 else None)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)

    init_emb = _extract_projected_static_embeddings(embed_dim=384)
    if arch == "bilstm_bahdanau_attn":
        model: nn.Module = BiLSTMBahdanauClassifier(vocab_size=tokenizer.vocab_size, embed_dim=384, hidden_dim=256, num_layers=2, pretrained_embeddings=init_emb)
        family_label = "Pre-Transformer RNN + Bahdanau Attn"
        notes = "2-layer BiLSTM + Bahdanau Soft Alignment Attention + CB-Focal Loss"
    else:
        model = KimCNNClassifier(vocab_size=tokenizer.vocab_size, embed_dim=384, num_filters=192, kernel_sizes=(2, 3, 4, 5), pretrained_embeddings=init_emb)
        family_label = "Pre-Transformer 1D Text CNN"
        notes = "Kim CNN parallel Conv1D k={2,3,4,5} + Global MaxPool + CB-Focal Loss"

    model = model.to(device)
    criterion = ClassBalancedFocalLoss(meta["train_class_counts"], beta=0.9999, gamma=1.5).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(tr_loader))

    best_f1 = -1.0
    best_val_probs = None
    best_state = None
    val_langs = val_df["language"].to_numpy()
    val_gold = val_df["label"].to_numpy()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            lids = batch["lang_ids"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(ids, mask, lids)
                loss = criterion(logits, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())

        # Validation
        model.eval()
        val_probs_list = []
        with torch.no_grad():
            for batch in va_loader:
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                lids = batch["lang_ids"].to(device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(ids, mask, lids)
                probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
                val_probs_list.append(probs)

        val_probs = np.concatenate(val_probs_list, axis=0)
        preds = np.argmax(val_probs, axis=-1)
        lang_f1s = [official_lang_macro_f1(val_gold[val_langs == l], preds[val_langs == l]) for l in np.unique(val_langs)]
        cur_f1 = float(np.mean(lang_f1s))
        print(f"  [{arch}] Epoch {epoch}/{epochs} | loss={total_loss/len(tr_loader):.4f} | val_macro_f1_28={cur_f1:.4f}", flush=True)

        if cur_f1 > best_f1:
            best_f1 = cur_f1
            best_val_probs = val_probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None and best_val_probs is not None
    model.load_state_dict(best_state)
    model.eval()

    test_probs_list = []
    with torch.no_grad():
        for batch in te_loader:
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            lids = batch["lang_ids"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(ids, mask, lids)
            test_probs_list.append(F.softmax(logits.float(), dim=-1).cpu().numpy())

    test_probs = np.concatenate(test_probs_list, axis=0)
    elapsed = time.time() - t0

    metrics = save_run_outputs_and_register(
        model_name=arch,
        track="text_only",
        family=family_label,
        val_df=val_df,
        val_probs=best_val_probs,
        val_decoy_probs=best_val_probs,
        test_probs=test_probs,
        train_time_sec=elapsed,
        notes=notes,
    )
    print(f"[{arch}] DONE | Best Val Macro-F1 (28 langs): {metrics['macro_f1_28']:.4f} ({elapsed:.1f}s)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["all", "ngram_tfidf_logreg", "bilstm_bahdanau_attn", "kim_cnn"], default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    if args.model in ("all", "ngram_tfidf_logreg"):
        run_ngram_tfidf_logreg()
    if args.model in ("all", "bilstm_bahdanau_attn"):
        train_pretransformer_neural("bilstm_bahdanau_attn", device_str=args.device, epochs=args.epochs)
    if args.model in ("all", "kim_cnn"):
        train_pretransformer_neural("kim_cnn", device_str=args.device, epochs=args.epochs)


if __name__ == "__main__":
    main()
