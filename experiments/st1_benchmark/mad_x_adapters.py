"""Lab 002 — MAD-X: An Adapter-Based Framework for Multi-Task Cross-Lingual Transfer (Pfeiffer et al., EMNLP 2020).

Implements the modular 2-Stage MAD-X Architecture on a 100% Frozen Multilingual Encoder (`Davlan/afro-xlmr-base` or `xlm-roberta-base`):
1. Stage 1 — Language Adapters (LAs, bottleneck r=32) + Invertible Embedding Adapters (NICE coupling, r=32):
   - One dedicated Language Adapter module per language across all 28 ST1 languages in every Transformer layer.
   - Trained rapidly via Masked Language Modeling (15% dynamic 80/10/10 MLM / TAFT) strictly on unlabeled `train` split captions of each language while backbone & `lm_head` remain 100% frozen.
2. Stage 2 — Shared Task Adapter (TA, bottleneck r=64) for ST1 8-Emotion Classification:
   - Placed directly ON TOP of the active (frozen) Language Adapter of the example's language in every Transformer layer:
       h_LA = h + W_up^{LA(lang)}(GELU(W_down^{LA(lang)}(h)))
       h_TA = h_LA + W_up^{TA}(GELU(W_down^{TA}(h_LA)))
   - Vectorized `torch.bmm` per-sample routing supports mixed-language mini-batches at full Tensor-Core GPU speed.
   - Trains ONLY the shared Task Adapter + 8-Emotion Classification Head on ST1 while the backbone and all 28 Language Adapters are frozen.

Strictly deterministic Text-Only model (depends only on caption + language -> 100.00% Decoy Gate agreement).
Evaluated and registered via `evaluate_st1_gate.py` under `mad_x_adapters`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    get_cosine_schedule_with_warmup,
)

from config import (
    ALL_LANGUAGES,
    CHECKPOINTS_DIR,
    DEFAULT_MAX_LENGTH,
    DEFAULT_NUM_WORKERS,
    EMOTIONS,
    LANG_TO_ID,
    PREDS_DIR,
    SEED,
    configure_torch_hpc,
)
from data_utils import format_text_input, load_st1_data, load_test_data, load_unlabeled_train_corpus, set_global_seed
from evaluate_st1_gate import official_lang_macro_f1, save_run_outputs_and_register
from losses import ClassBalancedFocalLoss
from train_encoder import build_slanted_triangular_lr_lambda


class FastTextMLMDataset(Dataset):
    def __init__(self, encodings: dict[str, list[list[int]]]) -> None:
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }


class MADXClassificationDataset(Dataset):
    def __init__(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        lang_ids: np.ndarray,
        labels: np.ndarray | None = None,
    ) -> None:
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


class InvertibleLanguageAdapterBank(nn.Module):
    """Pfeiffer et al. (2020) Section 3.2 NICE Invertible Adapter bank across 28 languages.

    Splits token embeddings e = [e1, e2] of dim d into two d/2 halves:
      Forward (input embeddings):  o1 = e1 + F_lang(e2),  o2 = e2 + G_lang(o1)
      Inverse (before MLM head):   e2 = o2 - G_lang(o1),  e1 = o1 - F_lang(e2)
    """

    def __init__(self, num_langs: int, d_model: int, bottleneck: int = 32) -> None:
        super().__init__()
        assert d_model % 2 == 0
        half = d_model // 2
        self.half = half
        self.num_langs = num_langs
        self.bottleneck = bottleneck

        scale = 1.0 / np.sqrt(half)
        self.f_down_w = nn.Parameter(torch.randn(num_langs, half, bottleneck) * scale)
        self.f_down_b = nn.Parameter(torch.zeros(num_langs, bottleneck))
        self.f_up_w = nn.Parameter(torch.randn(num_langs, bottleneck, half) * 1e-3)
        self.f_up_b = nn.Parameter(torch.zeros(num_langs, half))

        self.g_down_w = nn.Parameter(torch.randn(num_langs, half, bottleneck) * scale)
        self.g_down_b = nn.Parameter(torch.zeros(num_langs, bottleneck))
        self.g_up_w = nn.Parameter(torch.randn(num_langs, bottleneck, half) * 1e-3)
        self.g_up_b = nn.Parameter(torch.zeros(num_langs, half))
        self.act = nn.GELU()

    def _apply_sub(
        self,
        x: torch.Tensor,
        down_w: torch.Tensor,
        down_b: torch.Tensor,
        up_w: torch.Tensor,
        up_b: torch.Tensor,
        lang_ids: int | torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(lang_ids, int):
            h = self.act(torch.matmul(x, down_w[lang_ids]) + down_b[lang_ids])
            return torch.matmul(h, up_w[lang_ids]) + up_b[lang_ids]
        # Mixed-language batch routing via bmm: x is [B, L, half], lang_ids is [B]
        dw = down_w[lang_ids]                    # [B, half, r]
        db = down_b[lang_ids].unsqueeze(1)       # [B, 1, r]
        uw = up_w[lang_ids]                      # [B, r, half]
        ub = up_b[lang_ids].unsqueeze(1)         # [B, 1, half]
        h = self.act(torch.bmm(x, dw) + db)
        return torch.bmm(h, uw) + ub

    def forward(self, e: torch.Tensor, lang_ids: int | torch.Tensor) -> torch.Tensor:
        e1, e2 = e[..., : self.half], e[..., self.half :]
        o1 = e1 + self._apply_sub(e2, self.f_down_w, self.f_down_b, self.f_up_w, self.f_up_b, lang_ids)
        o2 = e2 + self._apply_sub(o1, self.g_down_w, self.g_down_b, self.g_up_w, self.g_up_b, lang_ids)
        return torch.cat([o1, o2], dim=-1)

    def inverse(self, o: torch.Tensor, lang_ids: int | torch.Tensor) -> torch.Tensor:
        o1, o2 = o[..., : self.half], o[..., self.half :]
        e2 = o2 - self._apply_sub(o1, self.g_down_w, self.g_down_b, self.g_up_w, self.g_up_b, lang_ids)
        e1 = o1 - self._apply_sub(e2, self.f_down_w, self.f_down_b, self.f_up_w, self.f_up_b, lang_ids)
        return torch.cat([e1, e2], dim=-1)


class MADXRoutingState:
    """Thread-local / model-level routing context passing active language IDs and stage mode into wrapped layers."""

    def __init__(self) -> None:
        self.lang_ids: int | torch.Tensor = 0
        self.use_task_adapter: bool = False


class MADXLayerAdapters(nn.Module):
    """Per-layer MAD-X module:
    1. Language Adapter Bank across 28 languages (bottleneck r_la = 32)
    2. Shared Task Adapter stacked on top of the active Language Adapter (bottleneck r_ta = 64)
    """

    def __init__(self, num_langs: int, d_model: int, r_la: int = 32, r_ta: int = 64) -> None:
        super().__init__()
        scale = 1.0 / np.sqrt(d_model)
        # 28 Language Adapters
        self.la_down_w = nn.Parameter(torch.randn(num_langs, d_model, r_la) * scale)
        self.la_down_b = nn.Parameter(torch.zeros(num_langs, r_la))
        self.la_up_w = nn.Parameter(torch.randn(num_langs, r_la, d_model) * 1e-3)
        self.la_up_b = nn.Parameter(torch.zeros(num_langs, d_model))

        # Shared Task Adapter (stacked on top of Language Adapter output)
        self.ta_down = nn.Linear(d_model, r_ta)
        self.ta_up = nn.Linear(r_ta, d_model)
        nn.init.normal_(self.ta_up.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.ta_up.bias)
        self.act = nn.GELU()

    def forward_la(self, x: torch.Tensor, lang_ids: int | torch.Tensor) -> torch.Tensor:
        if isinstance(lang_ids, int):
            h = self.act(torch.matmul(x, self.la_down_w[lang_ids]) + self.la_down_b[lang_ids])
            return x + torch.matmul(h, self.la_up_w[lang_ids]) + self.la_up_b[lang_ids]
        dw = self.la_down_w[lang_ids]                  # [B, d, r_la]
        db = self.la_down_b[lang_ids].unsqueeze(1)     # [B, 1, r_la]
        uw = self.la_up_w[lang_ids]                    # [B, r_la, d]
        ub = self.la_up_b[lang_ids].unsqueeze(1)       # [B, 1, d]
        h = self.act(torch.bmm(x, dw) + db)
        return x + torch.bmm(h, uw) + ub

    def forward_ta(self, x_la: torch.Tensor) -> torch.Tensor:
        return x_la + self.ta_up(self.act(self.ta_down(x_la)))


class MADXWrappedTransformerLayer(nn.Module):
    """Wraps a frozen RoBERTa/XLM-R Transformer layer with MAD-X Language Adapter + stacked Task Adapter."""

    def __init__(
        self,
        base_layer: nn.Module,
        routing_state: MADXRoutingState,
        num_langs: int,
        d_model: int,
        r_la: int = 32,
        r_ta: int = 64,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.routing_state = routing_state
        self.madx = MADXLayerAdapters(num_langs=num_langs, d_model=d_model, r_la=r_la, r_ta=r_ta)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_layer, name)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        out = self.base_layer(*args, **kwargs)
        hidden = out[0] if isinstance(out, tuple) else out
        h_la = self.madx.forward_la(hidden, self.routing_state.lang_ids)
        h_final = self.madx.forward_ta(h_la) if self.routing_state.use_task_adapter else h_la
        if isinstance(out, tuple):
            return (h_final,) + out[1:]
        return h_final


class MADXCrossLingualModel(nn.Module):
    """Complete MAD-X model supporting Stage 1 (per-language MLM) and Stage 2 (stacked Task Adapter ST1 classification)."""

    def __init__(
        self,
        backbone_name: str = "Davlan/afro-xlmr-base",
        num_langs: int = 28,
        num_emotions: int = 8,
        r_la: int = 32,
        r_ta: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        try:
            self.mlm_model = AutoModelForMaskedLM.from_pretrained(backbone_name, attn_implementation="sdpa")
        except Exception:
            self.mlm_model = AutoModelForMaskedLM.from_pretrained(backbone_name)

        # Freeze 100% of pretrained backbone + MLM head
        for p in self.mlm_model.parameters():
            p.requires_grad = False

        self.roberta = self.mlm_model.roberta
        self.lm_head = self.mlm_model.lm_head
        d_model = self.roberta.config.hidden_size
        self.d_model = d_model
        self.num_langs = num_langs
        self.r_la = r_la
        self.r_ta = r_ta

        self.routing_state = MADXRoutingState()
        self.inv_adapter = InvertibleLanguageAdapterBank(num_langs=num_langs, d_model=d_model, bottleneck=r_la)

        # Hook invertible adapter onto roberta.embeddings output
        orig_embeddings = self.roberta.embeddings
        routing_ref = self.routing_state
        inv_ref = self.inv_adapter

        class _InvertibleAdaptedEmbeddings(nn.Module):
            def __init__(self, base_emb: nn.Module) -> None:
                super().__init__()
                self.base_emb = base_emb

            def __getattr__(self, name: str) -> Any:
                try:
                    return super().__getattr__(name)
                except AttributeError:
                    return getattr(self.base_emb, name)

            def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
                emb = self.base_emb(*args, **kwargs)
                return inv_ref(emb, routing_ref.lang_ids)

        self.roberta.embeddings = _InvertibleAdaptedEmbeddings(orig_embeddings)

        # Wrap every Transformer layer with MAD-X Language + Task Adapters
        layers = self.roberta.encoder.layer
        self.madx_layers = nn.ModuleList()
        for i in range(len(layers)):
            wrapped = MADXWrappedTransformerLayer(
                base_layer=layers[i],
                routing_state=self.routing_state,
                num_langs=num_langs,
                d_model=d_model,
                r_la=r_la,
                r_ta=r_ta,
            )
            layers[i] = wrapped
            self.madx_layers.append(wrapped.madx)

        # Stage 2 Classification Head on [CLS || MaskedMeanPool]
        self.cls_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_emotions),
        )

    def set_stage1_language_mode(self) -> list[nn.Parameter]:
        """Enable gradients ONLY on Language Adapters + Invertible Adapters; freeze backbone, lm_head, Task Adapter & cls_head."""
        self.routing_state.use_task_adapter = False
        for p in self.parameters():
            p.requires_grad = False
        la_params: list[nn.Parameter] = []
        for p in self.inv_adapter.parameters():
            p.requires_grad = True
            la_params.append(p)
        for m in self.madx_layers:
            for p in (m.la_down_w, m.la_down_b, m.la_up_w, m.la_up_b):
                p.requires_grad = True
                la_params.append(p)
        return la_params

    def set_stage2_task_mode(self) -> list[nn.Parameter]:
        """Freeze backbone AND all 28 Language Adapters + Invertible Adapters; train ONLY Shared Task Adapter + cls_head."""
        self.routing_state.use_task_adapter = True
        for p in self.parameters():
            p.requires_grad = False
        ta_params: list[nn.Parameter] = []
        for m in self.madx_layers:
            for p in m.ta_down.parameters():
                p.requires_grad = True
                ta_params.append(p)
            for p in m.ta_up.parameters():
                p.requires_grad = True
                ta_params.append(p)
        for p in self.cls_head.parameters():
            p.requires_grad = True
            ta_params.append(p)
        return ta_params

    def save_language_adapters(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "inv_adapter": self.inv_adapter.state_dict(),
            "la_layers": [
                {
                    "la_down_w": m.la_down_w.detach().cpu(),
                    "la_down_b": m.la_down_b.detach().cpu(),
                    "la_up_w": m.la_up_w.detach().cpu(),
                    "la_up_b": m.la_up_b.detach().cpu(),
                }
                for m in self.madx_layers
            ],
        }
        torch.save(state, path)

    def load_language_adapters(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.inv_adapter.load_state_dict(state["inv_adapter"])
        for m, l_state in zip(self.madx_layers, state["la_layers"]):
            m.la_down_w.data.copy_(l_state["la_down_w"])
            m.la_down_b.data.copy_(l_state["la_down_b"])
            m.la_up_w.data.copy_(l_state["la_up_w"])
            m.la_up_b.data.copy_(l_state["la_up_b"])

    def forward_mlm_single_language(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        lang_id: int,
    ) -> torch.Tensor:
        """Stage 1 MLM forward for a single language `lang_id` using sparse masked-token projection + NICE inverse."""
        self.routing_state.lang_ids = lang_id
        self.routing_state.use_task_adapter = False
        seq_out = self.roberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # Invert embedding space adaptation before frozen tied lm_head (Pfeiffer et al. 2020)
        seq_inv = self.inv_adapter.inverse(seq_out, lang_id)
        flat_labels = labels.view(-1)
        active = flat_labels != -100
        if not active.any():
            return seq_inv.sum() * 0.0
        active_h = seq_inv.reshape(-1, seq_inv.size(-1))[active]
        active_logits = self.lm_head(active_h)
        return F.cross_entropy(active_logits.float(), flat_labels[active])

    def forward_classify(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        lang_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Stage 2 ST1 forward routing each sample through its frozen Language Adapter -> trainable Shared Task Adapter."""
        self.routing_state.lang_ids = lang_ids
        self.routing_state.use_task_adapter = True
        H = self.roberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls_tok = H[:, 0, :]
        mask_f = attention_mask.unsqueeze(-1).type_as(H)
        mean_tok = (H * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        pooled = torch.cat([cls_tok, mean_tok], dim=-1)
        return self.cls_head(pooled)


@torch.no_grad()
def predict_madx_probs(
    model: MADXCrossLingualModel,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    use_amp = device.type == "cuda"
    chunks: list[np.ndarray] = []
    for batch in loader:
        mask_cpu = batch["attention_mask"]
        max_b = max(8, ((int(mask_cpu.sum(dim=1).max().item()) + 7) // 8) * 8)
        ids = batch["input_ids"][:, :max_b].to(device, non_blocking=True)
        mask = mask_cpu[:, :max_b].to(device, non_blocking=True)
        lids = batch["lang_ids"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model.forward_classify(ids, mask, lids)
            probs = F.softmax(logits.float(), dim=-1)
        chunks.append(probs.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def train_stage1_language_adapters(
    model: MADXCrossLingualModel,
    tokenizer: AutoTokenizer,
    la_ckpt_path: Path,
    device: torch.device,
    la_epochs: int = 3,
    batch_size: int = 128,
    la_lr: float = 1e-3,
    max_length: int = DEFAULT_MAX_LENGTH,
    force: bool = False,
) -> float:
    if la_ckpt_path.is_file() and not force:
        print(f"[MAD-X Stage 1] Loading pre-trained 28 Language Adapters from {la_ckpt_path}", flush=True)
        model.load_language_adapters(la_ckpt_path)
        return 0.0

    t0 = time.time()
    train_raw = load_unlabeled_train_corpus()
    model.set_stage1_language_mode()
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15, pad_to_multiple_of=8)

    per_lang_params = sum(p.numel() for p in model.parameters() if p.requires_grad) // len(ALL_LANGUAGES)
    print(
        f"[MAD-X Stage 1] Training 28 Dedicated Language Adapters (r={model.r_la}, ~{per_lang_params:,} params/lang) "
        f"via 15% MLM ({la_epochs} epochs/lang) on {device}...",
        flush=True,
    )

    for lang_idx, lang_name in enumerate(ALL_LANGUAGES):
        lang_id = LANG_TO_ID[lang_name]
        sub_df = train_raw[train_raw["language"] == lang_name]
        texts = [str(c) for c in sub_df["caption"].tolist()]
        encodings = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
        ds = FastTextMLMDataset(encodings)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collator, num_workers=2, pin_memory=True)

        # Create fresh AdamW per language so weight_decay=0.01 NEVER decays inactive languages' adapter weights!
        # Since all 28 languages share the stacked Parameter tensors, disable global weight_decay and apply decoupled L2 ONLY to slice `lang_id`!
        active_tensors = (
            list(model.inv_adapter.parameters())
            + [m.la_down_w for m in model.madx_layers]
            + [m.la_down_b for m in model.madx_layers]
            + [m.la_up_w for m in model.madx_layers]
            + [m.la_up_b for m in model.madx_layers]
        )
        optimizer = torch.optim.AdamW(active_tensors, lr=la_lr, weight_decay=0.0)
        total_steps = max(1, la_epochs * len(loader))
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(4, int(0.1 * total_steps)), num_training_steps=total_steps)

        model.train()
        first_loss, last_loss = 0.0, 0.0
        for ep in range(1, la_epochs + 1):
            ep_loss = 0.0
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                lbls = batch["labels"].to(device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = model.forward_mlm_single_language(ids, mask, lbls, lang_id=lang_id)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(active_tensors, 1.0)
                # Decoupled weight decay strictly on `lang_id` slice
                with torch.no_grad():
                    cur_lr = scheduler.get_last_lr()[0]
                    for p in active_tensors:
                        if p.ndim >= 2:
                            p.data[lang_id].mul_(1.0 - cur_lr * 0.01)
                optimizer.step()
                scheduler.step()
                ep_loss += float(loss.item())
            mean_ep = ep_loss / max(1, len(loader))
            if ep == 1:
                first_loss = mean_ep
            last_loss = mean_ep

        if (lang_idx + 1) % 4 == 0 or (lang_idx + 1) == len(ALL_LANGUAGES):
            print(
                f"  [MAD-X LA {lang_idx+1:02d}/28 | {lang_name:<12s}] samples={len(texts):,} | "
                f"mlm_loss: {first_loss:.4f} -> {last_loss:.4f} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    model.save_language_adapters(la_ckpt_path)
    dur = time.time() - t0
    print(f"[MAD-X Stage 1] Saved all 28 Language Adapters -> {la_ckpt_path} ({dur:.1f}s)", flush=True)
    return dur


def run_mad_x_experiment(
    run_name: str = "mad_x_adapters",
    backbone: str = "Davlan/afro-xlmr-base",
    r_la: int = 32,
    r_ta: int = 64,
    la_epochs: int = 3,
    ta_epochs: int = 6,
    patience: int = 2,
    batch_size: int = 128,
    la_lr: float = 1e-3,
    ta_lr: float = 4e-4,
    loss_type: str = "ce",
    text_format: str = "lang_prefix",
    device_str: str = "cuda:0",
    force: bool = False,
) -> dict[str, Any]:
    existing_metrics = PREDS_DIR / run_name / "metrics.json"
    if existing_metrics.is_file() and not force:
        print(f"[{run_name}] Already evaluated, skipping (pass --force to re-run).")
        return json.loads(existing_metrics.read_text(encoding="utf-8"))

    configure_torch_hpc()
    set_global_seed(SEED)
    t0 = time.time()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    train_df, val_df, meta = load_st1_data()
    test_df = load_test_data()
    test_lang_ids = test_df["language"].map(LANG_TO_ID).fillna(LANG_TO_ID["English"]).astype(np.int64).to_numpy()

    tokenizer = AutoTokenizer.from_pretrained(backbone, use_fast=True)
    model = MADXCrossLingualModel(
        backbone_name=backbone,
        num_langs=len(ALL_LANGUAGES),
        num_emotions=len(EMOTIONS),
        r_la=r_la,
        r_ta=r_ta,
    ).float().to(device)

    backbone_tag = Path(backbone).name.replace("/", "_")
    la_ckpt_path = CHECKPOINTS_DIR / f"mad_x_la28_r{r_la}_{backbone_tag}.pt"

    # Stage 1: Language Adapters (TAFT / MLM per language)
    train_stage1_language_adapters(
        model=model,
        tokenizer=tokenizer,
        la_ckpt_path=la_ckpt_path,
        device=device,
        la_epochs=la_epochs,
        batch_size=batch_size,
        la_lr=la_lr,
        force=force,
    )

    # Stage 2: Freeze Backbone + 28 Language Adapters, Train Shared Task Adapter + Head on ST1
    ta_params = model.set_stage2_task_mode()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in ta_params)
    print(
        f"[{run_name} Stage 2] Frozen Backbone + Frozen 28 LAs (r={r_la}) | "
        f"Trainable Task Adapter (r={r_ta}) + Head: {trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / total_params:.2f}%)",
        flush=True,
    )

    tr_texts = format_text_input(train_df["caption"], train_df["language"], fmt=text_format)
    va_texts = format_text_input(val_df["caption"], val_df["language"], fmt=text_format)
    te_texts = format_text_input(test_df["caption"], test_df["language"], fmt=text_format)

    def tok_np(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        enc = tokenizer(texts, truncation=True, max_length=DEFAULT_MAX_LENGTH, padding="max_length", return_tensors="np")
        return enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)

    tr_ids, tr_mask = tok_np(tr_texts)
    va_ids, va_mask = tok_np(va_texts)
    te_ids, te_mask = tok_np(te_texts)

    tr_ds = MADXClassificationDataset(tr_ids, tr_mask, train_df["lang_id"].to_numpy(), train_df["label"].to_numpy())
    va_ds = MADXClassificationDataset(va_ids, va_mask, val_df["lang_id"].to_numpy(), val_df["label"].to_numpy())
    te_ds = MADXClassificationDataset(te_ids, te_mask, test_lang_ids, labels=None)

    nw = min(8, DEFAULT_NUM_WORKERS)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=True, persistent_workers=(nw > 0), prefetch_factor=4 if nw > 0 else None)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)

    if loss_type == "cb_focal":
        criterion: nn.Module = ClassBalancedFocalLoss(meta["train_class_counts"], beta=0.9999, gamma=1.5).to(device)
    else:
        criterion = nn.CrossEntropyLoss()

    total_steps = ta_epochs * len(tr_loader)
    optimizer = torch.optim.AdamW(ta_params, lr=ta_lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, build_slanted_triangular_lr_lambda(total_steps, cut_frac=0.10))

    val_langs = val_df["language"].to_numpy()
    val_gold = val_df["label"].to_numpy()
    best_f1 = -1.0
    best_val_probs = None
    best_ta_state = None
    no_improve = 0

    for epoch in range(1, ta_epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            mask_cpu = batch["attention_mask"]
            max_b = max(8, ((int(mask_cpu.sum(dim=1).max().item()) + 7) // 8) * 8)
            ids = batch["input_ids"][:, :max_b].to(device, non_blocking=True)
            mask = mask_cpu[:, :max_b].to(device, non_blocking=True)
            lids = batch["lang_ids"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model.forward_classify(ids, mask, lids)
                loss = criterion(logits, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(ta_params, 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        val_probs = predict_madx_probs(model, va_loader, device)
        preds = np.argmax(val_probs, axis=-1)
        cur_f1 = float(np.mean([official_lang_macro_f1(val_gold[val_langs == l], preds[val_langs == l]) for l in np.unique(val_langs)]))
        print(
            f"  [{run_name} Stage 2] Epoch {epoch}/{ta_epochs} | train_loss={running_loss/len(tr_loader):.4f} | "
            f"val_macro_f1_28={cur_f1:.4f} ({time.time() - t0:.1f}s)",
            flush=True,
        )

        if cur_f1 > best_f1:
            best_f1 = cur_f1
            best_val_probs = val_probs
            best_ta_state = {
                "madx_ta": [(m.ta_down.state_dict(), m.ta_up.state_dict()) for m in model.madx_layers],
                "cls_head": model.cls_head.state_dict(),
            }
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f"  [{run_name}] Early stopping triggered at epoch {epoch}/{ta_epochs} (best_f1={best_f1:.4f})", flush=True)
                break

    assert best_ta_state is not None and best_val_probs is not None
    for m, (td, tu) in zip(model.madx_layers, best_ta_state["madx_ta"]):
        m.ta_down.load_state_dict(td)
        m.ta_up.load_state_dict(tu)
    model.cls_head.load_state_dict(best_ta_state["cls_head"])

    # Save Task Adapter checkpoint on disk
    ta_ckpt_path = CHECKPOINTS_DIR / f"{run_name}_task_adapter.pt"
    torch.save(best_ta_state, ta_ckpt_path)

    test_probs = predict_madx_probs(model, te_loader, device)
    elapsed = time.time() - t0

    notes = (
        f"Pfeiffer MAD-X (Lab 002) | frozen={backbone_tag} | 28 LAs+NICE-Inv(r={r_la}, {la_epochs}ep MLM) "
        f"-> stacked TaskAdapter(r={r_ta}, {ta_epochs}ep {loss_type})"
    )
    metrics = save_run_outputs_and_register(
        model_name=run_name,
        track="text_only",
        family="MAD-X Modular Cross-Lingual Adapters (Lab 002)",
        val_df=val_df,
        val_probs=best_val_probs,
        val_decoy_probs=best_val_probs,
        test_probs=test_probs,
        train_time_sec=elapsed,
        notes=notes,
    )
    print(f"[{run_name}] DONE | Best Val Macro-F1 (28 langs): {metrics['macro_f1_28']:.4f} | Gate={metrics['gate_status']} ({elapsed:.1f}s)")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", default="mad_x_adapters")
    parser.add_argument("--backbone", default="Davlan/afro-xlmr-base")
    parser.add_argument("--r_la", type=int, default=32)
    parser.add_argument("--r_ta", type=int, default=64)
    parser.add_argument("--la_epochs", type=int, default=3)
    parser.add_argument("--ta_epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--la_lr", type=float, default=1e-3)
    parser.add_argument("--ta_lr", type=float, default=4e-4)
    parser.add_argument("--loss_type", default="ce", choices=["ce", "cb_focal"])
    parser.add_argument("--text_format", default="lang_prefix", choices=["caption_only", "lang_prefix"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    run_mad_x_experiment(
        run_name=args.run_name,
        backbone=args.backbone,
        r_la=args.r_la,
        r_ta=args.r_ta,
        la_epochs=args.la_epochs,
        ta_epochs=args.ta_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        la_lr=args.la_lr,
        ta_lr=args.ta_lr,
        loss_type=args.loss_type,
        text_format=args.text_format,
        device_str=args.device,
        force=args.force,
    )


if __name__ == "__main__":
    main()
