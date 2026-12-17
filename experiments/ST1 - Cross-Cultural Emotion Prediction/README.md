# ST1: Cross-Cultural Emotion Prediction

> **SemEval-2027 Task 12 (ArtEmotion-28) — Subtask 1**  
> **Final Leak-Free 5-Fold Painting-OOF Score**: **Multimodal Macro-F1 = `0.6612`** *(projected Codabench LB `~0.6646`)* | **Text-Only Macro-F1 = `0.6426`** *(projected LB `~0.6451`)* | **Decoy Gate = `PASS`** (`100.00%` text agreement, McNemar `p = 5.61e-171`).

---

## 1. Task Description & Evaluation Constraints

Subtask 1 predicts the exact **8-class emotion label** (`amusement`, `awe`, `contentment`, `excitement`, `anger`, `disgust`, `fear`, `sadness`; excluding `something else` / `other`) elicited by an artwork across **28 global languages** (11 African languages across 4 regions, 16 Asian languages, and English).

Official Codabench evaluation enforces **two mandatory tracks and strict Decoy Gates**:
1. **Text-Only Track (`predictions_text.csv`)**: Uses only `caption` (+ `language`). Must be strictly deterministic on duplicate `(language, caption)` decoy pairs paired with swapped paintings (**>= 99% agreement**; our submission achieves **`100.00%`** across all `8,143` test decoy pairs).
2. **Multimodal Track (`predictions_multimodal.csv`)**: Uses `image` + `caption` (+ `language`). Must beat Text-Only in unweighted 28-language Macro-F1 **and** pass a **one-sided McNemar test ($p < 0.05$)** proving genuine visual reliance on real vs. decoy image-caption pairs (our submission achieves **`+0.1222`** F1 image reliance, `b/c = 913/92`, **`p = 5.61e-171`**).

---

## 2. Winning Methodology & Implementation

Our winning ST1 system unifies **specialized African-11 continual pretraining & multimodal training** with a **leak-free Phase 3 painting-grouped OOF cross-phase meta-ensemble**:

### A. Large Visual Feature Caching (`precompute_large_vision.py`)
- Pre-computes CLS tokens and spatial patch grids once per unique painting (~2,450 artworks) to eliminate disk I/O bottlenecks:
  - `google/siglip-large-patch16-384`
  - `facebook/dinov2-large`
  - `google/vit-large-patch16-224`
  - Explicit **32-dimensional HSV & CIELAB chromatic-aesthetic descriptors** (hue/saturation/value/L\*a\*b\* quantiles, RMS contrast, warm/cool ratio, dark/bright pixel ratios).

### B. Intensive Stacked Continual Pretraining (`run_cpt_large.py`)
- Applies **12-epoch Stacked `LAPT + DAPT + TAPT` Masked Language Modeling** (`15%` dynamic masking) directly on `Davlan/afro-xlmr-large` across 4× NVIDIA L40S GPUs (`bfloat16`):
  - Balances all **11 African languages** (*North*: `Darija`; *West*: `Hausa`, `Igbo`, `Yoruba`; *East*: `Swahili`, `Kinyarwanda`, `Emakhuwa`; *South*: `IsiZulu`, `IsiXhosa`, `Setswana`, `IsiNdebele`).
  - Uses a **30% English + Arabic Replay** buffer (*Lugha-Llama* recipe) to prevent catastrophic forgetting and boost dialectal transfer for `Darija`.
  - Injects Domain-Adaptive context (`Art style`, `Genre`, `Language`, `Caption`).

### C. Champion Text-Only Models (`train_african_text.py`, `regularizers.py`)
Trained with **2-Phase Curriculum Learning** (global multilingual warmup → intensive African-11 specialization, 12 epochs), **Exponential Moving Average (`EMA`, decay=0.999)**, and **R-Drop (`KL`, $\alpha=0.5$)** :
1. **`txt_1`**: Multi-Task `AfroXLMR-Large-CPT` (8-emotion + binary sentiment + `art_style` + `genre` + auxiliary MLM loss $0.1 \mathcal{L}_{\text{MLM}}$).
2. **`txt_2`**: Full Fine-Tuning Cross-Entropy with explicit `[Language | Region]` prefix.
3. **`txt_3`**: Per-Language **Class-Balanced Focal Loss ($\gamma=2.0$)** targeting rare emotions.
4. **`txt_4`**: **4 Regional African Specialists** (*North*, *West*, *East*, *South*) fine-tuned from `txt_1` for 8 additional epochs.
5. **`txt_5`**: Architectural diversity (`mDeBERTa-v3` + `AfriBERTa-Large`).
6. **`txt_6`**: Multi-scale cosine-weighted **Dense kNN Retriever** ($k \in \{7, 15, 25\}$).

### D. Anti-Modality-Collapse Multimodal Champions (`train_african_multimodal.py`)
To prevent text dominance and guarantee decisive McNemar passes, every multimodal model trains for 10–12 epochs with **3 anti-collapse mechanisms**:
- **Modality Dropout ($p = 0.30$)** masking text tokens so the network must rely on the artwork and color statistics.
- **On-the-Fly Decoy-Aware Training**: pairs each caption with an opposite-emotion painting in the batch and optimizes **Image-Text Matching ($\mathcal{L}_{\text{ITM}}$)** + **Visual Margin Loss ($m=0.15$)** + **Soft-Label Visual Shift ($\lambda_{\text{vis}}=0.40$)**.
- **Differential Learning Rates** ($5\times$ higher LR on visual projections and fusion layers vs. text encoder).

Trained across 5 fusion architectures:
- `mm_1`: **Bidirectional Cross-Modal Patch Attention** (text tokens $\leftrightarrow$ 208 visual patches)
- `mm_2`: **Gated Multimodal Unit (GMU)**
- `mm_3`: **Feature-wise Linear Modulation (FiLM)** conditioned on image, color, and region embeddings
- `mm_4`: **Unified Hybrid Cross-Attention + FiLM + GMU**
- `mm_5`: **4 Regional Multimodal Specialists** (*North*, *West*, *East*, *South*)

### E. Phase 3 Leak-Free 5-Fold Painting-OOF Meta-Ensemble (`phase3/`)
- Implemented in `phase3/instant_meta_ensemble.py` and `phase3/surgical_winry_breaker.py`.
- Partitions the `86` unique validation paintings via deterministic `GroupKFold(n_splits=5)` (strictly zero painting overlap across folds).
- Learns per-language regularized anchor blends over top global & regional text/multimodal models plus controlled inter-track co-blending ($\beta_l \le 0.22$) subject to strict Image Reliance (`>= 0.04`) and McNemar constraints, followed by exact test-time determinism verification across all `8,143` decoy pairs.

---

## 3. Results Summary

| Stage / System | Track | Macro-F1 (28L) | African-11 | Asian-16 | English | Decoy Gate |
|---|---|---:|---:|---:|---:|:---:|
| Phase 2 African-11 Hybrid (`0.6286` LB) | Text-Only | 0.6260 | 0.6141 | 0.6390 | 0.5498 | `100.00%` **PASS** |
| **Phase 3 Meta-Ensemble (Final)** | **Text-Only** | **0.6426** | **0.6375** | **0.6494** | **0.5886** | **`100.00%` PASS** |
| Phase 2 African-11 Hybrid (`0.6426` LB) | Multimodal | 0.6393 | 0.6301 | 0.6511 | 0.5494 | `p=5.82e-151` **PASS** |
| **Phase 3 Meta-Ensemble (Final)** | **Multimodal** | **0.6612** | **0.6486** | **0.6751** | **0.5799** | **`p=5.61e-171` PASS** |

Full per-language breakdowns are documented in `leaderboard_african11.md` and `phase3/leaderboard_phase3.md`.

---

## 4. Directory Structure & Reproduction

```text
ST1 - Cross-Cultural Emotion Prediction/
├── config.py                         # Paths, 11 African languages & 4 regions, seed & decoy loaders
├── regularizers.py                   # EMA (decay=0.999), R-Drop KL, per-language CB-Focal Loss
├── precompute_large_vision.py        # Cached Large ViT/SigLIP/DINOv2 CLS + patches + Color32D
├── run_cpt_large.py                  # 12-epoch Stacked LAPT+DAPT+TAPT CPT on AfroXLMR-Large
├── train_african_text.py             # 6 Text-Only champion architectures & regional specialists
├── train_african_multimodal.py       # 5 Decoy-Aware Multimodal architectures & regional specialists
├── evaluate_african_gate.py          # Local Decoy Gate & one-sided McNemar evaluator
├── ensemble_african11.py             # Phase 2 African-11 super-ensemble & calibration
├── run_all_african11.py              # End-to-end 4-GPU Phase 2 pipeline orchestrator
├── leaderboard_african11.md          # Phase 2 African-11 full leaderboard
├── submissions/
│   └── st1_african11_codabench_submission.zip
└── phase3/
    ├── instant_meta_ensemble.py      # Leak-free 5-fold painting-OOF cross-phase utilities
    ├── surgical_winry_breaker.py     # Final anchor + specialist co-blended meta-ensemble
    ├── leaderboard_phase3.md         # Final 28-language ST1 leaderboard
    └── submissions/
        ├── predictions_text.csv
        ├── predictions_multimodal.csv
        └── st1_instant_beat_winry.zip  # Final Codabench ST1 submission
```

### Quick Reproduction
```bash
# 1. Run full Phase 2 African-11 training & caching pipeline across 4 GPUs
python "experiments/ST1 - Cross-Cultural Emotion Prediction/run_all_african11.py"

# 2. Run Phase 3 leak-free painting-OOF meta-ensemble & package final Codabench ZIP
python "experiments/ST1 - Cross-Cultural Emotion Prediction/phase3/surgical_winry_breaker.py"
```
