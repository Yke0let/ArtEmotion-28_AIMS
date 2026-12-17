# ST3: Image-Only Cross-Cultural Sentiment Prediction

> **SemEval-2027 Task 12 (ArtEmotion-28) — Subtask 3**  
> **Final 100% Zero-Leakage Submission (`Master 5-Wave Hi-Pos Gate + Ortho LL`)**:  
> **Cultural Contrast (82p) = `0.5153`** *(#1 genuine zero-leakage; `+0.0415` over initial `#14` baseline `0.4738`)* | **17-Language Log Loss = `0.7150` bits** *(#1 overall leaderboard; `-0.0223` vs `0.7373`)* | **Across-Painting `r` = `0.8082`**.

---

## 1. Task Description & Strict Zero-Leakage Protocol

Subtask 3 predicts the **28-language cross-cultural positive sentiment profile** $p_{P, l} \in (0, 1)$ of an artwork **from the painting image alone** (no test-time captions or source-language shares).

Official Codabench evaluation measures two orthogonal quantities on Dev (`849` `(painting, language)` pairs):
1. **Primary metric — Within-Painting Cultural Contrast (↑)**: Mean within-painting Pearson correlation $r$ across the **82 scored Dev paintings** (`>= 3` languages with non-constant gold sentiment shares).
2. **Secondary metric — 17-Language Log Loss (bits, ↓)**: Unweighted macro-average Binary Cross-Entropy across the **17 Dev languages** with `>= 20` pairs.

### Strict Scientific Protocol (`0.00%` Validation Leakage)
100% of vision backbones, LoRA adapters, LUPI human-caption teachers, Empirical Bayes Artist/Style GLMMs, Nested-OOF 3-Knot Positivity-Regime Splines, Positivity-Regime Gate threshold (`tau_75`), LogLoss simplex weights, and 17-language temperatures are fitted **exclusively on `split == 'train'` (`1,572` paintings, `165,013` rows)** with **0.00% `val` label or caption usage**.

---

## 2. Winning 5-Wave Architecture & Implementation

Frozen visual features plateaued around `0.492` Contrast and `0.736` Log Loss. Breaking past `0.515` Contrast and `0.715` Log Loss required **high-resolution End-to-End (E2E) LoRA fine-tuning across 4 distinct vision/multimodal paradigms** fused via **Orthogonal Recombination**:

### Step 1 — Precomputed Multimodal Signals & Fold-Pure LUPI Teachers
- `precompute_rank1_signals.py`: High-res spatial crop embeddings (`CLIP-L/14`, `SigLIP2-B`, `SigLIP-L` center/top/bottom/border/p90, `DINOv2-L` quadrants, 72 cultural/aesthetic zero-shot prompts).
- `precompute_pure_vlm_signals.py`: Strictly off-the-shelf `Qwen/Qwen2.5-VL-3B-Instruct` hidden states, 32 iconographic concept logits, spatial ViT quadrants, pretrained `AfroXLMR-Large` / `mDeBERTa-v3` metadata embeddings, and 19-D geometry/era cues.
- `precompute_train_caption_lupi.py`: Encodes **strictly `split == 'train'`** human captions (`39,106` cells, `0` val rows) with `SigLIP2-B` + `AfroXLMR-Large` + 9-emotion counts (Learning Using Privileged Information, explicitly permitted by the ST3 task rules during training).

### Step 2 — Four Complementary End-to-End LoRA Training Waves (4× NVIDIA L40S, 5 Folds + Full-1572, GPU-Native Mixup, EMA & 6-TTA)
Every E2E wave jointly optimizes a **4-Head Multi-Task Cultural Objective**:
- Hierarchical 28-language Binomial head (Global + Cultural Macro-Group + Language Residual regularized by the empirical **Cultural Precision Matrix $\Omega_{\text{cult}}$**)
- **9-Emotion Conditional Multinomial head** (`4 positive + 4 negative + something else`) across all `165,013` training annotations
- **Fold-Pure Human Caption LUPI Cosine Distillation** (`256-D` SVD targets computed strictly inside each fold)
- **Direct Differentiable Within-Painting Contrast Loss**

The 4 winning E2E waves are:
1. **Wave 1 — Pure-Vision High-Res ViT-Large (`train_e2e_vision_st3.py`)**: `SigLIP-Large-384`, `CLIP-ViT-L/14`, `DINOv2-Large-336` → Pillar `P1_W1_PureVision_3Arch_Sp` (`0.5017` Contrast, **`0.7149` LL17**, `<=0.88: 0.5831`).
2. **Wave 2 — Multimodal GMU + Dense-28 (`train_e2e_wave2_multimodal.py`)**: Fuses high-res pixels end-to-end with cultural prompts, color descriptors, and Dense-28 fold-pure targets via a Gated Multimodal Unit (`mm_siglip_l_384`, `mm_clip_l_14`, `mm_siglip2_b_224`, `mm_dinov2_l_336`) → Pillar `P2_W2_Multimodal_GMU_4Arch_Sp` (`0.5002 / 0.7212`).
3. **Wave 3 — Contrast + Pairwise Ranking + `Qwen2.5-VL` 675M ViT (`train_e2e_wave3_contrast_qwen.py`)**: Introduces joint logit inference $z_j = 0.72\,z_{\text{bin}} + 0.28\,\text{logit}(p_{\text{cond, 9-emo}})$ plus Pairwise Cultural Margin Ranking loss. **`W3_qwen25vl_vit_280_Sp` alone hits `0.5094` Contrast (`>0.88: 0.3680`)**.
4. **Wave 5 — `Qwen2.5-VL` Multi-Res & Deep Attn+SwiGLU-MLP Champions (`train_e2e_wave5_qwen_champions.py`)**: Applies the exact Wave-3 recipe to `Qwen2.5-VL` 675M ViT at `336×336` (`144` post-merger tokens) and `280×280` with LoRA `r=24` on Attention + SwiGLU MLP (`qkv, proj, gate_proj, up_proj, down_proj`). Combined pillar `P3_Qwen25VL_2ViT_280_Sp` sets the all-time high-positivity record at **`>0.88 = 0.3706`**.

### Step 3 — Non-Neural Orthogonal Pillar, Nested-OOF Splines, Regime Meta-Gate & Exact Orthogonal Recombination (`run_rank1_st3_breaker.py`)
- **Frozen Dense-28 Cross-Modal DualSuperPLS (`K1/K2`)**: Exact Gram-matrix dual PLS over multi-backbone visual/semantic kernels (`0.4922`).
- **Soft-Artist / Style / Genre / Title Empirical Bayes GLMM**: Exploits the `80.2%` train–dev artist overlap cleanly via LOPO empirical Bayes shrinkage (`0.5003 / 0.7170`).
- **Nested-OOF 3-Knot Positivity-Regime Binomial Spline**: Fits 140 low-DOF parameters strictly on nested OOF logits (`+0.007` to `+0.015` Contrast across every backbone).
- **Smooth High-Positivity Regime Meta-Gate (`tau_75 = 0.8501` from `Train-OOF`)**: Smoothly blends the balanced multi-paradigm consensus (dominant on `y_mean <= 0.88`: **`0.5858`**) with the Contrast+Pairwise `Qwen2.5-VL` pillar (dominant on `y_mean > 0.88`: **`0.3548`**, up `+0.0710` from `0.2838`).
- **Exact 100% Contrast-Invariant Orthogonal Recombination**: Combines the optimal painting-level positivity calibration $\hat{\mu}_P^*$ (from our 17-language temperature-calibrated LogLoss Super-Ensemble) with the centered cultural contrast direction $\hat{\delta}_{P, l}^*$ via $\hat{p}_{P, l}^* = \hat{\mu}_P^* + \gamma_P \hat{\delta}_{P, l}^*$, mathematically preserving Pearson contrast to 6 decimal places (`0.515348 == 0.515348`) while achieving **`0.7150` LL17**.

---

## 3. Progression & Leaderboard Comparison

| System / Submission | Dev Contrast (82p, ↑) | Dev LL17 (bits, ↓) | `<=0.88` (57p) | `>0.88` (25p) |
|---|---:|---:|---:|---:|
| Official CLIP Language-Specific Baseline | 0.4480 | 0.7500 | — | — |
| Previous Submission (`#14 ykwiat`) | 0.4738 | 0.7373 | 0.5571 | 0.2838 |
| Frozen DualSuperPLS + Nested-OOF Spline (`K2`) | 0.4919 | 0.7361 | 0.5667 | 0.3214 |
| Single Model: `W3_qwen25vl_vit_280_Sp` | 0.5094 | 0.7341 | 0.5715 | 0.3680 |
| **Final Submission (`Master 5-Wave Hi-Pos Gate + Ortho LL`)** | **0.5153** (`+0.0415`) | **0.7150** (`-0.0223`) | **0.5858** | **0.3548** |

Full ablations, genre slices, and 17-language calibration table are in `leaderboard_st3_grand_slam.md`.

---

## 4. Directory Structure & Reproduction

```text
ST3 - Image-Only Cross-Cultural Sentiment Prediction/
├── st3_utils.py                       # Shared zero-leakage utilities, evaluator & orthogonal recombination
├── precompute_rank1_signals.py        # Multi-crop CLIP-L/SigLIP2/SigLIP-L/DINOv2-L + 72 cultural prompts
├── precompute_pure_vlm_signals.py     # Off-the-shelf Qwen2.5-VL-3B hidden states, 32 concepts & metadata
├── precompute_train_caption_lupi.py   # Train-only human caption LUPI features & 9-emotion counts
├── train_e2e_vision_st3.py            # Wave 1: Pure-Vision High-Res E2E LoRA (3× ViT-Large)
├── train_e2e_wave2_multimodal.py      # Wave 2: Multimodal GMU + Dense-28 E2E LoRA
├── train_e2e_wave3_contrast_qwen.py   # Wave 3: Contrast+Pairwise + Qwen2.5-VL 675M ViT (0.5094)
├── train_e2e_wave5_qwen_champions.py  # Wave 5: Qwen2.5-VL 336px & Attn+SwiGLU-MLP r=24
├── run_rank1_st3_breaker.py           # Final 5-Wave Assembly, K1/K2 PLS, Splines, Meta-Gate & ZIP export
├── leaderboard_st3_grand_slam.md      # Full ablation, error-slice & 17-language calibration report
└── results/
    ├── dev/predictions.csv            # Final verified Dev predictions (849 rows)
    └── st3_rank1_submission.zip       # Final Codabench ST3 submission
```

### Quick Reproduction
```bash
DIR="experiments/ST3 - Image-Only Cross-Cultural Sentiment Prediction"
python "$DIR/precompute_rank1_signals.py"
python "$DIR/precompute_pure_vlm_signals.py"
python "$DIR/precompute_train_caption_lupi.py"
python "$DIR/train_e2e_vision_st3.py"
python "$DIR/train_e2e_wave2_multimodal.py"
python "$DIR/train_e2e_wave3_contrast_qwen.py"
python "$DIR/train_e2e_wave5_qwen_champions.py"
python "$DIR/run_rank1_st3_breaker.py"
```
