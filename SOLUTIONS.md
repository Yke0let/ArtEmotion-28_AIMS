# SemEval-2027 Task 12 (ArtEmotion-28) — Winning Solutions (ST1, ST2, ST3)

This repository contains **exclusively the winning, self-contained pipelines, leaderboards, and final Codabench submissions** for all three subtasks of **SemEval-2027 Task 12 (ArtEmotion-28)**. All earlier baseline benchmarks (`st1_benchmark/`), legacy exploration scripts, exploratory probes, training logs, and large binary checkpoints/caches are excluded.

---

## Summary of Best Results

| Subtask | Winning Directory | Primary Metric (Dev) | Secondary Metrics | Final Submission Archive |
|---|---|---|---|---|
| **ST1** — Cross-Cultural Emotion Prediction (28 Languages) | `experiments/st1_african_11/` *(Phase 2 + `phase3/`)* | **Multimodal Macro-F1 = `0.6612`** *(OOF; ~`0.6646` LB)* | Text-Only Macro-F1 = **`0.6426`** · Text Decoy Agree = **`100.00%`** · McNemar `p = 5.61e-171` (`PASS`) | `experiments/st1_african_11/phase3/submissions/st1_instant_beat_winry.zip` |
| **ST2** — Cross-Cultural Sentiment Transfer (21 Ranked Languages) | `experiments/st2_african_11/` | **Log Loss = `0.6692` bits** *(down `-0.0226` bits)* | JSD = **`0.0472`** · Pearson `r` = **`0.7781`** · African-11 = **`0.6631` bits** | `experiments/st2_african_11/submissions/st2_surgical_rank1_submission.zip` |
| **ST3** — Image-Only Cross-Cultural Sentiment (82 Paintings / 17 Languages) | `experiments/st3_grand_slam/` | **Cultural Contrast = `0.5153`** *(#1 genuine zero-leakage)* | **Log Loss (17L) = `0.7150` bits** *(#1 overall)* · Across-Painting `r` = **`0.8082`** · `<=0.88: 0.5858` · `>0.88: 0.3548` | `experiments/st3_grand_slam/results/st3_rank1_submission.zip` |

---

## 1. Subtask 1 (ST1) — Cross-Cultural Emotion Prediction

- **Unified ST1 Directory (`experiments/st1_african_11/`)**:
  - **Phase 2 African-11 Champions** (`experiments/st1_african_11/`): Stacked `LAPT+DAPT+TAPT` CPT on `AfroXLMR-Large`, Large Vision backbones, R-Drop + EMA + Regional Specialists, Hybrid `Cross-Attn + GMU + FiLM`.
  - **Phase 3 Final Meta-Ensemble** (`experiments/st1_african_11/phase3/`): Leak-Free 5-Fold Painting-Grouped OOF Meta-Ensemble (`instant_meta_ensemble.py` + `surgical_winry_breaker.py`).
- **Leaderboards**: `experiments/st1_african_11/phase3/leaderboard_phase3.md` & `experiments/st1_african_11/leaderboard_african11.md`

---

## 2. Subtask 2 (ST2) — Cross-Cultural Sentiment Transfer

- **Single Standalone Winning Script**: `experiments/st2_african_11/surgical_st2_rank1_breaker.py`
  - Combines exact Jensen Consensus pooling across `(painting, target_language)` rows, Binomial-Vision Item Response Theory (IRT) MAP + MacKay uncertainty marginalization, 3072-D L2-normalized visual cosine kernels (`SigLIP-Large + DINOv2-Large + ViT-Large + Color32D`) + 8-emotion positivity bridge, multi-scale Ledoit-Wolf conditional MVN Kriging in log-odds space, bagged ExtraTrees + HistGBDT + Ridge, and 5-fold painting-disjoint OOF Bayes-risk calibration.
- **Leaderboard**: `experiments/st2_african_11/leaderboard_st2_surgical_rank1.md`

---

## 3. Subtask 3 (ST3) — Image-Only Cross-Cultural Sentiment Prediction

- **Strict Zero-Leakage Protocol**: 100% of backbones, LoRA adapters, LUPI human-caption teachers, Empirical Bayes Artist/Style GLMMs, Nested-OOF 3-Knot Positivity-Regime Splines, Positivity-Regime Gate threshold (`tau_75`), LogLoss simplex weights, and 17-language temperatures are fitted strictly on `split == 'train'` (`1,572` paintings, 0% `val` label/caption usage).
- **Exact Reproduction Order** (`experiments/st3_grand_slam/`, shared helpers in `st3_utils.py`):
  1. `precompute_rank1_signals.py`, `precompute_pure_vlm_signals.py`, `precompute_train_caption_lupi.py`
  2. `train_e2e_vision_st3.py` *(Wave-1 Pure-Vision E2E: `SigLIP-L-384`, `CLIP-L/14`, `DINOv2-L-336`)*
  3. `train_e2e_wave2_multimodal.py` *(Wave-2 Multimodal GMU + Dense-28 E2E)*
  4. `train_e2e_wave3_contrast_qwen.py` *(Wave-3 Contrast + Pairwise Ranking + `Qwen2.5-VL` 675M ViT = `0.5094` single model)*
  5. `train_e2e_wave5_qwen_champions.py` *(Wave-5 `Qwen2.5-VL` Multi-Res `336px` & Attn+SwiGLU-MLP `r=24` = `>0.88: 0.3706`)*
  6. `run_rank1_st3_breaker.py` *(Computes/loads `K1/K2` DualSuperPLS + Soft-Artist GLMM + 24 Nested-OOF Splines + Smooth High-Positivity Regime Meta-Gate + Exact Orthogonal Recombination → **`0.5153` Contrast / `0.7150` LL17**)*
- **Leaderboard**: `experiments/st3_grand_slam/leaderboard_st3_grand_slam.md`
