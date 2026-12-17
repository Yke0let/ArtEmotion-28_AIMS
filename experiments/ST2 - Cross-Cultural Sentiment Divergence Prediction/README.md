# ST2: Cross-Cultural Sentiment Divergence Prediction

> **SemEval-2027 Task 12 (ArtEmotion-28) — Subtask 2**  
> **Final Surgical Rank-1 Submission**: **Log Loss = `0.6692` bits** *(down `-0.0226` bits)* | **JSD = `0.0472`** | **Pearson `r` = `0.7781`** | **African-11 Log Loss = `0.6631` bits**.

---

## 1. Task Description & Evaluation Metrics

Subtask 2 predicts the **target-language positive sentiment share** $p_{P, t} \in (0, 1)$ for a painting $P$ in an unseen target culture/language $t$, given observed positive sentiment share(s) from one or more source languages $s$ on the same painting $P$ alongside the artwork image.

Official Codabench evaluation scores predictions across **21 ranked target languages** using:
- **Primary metric**: Unweighted macro-average **Binary Log Loss (in bits)** across the 21 ranked languages (lower is better).
- **Secondary metrics**: **Jensen-Shannon Divergence (JSD ↓)** and **Pearson correlation `r` (↑)**.

---

## 2. Winning Methodology & Implementation (`surgical_st2_rank1_breaker.py`)

Our entire winning ST2 solution is consolidated into a single, self-contained script (`surgical_st2_rank1_breaker.py`) combining **six complementary statistical and machine-learning mechanisms**:

1. **Exact Jensen Consensus Pooling Theorem**:
   - In `st2_test.csv`, multiple source-language rows often target the exact same `(painting P, target_language t)` pair.
   - By strict convexity of Binary Log Loss and JSD, pooling predictions across all revealed sources for `(P, t)` mathematically reduces expected divergence and boosts Pearson correlation.
2. **Binomial-Vision Item Response Theory (IRT) MAP + MacKay Uncertainty Marginalization**:
   - Models painting latent positivity and language-specific intercepts/slopes jointly with exact posterior variance estimates $\text{var}_{P,t}$.
   - Applies MacKay's probit-logit marginalization:
     $$\hat{p}_{P, t} = \sigma\!\left(\frac{\mu_{P, t}}{\sqrt{1 + \frac{\pi}{8}\cdot\text{var}_{P, t}}}\right)$$
     preventing overconfident tail Log-Loss penalties whenever a painting has only 1–2 revealed source languages.
3. **3072-D Multi-Backbone Visual Cosine Kernel + 8-Emotion Positivity Bridge**:
   - Fuses L2-normalized Large vision embeddings (`SigLIP-Large-384` + `DINOv2-Large` + `ViT-Large` = `3072-D`) and explicit `32-D` HSV/CIELAB chromatic features with a visual 8-emotion positivity bridge (`amusement + awe + contentment + excitement`).
4. **Multi-Scale Ledoit-Wolf Conditional Multivariate Normal (Kriging) in Log-Odds Space**:
   - Estimates shrinkage-regularized cross-cultural covariance matrices via Ledoit-Wolf across all 28 languages and performs exact Gaussian conditional inference in logit space from all revealed source languages simultaneously.
5. **Painting-Level Bagged Non-Linear Ensembles**:
   - Trains bagged `ExtraTreesRegressor`, `HistGradientBoostingRegressor`, and `Ridge` on sufficient multi-source cultural statistics + visual/color features.
6. **5-Fold Painting-Disjoint OOF Optimizer & Per-Language Bayes-Risk Calibration**:
   - Optimizes simplex ensemble weights and per-language temperature/bias calibration strictly via `GroupKFold(n_splits=5)` grouped by painting to directly minimize the official 21-language unweighted Codabench Log Loss (bits) with a monotonic safety check.

---

## 3. Results Summary

| Submission | Codabench-21 Log Loss (bits, ↓) | JSD (↓) | Pearson `r` (↑) | African-11 Log Loss (bits, ↓) |
|---|---:|---:|---:|---:|
| Previous ST2 Submission (`1104522`) | 0.6918 | 0.0528 | 0.7466 | — |
| **Surgical Rank-1 Breaker (`st2_surgical_rank1_submission.zip`)** | **0.6692** (`-0.0226`) | **0.0472** | **0.7781** | **0.6631** |

- Improved **21/21** ranked target languages simultaneously (notable gains: `Tagalog -0.0853`, `Indonesian -0.0640`, `Burmese -0.0589`, `Uzbek -0.0378`, `Kyrgyz -0.0298`, `Turkish -0.0257`, `Arabic -0.0208`, `Setswana -0.0151`).
- Full 21-language table in `leaderboard_st2_surgical_rank1.md`.

---

## 4. Directory Structure & Reproduction

```text
ST2 - Cross-Cultural Sentiment Divergence Prediction/
├── surgical_st2_rank1_breaker.py      # Standalone Rank-1 ST2 pipeline & submission generator
├── leaderboard_st2_surgical_rank1.md  # Full 21-language ST2 leaderboard
└── submissions/
    ├── predictions.csv
    ├── st2_dev_submission.zip                 # Anchor predictions (optional Jensen blend)
    ├── st2_global28_rank1_submission.zip      # Anchor predictions (optional Jensen blend)
    └── st2_surgical_rank1_submission.zip      # Final Codabench ST2 submission
```

### Quick Reproduction
```bash
# Requires cached Large visual features from ST1 (`precompute_large_vision.py`)
python "experiments/ST2 - Cross-Cultural Sentiment Divergence Prediction/surgical_st2_rank1_breaker.py"
```
