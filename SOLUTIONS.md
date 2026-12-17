# SemEval-2027 Task 12 (ArtEmotion-28) — Winning Solutions (ST1, ST2, ST3)

This repository contains **exclusively the winning, self-contained pipelines, documentation, leaderboards, and final Codabench submissions** for all three subtasks of **SemEval-2027 Task 12 (ArtEmotion-28)**, organized into three clean directories inside `experiments/`.

---

## Summary of Best Results

| Subtask | Directory & Detailed README | Primary Metric (Dev) | Secondary Metrics | Final Submission Archive |
|---|---|---|---|---|
| **ST1** — Cross-Cultural Emotion Prediction (28 Languages) | [`experiments/ST1 - Cross-Cultural Emotion Prediction/`](experiments/ST1%20-%20Cross-Cultural%20Emotion%20Prediction/README.md) | **Multimodal Macro-F1 = `0.6612`** *(OOF; ~`0.6646` LB)* | Text-Only Macro-F1 = **`0.6426`** · Text Decoy Agree = **`100.00%`** · McNemar `p = 5.61e-171` (`PASS`) | `experiments/ST1 - Cross-Cultural Emotion Prediction/phase3/submissions/st1_instant_beat_winry.zip` |
| **ST2** — Cross-Cultural Sentiment Divergence Prediction (21 Ranked Languages) | [`experiments/ST2 - Cross-Cultural Sentiment Divergence Prediction/`](experiments/ST2%20-%20Cross-Cultural%20Sentiment%20Divergence%20Prediction/README.md) | **Log Loss = `0.6692` bits** *(down `-0.0226` bits)* | JSD = **`0.0472`** · Pearson `r` = **`0.7781`** · African-11 = **`0.6631` bits** | `experiments/ST2 - Cross-Cultural Sentiment Divergence Prediction/submissions/st2_surgical_rank1_submission.zip` |
| **ST3** — Image-Only Cross-Cultural Sentiment Prediction (82 Paintings / 17 Languages) | [`experiments/ST3 - Image-Only Cross-Cultural Sentiment Prediction/`](experiments/ST3%20-%20Image-Only%20Cross-Cultural%20Sentiment%20Prediction/README.md) | **Cultural Contrast = `0.5153`** *(#1 genuine zero-leakage)* | **Log Loss (17L) = `0.7150` bits** *(#1 overall)* · Across-Painting `r` = **`0.8082`** · `<=0.88: 0.5858` · `>0.88: 0.3548` | `experiments/ST3 - Image-Only Cross-Cultural Sentiment Prediction/results/st3_rank1_submission.zip` |

See the `README.md` inside each subtask folder for complete architectural descriptions, formulas, ablations, and reproduction commands.
