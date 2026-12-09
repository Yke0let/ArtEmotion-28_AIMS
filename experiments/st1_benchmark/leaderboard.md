# SemEval-2027 Task 12 (ArtEmotion-28) — Subtask 1 Unified Benchmark Leaderboard

*Last updated: 2026-12-08 17:29:41 | Metric: Official Unweighted Mean of Per-Language Macro-F1 across 28 Languages*

## Executive Summary
- **Official Reference Baselines (`baselines/st1/README.md`)**: Text-Only `xlm-roberta-base` = `0.5500` | Multimodal `XLM-R + ViT` = `0.5350`
- **Best Text-Only Run**: `0.6148`
- **Best Gate-Verified Multimodal Run**: `0.6313` (`+0.0165` vs Best Text-Only)

## 1. Multimodal Approaches (`image + caption + language`)
| Rank | Model | Family | Macro-F1 (28) | African (11) | Asian (16) | English | Acc Real | Acc Decoy | McNemar (b/c) | McNemar p-val | Decoy Gate | Time (s) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| 1 | `super_ensemble_multimodal_pure` | Super-Ensemble (Pure Multimodal) | **0.6313** | 0.6098 | 0.6511 | 0.5494 | 0.7065 | 0.6064 | 938/132 | `1.35e-150` | **PASS (p=1.35e-150)** | 136 |
| 2 | `super_ensemble_multimodal` | Super-Ensemble (Multimodal) | **0.6313** | 0.6098 | 0.6511 | 0.5494 | 0.7065 | 0.6064 | 938/132 | `1.35e-150` | **PASS (p=1.35e-150)** | 136 |
| 3 | `super_ensemble_multimodal_calibrated` | Super-Ensemble (Multimodal + Per-Lang Calibration) | **0.6188** | 0.5926 | 0.6405 | 0.5601 | 0.6954 | 0.6008 | 975/213 | `4.17e-117` | **PASS (p=4.17e-117)** | 138 |
| 4 | `mm_cross_attn_afroxlmr_large_patches_calibrated` | Multimodal Fusion (mm_cross_attn) + Per-Lang Calibration | **0.5978** | 0.5605 | 0.6287 | 0.5137 | 0.6727 | 0.5678 | 1060/215 | `9.70e-135` | **PASS (p=9.70e-135)** | 2543 |
| 5 | `mm_cross_attn_afroxlmr_large_patches` | Multimodal Fusion (mm_cross_attn) | **0.5963** | 0.5592 | 0.6283 | 0.4935 | 0.6826 | 0.5759 | 1006/146 | `1.03e-158` | **PASS (p=1.03e-158)** | 2541 |
| 6 | `mm_film_afroxlmr_large_3vis_ep6` | Multimodal Fusion (mm_film) | **0.5960** | 0.5636 | 0.6238 | 0.5068 | 0.6803 | 0.6099 | 698/131 | `1.67e-94` | **PASS (p=1.67e-94)** | 5235 |
| 7 | `mm_cross_attn_afroxlmr_large_patches_ep6` | Multimodal Fusion (mm_cross_attn) | **0.5930** | 0.5566 | 0.6232 | 0.5117 | 0.6806 | 0.5789 | 983/163 | `1.53e-143` | **PASS (p=1.53e-143)** | 1837 |
| 8 | `mm_gmu_afroxlmr_large_ce_3vis_ep6` | Multimodal Fusion (mm_gmu) | **0.5913** | 0.5721 | 0.6109 | 0.4890 | 0.6799 | 0.5666 | 1049/136 | `2.00e-175` | **PASS (p=2.00e-175)** | 4803 |
| 9 | `mm_film_afroxlmr_large_3vis` | Multimodal Fusion (mm_film) | **0.5903** | 0.5583 | 0.6187 | 0.4884 | 0.6803 | 0.5672 | 1035/124 | `9.23e-180` | **PASS (p=9.23e-180)** | 2630 |
| 10 | `mm_gmu_afroxlmr_large_3vis` | Multimodal Fusion (mm_gmu) | **0.5893** | 0.5544 | 0.6207 | 0.4707 | 0.6826 | 0.5409 | 1294/152 | `2.62e-226` | **PASS (p=2.62e-226)** | 1272 |
| 11 | `mm_concat_cpt_afroxlmr_3vis` | Multimodal Fusion (mm_concat) | **0.5847** | 0.5425 | 0.6199 | 0.4841 | 0.6734 | 0.5868 | 821/123 | `1.33e-127` | **PASS (p=1.33e-127)** | 550 |
| 12 | `mm_film_cpt_afroxlmr_3vis` | Multimodal Fusion (mm_film) | **0.5833** | 0.5418 | 0.6146 | 0.5398 | 0.6743 | 0.5549 | 1138/176 | `5.79e-173` | **PASS (p=5.79e-173)** | 548 |
| 13 | `mm_cross_attn_mdeberta_3vis_patches_ep6` | Multimodal Fusion (mm_cross_attn) | **0.5809** | 0.5320 | 0.6170 | 0.5408 | 0.6712 | 0.6087 | 623/119 | `1.63e-83` | **PASS (p=1.63e-83)** | 4722 |
| 14 | `mm_gmu_cpt_afroxlmr_3vis` | Multimodal Fusion (mm_gmu) | **0.5800** | 0.5349 | 0.6175 | 0.4754 | 0.6738 | 0.5538 | 1131/164 | `2.79e-178` | **PASS (p=2.79e-178)** | 549 |
| 15 | `mm_concat_cpt_afroxlmr_3vis_ep6` | Multimodal Fusion (mm_concat) | **0.5790** | 0.5437 | 0.6084 | 0.4982 | 0.6684 | 0.5944 | 726/130 | `2.13e-101` | **PASS (p=2.13e-101)** | 816 |
| 16 | `mm_cross_attn_cpt_afroxlmr_patches` | Multimodal Fusion (mm_cross_attn) | **0.5784** | 0.5297 | 0.6176 | 0.4857 | 0.6722 | 0.5644 | 1016/147 | `1.53e-160` | **PASS (p=1.53e-160)** | 628 |
| 17 | `mm_cross_attn_mdeberta_3vis_patches` | Multimodal Fusion (mm_cross_attn) | **0.5754** | 0.5108 | 0.6259 | 0.4794 | 0.6752 | 0.5986 | 772/155 | `2.13e-99` | **PASS (p=2.13e-99)** | 2474 |
| 18 | `mm_film_xlmr_ce_3vis` | Multimodal Fusion (mm_film) | **0.5594** | 0.4877 | 0.6145 | 0.4649 | 0.6577 | 0.5636 | 950/192 | `2.78e-121` | **PASS (p=2.78e-121)** | 750 |
| 19 | `vlm_qlora` | Vision-Language Model QLoRA (Labs 008-009) | **0.5493** | 0.4861 | 0.5918 | 0.5632 | 0.6512 | 0.4543 | 1825/238 | `7.19e-303` | **PASS (p=7.19e-303)** | 14581 |

## 2. Text-Only Approaches (`caption + language`)
| Rank | Model | Family | Macro-F1 (28) | African (11) | Asian (16) | English | Val Acc | Decoy Agreement | Decoy Gate | Time (s) |
|---:|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| 1 | `super_ensemble_text_only` | Super-Ensemble (Text-Only) | **0.6148** | 0.5854 | 0.6390 | 0.5498 | 0.7003 | 100.00% | **PASS (100.00%)** | 39 |
| 2 | `super_ensemble_text_only_calibrated` | Super-Ensemble + Per-Lang Calibration | **0.6046** | 0.5827 | 0.6228 | 0.5521 | 0.6875 | 100.00% | **PASS (100.00%)** | 40 |
| 3 | `enc_afroxlmr_large_ce_ep6` | Encoder-Only (full_finetuning) | **0.5941** | 0.5718 | 0.6119 | 0.5557 | 0.6795 | 100.00% | **PASS (100.00%)** | 4678 |
| 4 | `enc_afroxlmr_large_multitask_calibrated` | Encoder-Only (multitask_ft) + Per-Lang Calibration | **0.5866** | 0.5402 | 0.6232 | 0.5097 | 0.6748 | 100.00% | **PASS (100.00%)** | 2203 |
| 5 | `enc_afroxlmr_large_multitask` | Encoder-Only (multitask_ft) | **0.5850** | 0.5410 | 0.6193 | 0.5210 | 0.6795 | 100.00% | **PASS (100.00%)** | 2202 |
| 6 | `enc_mdeberta_v3_base_ep7` | Encoder-Only (full_finetuning) | **0.5771** | 0.5186 | 0.6240 | 0.4698 | 0.6743 | 100.00% | **PASS (100.00%)** | 2390 |
| 7 | `enc_cpt_stacked_lapt_dapt_tapt` | Encoder-Only (multitask_ft) | **0.5757** | 0.5316 | 0.6110 | 0.4970 | 0.6718 | 100.00% | **PASS (100.00%)** | 1238 |
| 8 | `enc_cpt_stacked_lapt_dapt_tapt_ep8` | Encoder-Only (multitask_ft) | **0.5732** | 0.5303 | 0.6071 | 0.5022 | 0.6677 | 100.00% | **PASS (100.00%)** | 4058 |
| 9 | `enc_cpt_tapt_afroxlmr` | Encoder-Only (full_finetuning) | **0.5700** | 0.5254 | 0.6034 | 0.5245 | 0.6574 | 100.00% | **PASS (100.00%)** | 680 |
| 10 | `enc_cpt_lapt_maft_afroxlmr` | Encoder-Only (full_finetuning) | **0.5685** | 0.5243 | 0.6030 | 0.5006 | 0.6658 | 100.00% | **PASS (100.00%)** | 680 |
| 11 | `llm_steering2_knn_retriever` | LLM Steering 2 (Dense kNN Retrieval) | **0.5648** | 0.5205 | 0.6017 | 0.4612 | 0.6592 | 100.00% | **PASS (100.00%)** | 86 |
| 12 | `enc_xlmr_base_ce_ep7` | Encoder-Only (full_finetuning) | **0.5610** | 0.4770 | 0.6234 | 0.4855 | 0.6587 | 100.00% | **PASS (100.00%)** | 2536 |
| 13 | `enc_cpt_dapt_afroxlmr` | Encoder-Only (full_finetuning) | **0.5609** | 0.5045 | 0.6021 | 0.5210 | 0.6651 | 100.00% | **PASS (100.00%)** | 1392 |
| 14 | `enc_mdeberta_v3_base` | Encoder-Only (full_finetuning) | **0.5552** | 0.4646 | 0.6184 | 0.5405 | 0.6681 | 100.00% | **PASS (100.00%)** | 2633 |
| 15 | `enc_afroxlmr_sequential_stilts` | Encoder-Only (sequential_stilts) | **0.5450** | 0.4860 | 0.5865 | 0.5291 | 0.6475 | 100.00% | **PASS (100.00%)** | 744 |
| 16 | `mad_x_adapters` | MAD-X Modular Cross-Lingual Adapters (Lab 002) | **0.5449** | 0.4737 | 0.5967 | 0.5005 | 0.6604 | 100.00% | **PASS (100.00%)** | 638 |
| 17 | `enc_afroxlmr_base_full_ft` | Encoder-Only (full_finetuning) | **0.5433** | 0.4874 | 0.5825 | 0.5321 | 0.6425 | 100.00% | **PASS (100.00%)** | 569 |
| 18 | `enc_afroxlmr_peft_lora` | Encoder-Only (peft_lora) | **0.5413** | 0.4799 | 0.5824 | 0.5601 | 0.6383 | 100.00% | **PASS (100.00%)** | 1041 |
| 19 | `enc_xlmr_base_ce_highstep` | Encoder-Only (full_finetuning) | **0.5383** | 0.4383 | 0.6110 | 0.4752 | 0.6536 | 100.00% | **PASS (100.00%)** | 1328 |
| 20 | `seq2seq_mt5_base` | Encoder-Decoder Seq2Seq | **0.5376** | 0.4592 | 0.5943 | 0.4940 | 0.6412 | 100.00% | **PASS (100.00%)** | 3761 |
| 21 | `ngram_tfidf_logreg` | Statistical Count/TF-IDF | **0.5375** | 0.4945 | 0.5749 | 0.4124 | 0.6223 | 100.00% | **PASS (100.00%)** | 309 |
| 22 | `kim_cnn` | Pre-Transformer 1D Text CNN | **0.5301** | 0.4651 | 0.5803 | 0.4431 | 0.6290 | 100.00% | **PASS (100.00%)** | 226 |
| 23 | `enc_xlmr_base_lang_prefix` | Encoder-Only (full_finetuning) | **0.5268** | 0.4103 | 0.6070 | 0.5244 | 0.6340 | 100.00% | **PASS (100.00%)** | 1145 |
| 24 | `enc_xlmr_base_caption_only` | Encoder-Only (full_finetuning) | **0.5259** | 0.4192 | 0.5987 | 0.5362 | 0.6355 | 100.00% | **PASS (100.00%)** | 1136 |
| 25 | `enc_afroxlmr_multitask_mlm` | Encoder-Only (multitask_ft) | **0.5233** | 0.4668 | 0.5631 | 0.5065 | 0.6361 | 100.00% | **PASS (100.00%)** | 1417 |
| 26 | `enc_afroxlmr_peft_houlsby_adapters` | Encoder-Only (peft_adapters) | **0.5214** | 0.4530 | 0.5705 | 0.4892 | 0.6283 | 100.00% | **PASS (100.00%)** | 508 |
| 27 | `enc_distilbert_multilingual` | Encoder-Only (full_finetuning) | **0.5111** | 0.4350 | 0.5666 | 0.4598 | 0.6201 | 100.00% | **PASS (100.00%)** | 297 |
| 28 | `bilstm_bahdanau_attn` | Pre-Transformer RNN + Bahdanau Attn | **0.5052** | 0.4249 | 0.5675 | 0.3903 | 0.6074 | 100.00% | **PASS (100.00%)** | 203 |
| 29 | `enc_afroxlmr_discriminative_ulmfit` | Encoder-Only (discriminative_ft) | **0.5029** | 0.4549 | 0.5350 | 0.5184 | 0.6139 | 100.00% | **PASS (100.00%)** | 710 |
| 30 | `ssm_mamba_130m` | Beyond-Transformer SSM (Linear O(L)) | **0.5021** | 0.4607 | 0.5288 | 0.5311 | 0.6101 | 100.00% | **PASS (100.00%)** | 9597 |
| 31 | `llm_steering2_rag_icl` | Decoder-Only LLM (Steering 2: Dynamic RAG ICL) | **0.4571** | 0.4134 | 0.4799 | 0.5733 | 0.5286 | 100.00% | **PASS (100.00%)** | 1010 |
| 32 | `llm_steering3_sft_qlora` | Decoder-Only LLM (Steering 3A: QLoRA SFT) | **0.3569** | 0.2007 | 0.4524 | 0.5463 | 0.5121 | 100.00% | **PASS (100.00%)** | 2463 |
| 33 | `enc_afroxlmr_feature_extraction` | Encoder-Only (feature_extraction) | **0.3110** | 0.2683 | 0.3312 | 0.4588 | 0.5069 | 100.00% | **PASS (100.00%)** | 350 |
| 34 | `llm_steering3_sft_dpo` | Decoder-Only LLM (Steering 3B: QLoRA SFT + DPO) | **0.2624** | 0.1000 | 0.3644 | 0.4146 | 0.3485 | 100.00% | **PASS (100.00%)** | 4987 |
| 35 | `llm_steering1_8shot_icl` | Decoder-Only LLM (Steering 1: 8-Shot ICL) | **0.2180** | 0.0837 | 0.2929 | 0.4971 | 0.2773 | 100.00% | **PASS (100.00%)** | 1000 |
