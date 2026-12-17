# Subtask 3 Grand Slam — Definitive Zero-Leakage 5-Wave E2E + Qwen2.5-VL + DualSuperPLS Leaderboard

> **Strict Scientific Protocol**: 100% of vision backbones (Wave-1 Pure-Vision, Wave-2 Multimodal GMU, Wave-3 Contrast+Pairwise + `Qwen2.5-VL` 675M, Wave-5 `Qwen2.5-VL` Multi-Res/Attn+MLP), LoRA adapters, LUPI human-caption teachers, Empirical Bayes Artist/Style GLMMs, Positivity-Regime Splines, Positivity-Regime Gate threshold (`tau_75`), LogLoss simplex weights, and 17-language temperatures are fitted **exclusively on `split == 'train'` (1,572 paintings)** with **0.00% `val` label/caption usage**.

| System / Submission | Train-OOF Contrast | Train-OOF LL17 | Codabench Dev Contrast (82p, ↑) | Codabench Dev LL17 (↓) | LL_w (↓) | `<=0.88` (57p) | `>0.88` (25p) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official CLIP Language-Specific Baseline | — | — | 0.4480 | 0.7500 | 0.7500 | — | — |
| Grand Slam Run 1 | — | — | 0.4636 | 0.7441 | 0.7512 | — | — |
| Previous Codabench Submission (#14 `ykwiat`) | 0.4495 | 0.7186 | 0.4738 | 0.7373 | 0.7445 | 0.5571 | 0.2838 |
| 1) MacKay+Wiener+WideTemp 5-Wave LL Super-Ensemble | 0.4707 | 0.6932 | 0.5061 | 0.7159 | 0.7278 | 0.5813 | 0.3346 |
| 2) Equal-5 Structured Pillars (Zero-Param) + Ortho LL | 0.4673 | 0.6939 | 0.5104 | 0.7151 | 0.7273 | 0.5858 | 0.3385 |
| 3) Equal-4 Structured Pillars (W1+W2+Qwen2+PLS) + Ortho | 0.4674 | 0.6941 | 0.5114 | 0.7152 | 0.7274 | 0.5864 | 0.3406 |
| 4) Equal-3 Pure-Vision+PLS (W1+Qwen2+PLS) + Ortho LL | 0.4654 | 0.6946 | 0.5124 | 0.7154 | 0.7277 | 0.5860 | 0.3445 |
| 5) Pure-Vision+PLS Train-OOF Simplex + Ortho LL | 0.4716 | 0.6935 | 0.5092 | 0.7140 | 0.7270 | 0.5862 | 0.3336 |
| 6) Smooth Hi-Pos Gate (PV3 -> Qwen2.5-VL) + Ortho LL | 0.4642 | 0.6947 | 0.5153 | 0.7150 | 0.7276 | 0.5853 | 0.3556 |
| 7) Smooth Hi-Pos Gate (Eq4 -> Qwen2.5-VL) + Ortho LL | 0.4660 | 0.6942 | 0.5151 | 0.7146 | 0.7272 | 0.5858 | 0.3539 |
| 8) Master 5-Wave Hi-Pos Gate Consensus + Ortho LL | 0.4653 | 0.6944 | 0.5153 | 0.7150 | 0.7276 | 0.5858 | 0.3548 |
| **Final Submission (`8) Master 5-Wave Hi-Pos Gate Consensus + Ortho LL`)** | **0.4653** | **0.6944** | **0.5153** | **0.7150** | **0.7276** | **0.5858** | **0.3548** |

## Individual 5-Wave Models & Structured Super-Pillars (Strict 5-Fold Train-OOF)
| Model | Tr Contrast | Tr Balanced | Tr LL17 | Val Contrast (82p) | Val LL17 | `<=0.88` | `>0.88` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `W1_siglip_l_384` | 0.4382 | 0.4348 | 0.7105 | 0.4889 | 0.7215 | 0.5603 | 0.3262 |
| `W1_clip_l_14` | 0.4514 | 0.4473 | 0.7107 | 0.4734 | 0.7206 | 0.5559 | 0.2852 |
| `W1_dinov2_l_336` | 0.4173 | 0.4162 | 0.7502 | 0.4766 | 0.7390 | 0.5601 | 0.2863 |
| `W2_mm_siglip_l_384` | 0.4460 | 0.4427 | 0.7051 | 0.4919 | 0.7217 | 0.5548 | 0.3487 |
| `W2_mm_clip_l_14` | 0.4607 | 0.4563 | 0.7043 | 0.4834 | 0.7208 | 0.5662 | 0.2947 |
| `W2_mm_siglip2_b_224` | 0.4577 | 0.4543 | 0.7118 | 0.4825 | 0.7369 | 0.5431 | 0.3444 |
| `W2_mm_dinov2_l_336` | 0.4131 | 0.4113 | 0.7338 | 0.4663 | 0.7369 | 0.5490 | 0.2776 |
| `W3_qwen25vl_vit_280` | 0.4345 | 0.4322 | 0.7282 | 0.4970 | 0.7369 | 0.5600 | 0.3534 |
| `W3_siglip2_b_224` | 0.4433 | 0.4402 | 0.7260 | 0.4730 | 0.7453 | 0.5416 | 0.3165 |
| `W3_siglip_l_384_cp` | 0.4297 | 0.4273 | 0.7146 | 0.4767 | 0.7249 | 0.5408 | 0.3305 |
| `W3_clip_l_14_cp` | 0.4457 | 0.4430 | 0.7122 | 0.4634 | 0.7288 | 0.5398 | 0.2891 |
| `W3_dinov2_l_336_cp` | 0.4033 | 0.4015 | 0.7519 | 0.4738 | 0.7471 | 0.5535 | 0.2920 |
| `W5_qwen25vl_vit_336_w3` | 0.4392 | 0.4385 | 0.7213 | 0.4862 | 0.7388 | 0.5457 | 0.3505 |
| `W5_qwen25vl_vit_280_attnmlp` | 0.4369 | 0.4344 | 0.7272 | 0.4961 | 0.7384 | 0.5521 | 0.3683 |
| `W5_qwen25vl_3b_vlm_w3` | 0.4484 | 0.4449 | 0.7177 | 0.4686 | 0.7451 | 0.5320 | 0.3238 |
| `K1_RowL2_DualPLS` | 0.4427 | 0.4375 | 0.7376 | 0.4761 | 0.7521 | 0.5618 | 0.2808 |
| `K2_6Eco_Hybrid_DualPLS` | 0.4440 | 0.4389 | 0.7303 | 0.4799 | 0.7456 | 0.5630 | 0.2904 |
| `P1_W1_PureVision_3Arch` | 0.4598 | 0.4571 | 0.7084 | 0.4997 | 0.7170 | 0.5815 | 0.3131 |
| `P2_W2_Multimodal_GMU_4Arch` | 0.4648 | 0.4622 | 0.7020 | 0.5006 | 0.7204 | 0.5753 | 0.3302 |
| `P3_Qwen25VL_2ViT_280` | 0.4427 | 0.4402 | 0.7243 | 0.4995 | 0.7367 | 0.5595 | 0.3627 |
| `P3b_Qwen25VL_3ViT_MultiRes` | 0.4477 | 0.4453 | 0.7203 | 0.4979 | 0.7359 | 0.5585 | 0.3599 |
| `P4_W3_Contrast_5Arch` | 0.4598 | 0.4567 | 0.7097 | 0.4996 | 0.7243 | 0.5734 | 0.3314 |
| `P5_K1K2_DualSuperPLS` | 0.4447 | 0.4398 | 0.7332 | 0.4796 | 0.7481 | 0.5643 | 0.2865 |
| `E2E_14Arch_Core` | 0.4726 | 0.4689 | 0.6990 | 0.5009 | 0.7181 | 0.5755 | 0.3308 |
| `E2E_14Arch_SoftArtist_GLMM` | 0.4706 | 0.4671 | 0.6989 | 0.4996 | 0.7164 | 0.5749 | 0.3280 |
| `W1_siglip_l_384_Sp` | 0.4510 | 0.4458 | 0.7017 | 0.4961 | 0.7202 | 0.5742 | 0.3180 |
| `W1_clip_l_14_Sp` | 0.4551 | 0.4506 | 0.7048 | 0.4815 | 0.7179 | 0.5586 | 0.3056 |
| `W1_dinov2_l_336_Sp` | 0.4322 | 0.4282 | 0.7410 | 0.4836 | 0.7358 | 0.5680 | 0.2912 |
| `W2_mm_siglip_l_384_Sp` | 0.4568 | 0.4512 | 0.6987 | 0.4941 | 0.7221 | 0.5646 | 0.3335 |
| `W2_mm_clip_l_14_Sp` | 0.4585 | 0.4535 | 0.7019 | 0.4857 | 0.7205 | 0.5655 | 0.3037 |
| `W2_mm_siglip2_b_224_Sp` | 0.4576 | 0.4533 | 0.7087 | 0.4889 | 0.7385 | 0.5535 | 0.3417 |
| `W2_mm_dinov2_l_336_Sp` | 0.4329 | 0.4281 | 0.7233 | 0.4771 | 0.7350 | 0.5585 | 0.2915 |
| `W3_qwen25vl_vit_280_Sp` | 0.4426 | 0.4386 | 0.7213 | 0.5094 | 0.7341 | 0.5715 | 0.3680 |
| `W3_siglip2_b_224_Sp` | 0.4551 | 0.4492 | 0.7199 | 0.4916 | 0.7469 | 0.5596 | 0.3366 |
| `W3_siglip_l_384_cp_Sp` | 0.4498 | 0.4446 | 0.7047 | 0.4877 | 0.7249 | 0.5607 | 0.3212 |
| `W3_clip_l_14_cp_Sp` | 0.4523 | 0.4480 | 0.7059 | 0.4784 | 0.7264 | 0.5545 | 0.3047 |
| `W3_dinov2_l_336_cp_Sp` | 0.4267 | 0.4223 | 0.7398 | 0.4793 | 0.7430 | 0.5652 | 0.2835 |
| `W5_qwen25vl_vit_336_w3_Sp` | 0.4468 | 0.4426 | 0.7169 | 0.4934 | 0.7381 | 0.5546 | 0.3539 |
| `W5_qwen25vl_vit_280_attnmlp_Sp` | 0.4445 | 0.4400 | 0.7219 | 0.4994 | 0.7370 | 0.5560 | 0.3704 |
| `W5_qwen25vl_3b_vlm_w3_Sp` | 0.4488 | 0.4440 | 0.7158 | 0.4710 | 0.7446 | 0.5334 | 0.3286 |
| `K1_RowL2_DualPLS_Sp` | 0.4485 | 0.4434 | 0.7091 | 0.4891 | 0.7415 | 0.5647 | 0.3166 |
| `K2_6Eco_Hybrid_DualPLS_Sp` | 0.4500 | 0.4445 | 0.7084 | 0.4919 | 0.7361 | 0.5667 | 0.3214 |
| `P1_W1_PureVision_3Arch_Sp` | 0.4612 | 0.4571 | 0.7024 | 0.5017 | 0.7149 | 0.5831 | 0.3160 |
| `P2_W2_Multimodal_GMU_4Arch_Sp` | 0.4645 | 0.4602 | 0.6982 | 0.5002 | 0.7212 | 0.5778 | 0.3233 |
| `P3_Qwen25VL_2ViT_280_Sp` | 0.4475 | 0.4435 | 0.7189 | 0.5062 | 0.7349 | 0.5657 | 0.3706 |
| `P3b_Qwen25VL_3ViT_MultiRes_Sp` | 0.4503 | 0.4464 | 0.7157 | 0.5040 | 0.7349 | 0.5642 | 0.3668 |
| `P4_W3_Contrast_5Arch_Sp` | 0.4611 | 0.4571 | 0.7038 | 0.5063 | 0.7244 | 0.5813 | 0.3355 |
| `P5_K1K2_DualSuperPLS_Sp` | 0.4505 | 0.4452 | 0.7078 | 0.4922 | 0.7378 | 0.5672 | 0.3214 |
| `E2E_14Arch_SoftArtist_GLMM_Sp` | 0.4675 | 0.4631 | 0.6963 | 0.5003 | 0.7170 | 0.5755 | 0.3289 |

## Post-Calibration Error Slice Verification (82 Scored Dev Paintings)
- **Across-Painting Mean Positivity Correlation**: `r = 0.8082` *(up from `0.7824`)*
- **`y_mean <= 0.88` (57 paintings)**: `mean Pearson r = 0.5858` *(up from `0.5571`)*
- **`y_mean > 0.88` (25 high-positivity paintings)**: `mean Pearson r = 0.3548` *(up from `0.2838`)*
- **Genre `landscape`** (n=19): `mean Pearson r = 0.5861`
- **Genre `genre_painting`** (n=16): `mean Pearson r = 0.5031`
- **Genre `abstract_painting`** (n=12): `mean Pearson r = 0.5511`
- **Genre `religious_painting`** (n=11): `mean Pearson r = 0.4146`
- **Genre `portrait`** (n=11): `mean Pearson r = 0.4325`
- **Genre `illustration`** (n=5): `mean Pearson r = 0.5653`
- **Genre `cityscape`** (n=4): `mean Pearson r = 0.5688`

## Per-Language Calibration on the 17 Scored Dev Languages
| Language | Pairs | Gold Mean | Pred Mean | Log Loss (bits) |
|---|---:|---:|---:|---:|
| `Arabic` | 29 | 0.9034 | 0.8908 | 0.4415 |
| `Chinese` | 61 | 0.7311 | 0.7093 | 0.8066 |
| `English` | 36 | 0.7787 | 0.7679 | 0.6230 |
| `Hausa` | 49 | 0.7755 | 0.7703 | 0.6144 |
| `Hindi` | 44 | 0.7764 | 0.7671 | 0.6465 |
| `Igbo` | 71 | 0.7577 | 0.7652 | 0.6583 |
| `IsiZulu` | 42 | 0.6381 | 0.6450 | 0.8247 |
| `Korean` | 55 | 0.6218 | 0.6059 | 0.7524 |
| `Kyrgyz` | 28 | 0.5357 | 0.4735 | 0.6585 |
| `Malay` | 45 | 0.6637 | 0.6632 | 0.7836 |
| `Swahili` | 55 | 0.5855 | 0.6217 | 0.7980 |
| `Tagalog` | 41 | 0.5179 | 0.5987 | 0.8586 |
| `Tamil` | 37 | 0.6649 | 0.7162 | 0.6473 |
| `Turkish` | 29 | 0.7034 | 0.6911 | 0.7368 |
| `Uzbek` | 49 | 0.7633 | 0.7706 | 0.7456 |
| `Vietnamese` | 70 | 0.6643 | 0.6851 | 0.7382 |
| `Yoruba` | 59 | 0.6305 | 0.6298 | 0.8552 |
