# SemEval-2027 Task 12 (ArtEmotion-28 ST1) — Phase 2 Dedicated African-11 Leaderboard

*Last updated: 2026-12-09 17:31:59 | Primary Metric: Unweighted Mean Macro-F1 across the 11 Official African Languages (4 Regions)*

## Executive Summary (Before vs After on the 11 African Languages)
- **Run 1 (`st1_benchmark`) Reference Ensembles on African-11**: Text-Only = `0.5854` | Multimodal = `0.6098`
- **Phase 2 Best African-11 Text-Only (`super_ensemble_african11_text_only`)**: **`0.6141`** (`+0.0287` vs Run 1 Text-Only | Decoy Gate: `PASS` `100.00%`)
- **Phase 2 Best African-11 Multimodal (`super_ensemble_african11_multimodal`)**: **`0.6301`** (`+0.0203` vs Run 1 Multimodal | `+0.0161` vs Phase 2 Text-Only | African McNemar `p=8.27e-69` `PASS`)

## 1. Multimodal African-11 Champions & Ensembles
| Rank | Model | Family | African-11 F1 | North (1) | West (3) | East (3) | South (4) | Acc Real | Acc Decoy | McNemar (b/c) | McNemar p | Gate | Time (s) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| 1 | `super_ensemble_african11_multimodal` | Champion African-11 Super-Ensemble (multimodal+OOF_ThresholdCal) | **0.6301** | 0.6809 | 0.5793 | 0.6599 | 0.6333 | 0.6688 | 0.5556 | 388/46 | `8.27e-69` | **PASS** | 17 |
| 2 | `ens_global_african11_multimodal` | Global African-11 Ensemble (multimodal) | **0.6188** | 0.6564 | 0.5719 | 0.6415 | 0.6277 | 0.6605 | 0.5447 | 392/42 | `1.38e-72` | **PASS** | 1 |
| 3 | `ens_per_language_african11_multimodal` | Per-Language African-11 Ensemble (11-Lang OOF Dirichlet-L2, multimodal) | **0.6146** | 0.6712 | 0.5651 | 0.6491 | 0.6118 | 0.6602 | 0.5470 | 386/44 | `1.17e-69` | **PASS** | 13 |
| 4 | `ens_regional_african11_multimodal` | Regional African-11 Ensemble (North/West/East/South OOF, multimodal) | **0.6129** | 0.6600 | 0.5627 | 0.6363 | 0.6213 | 0.6605 | 0.5506 | 369/37 | `2.95e-70` | **PASS** | 7 |
| 5 | `mm_5_regional_multimodal_specialists_ep10` | Regional Multimodal Specialists (North/West/East/South, 10ep Hybrid CrossAttn+GMU) | **0.5909** | 0.6380 | 0.5716 | 0.6364 | 0.5594 | 0.6387 | 0.5536 | 279/22 | `3.64e-58` | **PASS** | 3052 |
| 6 | `mm_1_cross_attn_afroxlmr_large_cpt_patches_ep12` | Bidirectional Cross-Modal Patch Attention (AfroXLMR-Large-CPT + Large 208-Patches, 12ep) | **0.5819** | 0.6571 | 0.5435 | 0.5727 | 0.5987 | 0.6380 | 0.5212 | 456/103 | `2.92e-54` | **PASS** | 2292 |
| 7 | `mm_5_spec_east_africa` | Regional Multimodal Specialist (East Africa, 10ep Hybrid CrossAttn+GMU) | **0.5770** | 0.6182 | 0.5506 | 0.6364 | 0.5419 | 0.6416 | 0.5662 | 255/27 | `5.24e-48` | **PASS** | 621 |
| 8 | `mm_4_hybrid_cross_attn_gmu_film_ep12` | Unified Hybrid Cross-Attention + Regional/Color FiLM + GMU Gate (12ep) | **0.5757** | 0.6363 | 0.5516 | 0.6259 | 0.5411 | 0.6426 | 0.5735 | 233/24 | `1.76e-44` | **PASS** | 2312 |
| 9 | `mm_2_gmu_afroxlmr_large_cpt_ep12` | Gated Multimodal Unit GMU (AfroXLMR-Large-CPT + 3xLarge-Vis + Color32D, 12ep) | **0.5747** | 0.6469 | 0.5293 | 0.5742 | 0.5912 | 0.6300 | 0.5132 | 448/95 | `4.34e-56` | **PASS** | 2135 |
| 10 | `mm_5_spec_north_africa` | Regional Multimodal Specialist (North Africa, 10ep Hybrid CrossAttn+GMU) | **0.5725** | 0.6380 | 0.5419 | 0.6179 | 0.5451 | 0.6416 | 0.5635 | 273/37 | `6.50e-46` | **PASS** | 711 |
| 11 | `mm_5_spec_south_africa` | Regional Multimodal Specialist (South Africa, 10ep Hybrid CrossAttn+GMU) | **0.5681** | 0.6170 | 0.5333 | 0.5981 | 0.5594 | 0.6304 | 0.5480 | 282/33 | `9.56e-51` | **PASS** | 748 |
| 12 | `mm_3_film_afroxlmr_large_cpt_ep12` | Feature-wise Linear Modulation FiLM (AfroXLMR-Large-CPT + Regional/Color FiLM, 12ep) | **0.5666** | 0.6247 | 0.5501 | 0.5931 | 0.5445 | 0.6370 | 0.5298 | 410/86 | `6.54e-52` | **PASS** | 4026 |
| 13 | `mm_5_spec_west_africa` | Regional Multimodal Specialist (West Africa, 10ep Hybrid CrossAttn+GMU) | **0.5616** | 0.6287 | 0.5716 | 0.5900 | 0.5160 | 0.6327 | 0.5516 | 268/23 | `2.03e-54` | **PASS** | 972 |

## 2. Text-Only African-11 Champions & Ensembles
| Rank | Model | Family | African-11 F1 | North (1) | West (3) | East (3) | South (4) | Val Acc | Decoy Agree | Gate | Time (s) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| 1 | `super_ensemble_african11_text_only` | Champion African-11 Super-Ensemble (text_only+OOF_ThresholdCal) | **0.6141** | 0.6710 | 0.5766 | 0.6272 | 0.6181 | 0.6777 | 100.00% | **PASS** | 17 |
| 2 | `ens_global_african11_text_only` | Global African-11 Ensemble (text_only) | **0.6085** | 0.6674 | 0.5766 | 0.6145 | 0.6132 | 0.6777 | 100.00% | **PASS** | 1 |
| 3 | `ens_regional_african11_text_only` | Regional African-11 Ensemble (North/West/East/South OOF, text_only) | **0.5947** | 0.6710 | 0.5632 | 0.5998 | 0.5955 | 0.6674 | 100.00% | **PASS** | 6 |
| 4 | `txt_2_afroxlmr_large_cpt_full_ce_ep12` | AfroXLMR-Large CPT + Full CE + [Lang|Region] + R-Drop + EMA (12+ ep) | **0.5932** | 0.6426 | 0.5661 | 0.6158 | 0.5842 | 0.6443 | 100.00% | **PASS** | 3449 |
| 5 | `txt_3_afroxlmr_large_cpt_cb_focal_ep12` | AfroXLMR-Large CPT + Per-Lang African CB-Focal(g=2.0) + R-Drop + EMA (12+ ep) | **0.5909** | 0.6564 | 0.5759 | 0.6106 | 0.5710 | 0.6545 | 100.00% | **PASS** | 6442 |
| 6 | `ens_per_language_african11_text_only` | Per-Language African-11 Ensemble (11-Lang OOF Dirichlet-L2, text_only) | **0.5874** | 0.6615 | 0.5680 | 0.5884 | 0.5826 | 0.6698 | 100.00% | **PASS** | 12 |
| 7 | `txt_4_regional_specialists_north_west_east_south` | Regional African Specialists (North/West/East/South, 8ep from txt_1) | **0.5840** | 0.6472 | 0.5671 | 0.5835 | 0.5813 | 0.6565 | 100.00% | **PASS** | 3008 |
| 8 | `txt_6_dense_knn_cpt_african11` | Multi-Scale Dense kNN Retriever (k={7,15,25} on txt_1) | **0.5693** | 0.6489 | 0.5430 | 0.5914 | 0.5526 | 0.6522 | 100.00% | **PASS** | 78 |
| 9 | `txt_1_afroxlmr_large_cpt_multitask_ep12` | AfroXLMR-Large CPT + Multi-Task + AuxMLM + R-Drop + EMA (12+ ep) | **0.5682** | 0.6405 | 0.5428 | 0.5799 | 0.5603 | 0.6502 | 100.00% | **PASS** | 4932 |
| 10 | `txt_4_spec_south_africa` | Regional African Specialist (South Africa, 8ep from txt_1) | **0.5669** | 0.6218 | 0.5256 | 0.5708 | 0.5813 | 0.6410 | 100.00% | **PASS** | 848 |
| 11 | `txt_4_spec_east_africa` | Regional African Specialist (East Africa, 8ep from txt_1) | **0.5665** | 0.6097 | 0.5325 | 0.5835 | 0.5686 | 0.6456 | 100.00% | **PASS** | 684 |
| 12 | `txt_4_spec_west_africa` | Regional African Specialist (West Africa, 8ep from txt_1) | **0.5650** | 0.6215 | 0.5671 | 0.5892 | 0.5311 | 0.6486 | 100.00% | **PASS** | 1094 |
| 13 | `txt_5_mdeberta_v3_and_afriberta_large_ep12` | Architectural Diversity Blend (mDeBERTa-v3 + AfriBERTa-Large) | **0.5624** | 0.5940 | 0.5490 | 0.5772 | 0.5535 | 0.6420 | 100.00% | **PASS** | 7688 |
| 14 | `txt_4_spec_north_africa` | Regional African Specialist (North Africa, 8ep from txt_1) | **0.5619** | 0.6472 | 0.5354 | 0.5796 | 0.5471 | 0.6426 | 100.00% | **PASS** | 382 |
| 15 | `txt_5a_mdeberta_v3_base_ep12` | mDeBERTa-v3-base + Multi-Task + R-Drop + EMA (12+ ep TF32) | **0.5458** | 0.5934 | 0.5038 | 0.5622 | 0.5530 | 0.6248 | 100.00% | **PASS** | 5949 |
| 16 | `txt_5b_afriberta_large_ep12` | AfriBERTa-Large + Multi-Task + R-Drop + EMA (12 ep African-11) | **0.4883** | 0.1922 | 0.5314 | 0.5376 | 0.4931 | 0.5907 | 100.00% | **PASS** | 1740 |

## 3. Per-Region & Per-Language Before (`st1_benchmark`) vs After (`st1_african_11`)
| Region | Language | Run 1 Text-Only | Phase 2 Text-Only | Text Gain | Run 1 Multimodal | Phase 2 Multimodal | MM Gain |
|---|---|---:|---:|---:|---:|---:|---:|
| North Africa | `Darija` | 0.6183 | **0.6710** | `+0.0527` | 0.6754 | **0.6809** | `+0.0055` |
| West Africa | `Hausa` | 0.5126 | **0.5696** | `+0.0570` | 0.5283 | **0.5876** | `+0.0593` |
| West Africa | `Igbo` | 0.5763 | **0.6012** | `+0.0249` | 0.6552 | **0.6122** | `-0.0429` |
| West Africa | `Yoruba` | 0.5204 | **0.5590** | `+0.0386` | 0.5237 | **0.5381** | `+0.0144` |
| **West Africa Mean (3)** | *Regional Avg* | *0.5365* | *0.5766* | *`+0.0402`* | *0.5691* | *0.5793* | *`+0.0103`* |
| East Africa | `Swahili` | 0.7326 | **0.7130** | `-0.0197` | 0.7350 | **0.7101** | `-0.0248` |
| East Africa | `Kinyarwanda` | 0.5038 | **0.5916** | `+0.0878` | 0.5676 | **0.6326** | `+0.0650` |
| East Africa | `Emakhuwa` | 0.5604 | **0.5770** | `+0.0166` | 0.5592 | **0.6369** | `+0.0777` |
| **East Africa Mean (3)** | *Regional Avg* | *0.5989* | *0.6272* | *`+0.0282`* | *0.6206* | *0.6599* | *`+0.0393`* |
| South Africa | `IsiZulu` | 0.6694 | **0.6960** | `+0.0266` | 0.6551 | **0.6603** | `+0.0052` |
| South Africa | `IsiXhosa` | 0.5031 | **0.4777** | `-0.0254` | 0.5087 | **0.5389** | `+0.0302` |
| South Africa | `Setswana` | 0.5356 | **0.6004** | `+0.0649` | 0.5978 | **0.6045** | `+0.0067` |
| South Africa | `IsiNdebele` | 0.7067 | **0.6984** | `-0.0083` | 0.7019 | **0.7295** | `+0.0277` |
| **South Africa Mean (4)** | *Regional Avg* | *0.6037* | *0.6181* | *`+0.0145`* | *0.6159* | *0.6333* | *`+0.0174`* |
| **ALL AFRICA (11)** | **Macro-F1 (11)** | **0.5854** | **0.6141** | **`+0.0287`** | **0.6098** | **0.6301** | **`+0.0203`** |
