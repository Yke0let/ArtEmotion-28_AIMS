# SemEval-2027 Task 12 (ArtEmotion-28 ST1) — Phase 3 `winry` Breaker Leaderboard

*Generated: 2026-12-12 13:46:45 | Protocol: 100% Leak-Free Nested 5-Fold Painting-Grouped OOF (`86` val paintings disjoint across folds)*

## 1. Executive Summary & Codabench Trajectory
- **Previous Official Codabench Score (`st1_african11_codabench_submission.zip`)**: Multimodal = `0.6426` | Text-Only = `0.6286` *(Target `winry` = `0.6448`, gap `-0.0022`)*
- **Phase 3 Leak-Free OOF Multimodal (`meta_ensemble_phase3_multimodal`)**: **`0.6612`** (`+0.0220` vs Phase 2 `0.6393` -> **Projected Codabench: `~0.6646`**)
- **Phase 3 Leak-Free OOF Text-Only (`meta_ensemble_phase3_text_only`)**: **`0.6426`** (`+0.0165` vs Phase 2 `0.6260` -> **Projected Codabench: `~0.6451`**)
- **Multimodal Fusion Gain (`ΔFusion = F1_MM - F1_Text`)**: **`+0.0187`** (`21/28` fusion-positive languages)
- **Decoy & Anti-Collapse Gates**:
  - **Text-Only Decoy Agreement**: Val = **`100.00%`** (`PASS`) | Test (`8,143` decoy pairs) = **`100.00%`** (`PASS`)
  - **Multimodal Image Reliance (`F1_real - F1_decoy`)**: **`+0.1222`** (constraint `>= 0.0350` -> **`PASS`**)
  - **Multimodal One-Sided McNemar Test**: `b/c = 913/92`, **`p = 5.61e-171`** (constraint `< 1e-50` -> **`PASS`**)

## 2. Progression Across Phases (28 Languages, African-11, Asian-16, English)
| System / Stage | Track | Macro-F1 (28) | African-11 | Asian-16 | English | Test-20 (no EN/AR/ZH) | ΔFusion | Image Reliance | McNemar (b/c) | McNemar p | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| Run 1 (`st1_benchmark`) | Text-Only | 0.6148 | 0.5854 | 0.6390 | 0.5498 | 0.6126 | — | 0.0000 | — | `100.00%` | **PASS** |
| Phase 2 Hybrid (`0.6286` LB) | Text-Only | 0.6260 | 0.6141 | 0.6390 | 0.5498 | 0.6252 | — | 0.0000 | — | `100.00%` | **PASS** |
| Phase 3 OOF Dirichlet-L2 (Uncal) | Text-Only | 0.6426 | 0.6375 | 0.6494 | 0.5886 | 0.6413 | — | 0.0000 | — | `100.00%` | **PASS** |
| **Phase 3 OOF Final (+Cal)** | **Text-Only** | **0.6426** | **0.6375** | **0.6494** | **0.5886** | **0.6413** | — | 0.0000 | — | `100.00%` | **PASS** |
| Run 1 (`st1_benchmark`) | Multimodal | 0.6313 | 0.6098 | 0.6511 | 0.5494 | 0.6314 | `+0.0165` | `+0.1218` | 938/132 | `1.35e-150` | **PASS** |
| Phase 2 Hybrid (`0.6426` LB) | Multimodal | 0.6393 | 0.6301 | 0.6511 | 0.5494 | 0.6403 | `+0.0132` | `+0.1136` | 899/116 | `5.82e-151` | **PASS** |
| Phase 3 OOF Pure MM (P1+P2) | Multimodal | 0.6576 | 0.6451 | 0.6712 | 0.5779 | 0.6568 | `+0.0151` | `+0.1281` | 1000/110 | `1.84e-180` | **PASS** |
| Phase 3 OOF + Co-Blend (`β<=0.25`) | Multimodal | 0.6612 | 0.6486 | 0.6751 | 0.5799 | 0.6608 | `+0.0187` | `+0.1222` | 913/92 | `5.61e-171` | **PASS** |
| **Phase 3 OOF Final (+CoBlend+Cal)** | **Multimodal** | **0.6612** | **0.6486** | **0.6751** | **0.5799** | **0.6608** | **`+0.0187`** | **`+0.1222`** | **913/92** | **`5.61e-171`** | **PASS** |

## 3. Per-Language Breakdown Across All 28 Languages (Phase 2 LB Baseline vs Phase 3 OOF)
| Group / Region | Language | P2 Text | **P3 Text (OOF)** | Gain Text | P2 MM | **P3 MM (OOF)** | Gain MM | β_coblend | ΔFusion (P3) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| North Africa | `Darija` | 0.6710 | **0.6722** | `+0.0012` | 0.6809 | **0.6826** | `+0.0017` | 0.040 | `+0.0104` |
| West Africa | `Hausa` | 0.5696 | **0.6359** | `+0.0663` | 0.5876 | **0.6101** | `+0.0225` | 0.070 | `-0.0258` |
| West Africa | `Igbo` | 0.6012 | **0.6402** | `+0.0390` | 0.6122 | **0.6299** | `+0.0176` | 0.160 | `-0.0104` |
| West Africa | `Yoruba` | 0.5590 | **0.5642** | `+0.0052` | 0.5381 | **0.5687** | `+0.0306` | 0.000 | `+0.0045` |
| East Africa | `Swahili` | 0.7130 | **0.7323** | `+0.0194` | 0.7101 | **0.7282** | `+0.0180` | 0.020 | `-0.0041` |
| East Africa | `Kinyarwanda` | 0.5916 | **0.6268** | `+0.0352` | 0.6326 | **0.6350** | `+0.0023` | 0.000 | `+0.0081` |
| East Africa | `Emakhuwa` | 0.5770 | **0.5857** | `+0.0087` | 0.6369 | **0.6369** | `+0.0000` | 0.000 | `+0.0513` |
| South Africa | `IsiZulu` | 0.6960 | **0.6960** | `+0.0000` | 0.6603 | **0.6879** | `+0.0277` | 0.000 | `-0.0081` |
| South Africa | `IsiXhosa` | 0.4777 | **0.5605** | `+0.0828` | 0.5389 | **0.5739** | `+0.0350` | 0.080 | `+0.0134` |
| South Africa | `Setswana` | 0.6004 | **0.6004** | `+0.0000` | 0.6045 | **0.6139** | `+0.0094` | 0.000 | `+0.0135` |
| South Africa | `IsiNdebele` | 0.6984 | **0.6984** | `+0.0000` | 0.7295 | **0.7671** | `+0.0376` | 0.090 | `+0.0687` |
| Middle East / West Asia | `Arabic` | 0.4859 | **0.4991** | `+0.0133` | 0.4654 | **0.5326** | `+0.0672` | 0.000 | `+0.0334` |
| Middle East / West Asia | `Turkish` | 0.6130 | **0.6342** | `+0.0212` | 0.5976 | **0.6117** | `+0.0140` | 0.040 | `-0.0225` |
| South Asia | `Hindi` | 0.6905 | **0.6905** | `+0.0000` | 0.7038 | **0.7107** | `+0.0069` | 0.000 | `+0.0203` |
| South Asia | `Tamil` | 0.7670 | **0.7670** | `+0.0000` | 0.7944 | **0.8114** | `+0.0171` | 0.050 | `+0.0444` |
| South Asia | `Urdu` | 0.4836 | **0.4836** | `+0.0000` | 0.4688 | **0.4920** | `+0.0232` | 0.080 | `+0.0085` |
| Central Asia | `Kazakh` | 0.5901 | **0.5901** | `+0.0000` | 0.5885 | **0.6268** | `+0.0383` | 0.150 | `+0.0367` |
| Central Asia | `Kyrgyz` | 0.8373 | **0.8422** | `+0.0048` | 0.8385 | **0.8412** | `+0.0027` | 0.000 | `-0.0010` |
| Central Asia | `Uzbek` | 0.5708 | **0.5924** | `+0.0216` | 0.6271 | **0.6630** | `+0.0359` | 0.020 | `+0.0705` |
| Southeast Asia | `Burmese` | 0.7215 | **0.7376** | `+0.0162` | 0.7389 | **0.7424** | `+0.0035` | 0.000 | `+0.0047` |
| Southeast Asia | `Indonesian` | 0.4530 | **0.4783** | `+0.0253` | 0.5118 | **0.5556** | `+0.0438` | 0.000 | `+0.0773` |
| Southeast Asia | `Malay` | 0.5417 | **0.5619** | `+0.0202` | 0.5829 | **0.6059** | `+0.0231` | 0.000 | `+0.0441` |
| Southeast Asia | `Tagalog` | 0.5491 | **0.5552** | `+0.0060` | 0.5504 | **0.5558** | `+0.0055` | 0.030 | `+0.0007` |
| Southeast Asia | `Thai` | 0.6991 | **0.7114** | `+0.0123` | 0.7198 | **0.7491** | `+0.0294` | 0.000 | `+0.0377` |
| Southeast Asia | `Vietnamese` | 0.7383 | **0.7497** | `+0.0114` | 0.7483 | **0.7609** | `+0.0126` | 0.090 | `+0.0113` |
| East Asia | `Chinese` | 0.8625 | **0.8713** | `+0.0088` | 0.8760 | **0.8831** | `+0.0071` | 0.000 | `+0.0117` |
| East Asia | `Korean` | 0.6208 | **0.6260** | `+0.0052` | 0.6058 | **0.6585** | `+0.0527` | 0.080 | `+0.0325` |
| English | `English` | 0.5498 | **0.5886** | `+0.0388` | 0.5494 | **0.5799** | `+0.0305` | 0.020 | `-0.0087` |
| **AFRICA (11)** | **Mean (11)** | 0.6141 | **0.6375** | `+0.0234` | 0.6301 | **0.6486** | `+0.0184` | — | `+0.0111` |
| **ASIA (16)** | **Mean (16)** | 0.6390 | **0.6494** | `+0.0104` | 0.6511 | **0.6751** | `+0.0239` | — | `+0.0257` |
| **ENGLISH (1)** | **English** | 0.5498 | **0.5886** | `+0.0388` | 0.5494 | **0.5799** | `+0.0305` | 0.020 | `-0.0087` |
| **GLOBAL (28)** | **Macro-F1 (28)** | **0.6260** | **0.6426** | **`+0.0165`** | **0.6393** | **0.6612** | **`+0.0220`** | — | **`+0.0187`** |

## 4. Submission Archive Verification
- **Archive**: `/home/31940242/AI FOR SCIENCE/ALMM/FINAL-CAPSTONE/experiments/st1_phase3_winry_breaker/submissions/st1_instant_beat_winry.zip` (`0.098 MB`)
- **Files at Root**: `predictions_text.csv`, `predictions_multimodal.csv` (`16,114` rows each, exact header `id,label`)
- **Duplicate `(language, caption)` Decoy Pairs (`8,143` pairs)**: Text-Only Agreement = **`100.00%`** | Multimodal Visual Shift Rate = **`12.85%`**
- **Previous Directories Untouched (`baselines/`, `st1_benchmark/`, `st1_african_11/`)**: `False`
