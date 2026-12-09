"""Extended 6-8 Epoch 4-GPU Training Campaign for Top-Performing & Still-Rising ST1 Models.

Runs extended epochs with early stopping (`--patience 2`) and best-checkpoint restoration across 4 L40S GPUs:
- Wave 1 (Extended Text-Only Flagships):
  * enc_mdeberta_v3_base_ep7        (7 epochs, saves enc_mdeberta_v3_ft_ep7)
  * enc_afroxlmr_large_ce_ep6       (6 epochs full_finetuning CE, saves enc_afroxlmr_large_ce_ft_ep6)
  * enc_cpt_stacked_lapt_dapt_tapt_ep8 (8 epochs multitask CE, saves enc_cpt_stacked_ft_ep8)
  * enc_xlmr_base_ce_ep7            (7 epochs full_finetuning CE, saves enc_xlmr_base_ce_ft_ep7)
- Wave 2 (Extended Multimodal Flagships — 6 epochs + patience=2):
  * mm_cross_attn_afroxlmr_large_patches_ep6  (from enc_afroxlmr_large_ft)
  * mm_film_afroxlmr_large_3vis_ep6           (from enc_afroxlmr_large_ft)
  * mm_gmu_afroxlmr_large_ce_3vis_ep6         (from enc_afroxlmr_large_ce_ft_ep6)
  * mm_cross_attn_mdeberta_3vis_patches_ep6   (from enc_mdeberta_v3_ft_ep7)
  * mm_concat_cpt_afroxlmr_3vis_ep6           (from enc_cpt_stacked_ft_ep8)
"""
from __future__ import annotations

import sys
import time

import torch

from run_benchmark_parallel import BenchmarkJob, execute_dag_on_gpus


def build_extended_jobs() -> list[BenchmarkJob]:
    return [
        # --- Wave 1: Extended Text-Only Flagships (6-8 epochs, patience=2) ---
        BenchmarkJob(
            name="36_enc_mdeberta_v3_base_ep7",
            cmd_args=[
                "train_encoder.py",
                "--run_name", "enc_mdeberta_v3_base_ep7",
                "--backbone", "microsoft/mdeberta-v3-base",
                "--ft_strategy", "full_finetuning",
                "--loss_type", "ce",
                "--epochs", "7",
                "--patience", "2",
                "--batch_size", "64",
                "--lr", "2.5e-5",
                "--save_encoder_as", "enc_mdeberta_v3_ft_ep7",
                "--device", "{DEVICE}",
            ],
        ),
        BenchmarkJob(
            name="37_enc_afroxlmr_large_ce_ep6",
            cmd_args=[
                "train_encoder.py",
                "--run_name", "enc_afroxlmr_large_ce_ep6",
                "--backbone", "Davlan/afro-xlmr-large",
                "--ft_strategy", "full_finetuning",
                "--loss_type", "ce",
                "--epochs", "6",
                "--patience", "2",
                "--batch_size", "64",
                "--lr", "1.8e-5",
                "--save_encoder_as", "enc_afroxlmr_large_ce_ft_ep6",
                "--device", "{DEVICE}",
            ],
        ),
        BenchmarkJob(
            name="38_enc_cpt_stacked_ep8",
            cmd_args=[
                "train_encoder.py",
                "--run_name", "enc_cpt_stacked_lapt_dapt_tapt_ep8",
                "--backbone", "checkpoints/cpt_stacked_lapt_dapt_tapt_afroxlmr",
                "--ft_strategy", "multitask_ft",
                "--loss_type", "ce",
                "--epochs", "8",
                "--patience", "2",
                "--batch_size", "64",
                "--lr", "2.5e-5",
                "--save_encoder_as", "enc_cpt_stacked_ft_ep8",
                "--device", "{DEVICE}",
            ],
        ),
        BenchmarkJob(
            name="39_enc_xlmr_base_ce_ep7",
            cmd_args=[
                "train_encoder.py",
                "--run_name", "enc_xlmr_base_ce_ep7",
                "--backbone", "xlm-roberta-base",
                "--ft_strategy", "full_finetuning",
                "--loss_type", "ce",
                "--epochs", "7",
                "--patience", "2",
                "--batch_size", "64",
                "--lr", "2.5e-5",
                "--save_encoder_as", "enc_xlmr_base_ce_ft_ep7",
                "--device", "{DEVICE}",
            ],
        ),

        # --- Wave 2: Extended Multimodal Flagships (6 epochs, patience=2) ---
        BenchmarkJob(
            name="40_mm_cross_attn_afroxlmr_large_ep6",
            cmd_args=[
                "train_multimodal.py",
                "--run_name", "mm_cross_attn_afroxlmr_large_patches_ep6",
                "--fusion_type", "mm_cross_attn",
                "--text_backbone", "checkpoints/enc_afroxlmr_large_ft",
                "--vis_backbones", "vit,siglip,dinov2",
                "--patch_backbone", "siglip",
                "--epochs", "6",
                "--patience", "2",
                "--batch_size", "64",
                "--text_lr", "1.0e-5",
                "--fusion_lr", "9.0e-5",
                "--device", "{DEVICE}",
            ],
        ),
        BenchmarkJob(
            name="41_mm_film_afroxlmr_large_ep6",
            cmd_args=[
                "train_multimodal.py",
                "--run_name", "mm_film_afroxlmr_large_3vis_ep6",
                "--fusion_type", "mm_film",
                "--text_backbone", "checkpoints/enc_afroxlmr_large_ft",
                "--vis_backbones", "vit,siglip,dinov2",
                "--epochs", "6",
                "--patience", "2",
                "--batch_size", "64",
                "--text_lr", "1.0e-5",
                "--fusion_lr", "9.0e-5",
                "--device", "{DEVICE}",
            ],
        ),
        BenchmarkJob(
            name="42_mm_gmu_afroxlmr_large_ce_ep6",
            cmd_args=[
                "train_multimodal.py",
                "--run_name", "mm_gmu_afroxlmr_large_ce_3vis_ep6",
                "--fusion_type", "mm_gmu",
                "--text_backbone", "checkpoints/enc_afroxlmr_large_ce_ft_ep6",
                "--vis_backbones", "vit,siglip,dinov2",
                "--epochs", "6",
                "--patience", "2",
                "--batch_size", "64",
                "--text_lr", "1.0e-5",
                "--fusion_lr", "9.0e-5",
                "--device", "{DEVICE}",
            ],
            depends_on=["37_enc_afroxlmr_large_ce_ep6"],
        ),
        BenchmarkJob(
            name="43_mm_cross_attn_mdeberta_ep6",
            cmd_args=[
                "train_multimodal.py",
                "--run_name", "mm_cross_attn_mdeberta_3vis_patches_ep6",
                "--fusion_type", "mm_cross_attn",
                "--text_backbone", "checkpoints/enc_mdeberta_v3_ft_ep7",
                "--vis_backbones", "vit,siglip,dinov2",
                "--patch_backbone", "siglip",
                "--epochs", "6",
                "--patience", "2",
                "--batch_size", "96",
                "--text_lr", "1.2e-5",
                "--fusion_lr", "1.0e-4",
                "--device", "{DEVICE}",
            ],
            depends_on=["36_enc_mdeberta_v3_base_ep7"],
        ),
        BenchmarkJob(
            name="44_mm_concat_cpt_afroxlmr_ep6",
            cmd_args=[
                "train_multimodal.py",
                "--run_name", "mm_concat_cpt_afroxlmr_3vis_ep6",
                "--fusion_type", "mm_concat",
                "--text_backbone", "checkpoints/enc_cpt_stacked_ft_ep8",
                "--vis_backbones", "vit,siglip,dinov2",
                "--epochs", "6",
                "--patience", "2",
                "--batch_size", "128",
                "--text_lr", "1.2e-5",
                "--fusion_lr", "1.0e-4",
                "--device", "{DEVICE}",
            ],
            depends_on=["38_enc_cpt_stacked_ep8"],
        ),
    ]


def main() -> int:
    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    gpu_ids = list(range(n_gpus))
    print(f"[EXTENDED CAMPAIGN] Detected {n_gpus} GPUs: {gpu_ids}", flush=True)
    jobs = build_extended_jobs()
    rcs = execute_dag_on_gpus(jobs, gpu_ids)
    elapsed = time.time() - t0
    n_ok = sum(1 for v in rcs.values() if v == 0)
    n_fail = sum(1 for v in rcs.values() if v != 0)
    print(f"\n[EXTENDED CAMPAIGN DONE] {n_ok}/{len(jobs)} OK, {n_fail} FAILED in {elapsed/60:.1f} min", flush=True)
    for k, v in rcs.items():
        print(f"  {k}: rc={v}", flush=True)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
