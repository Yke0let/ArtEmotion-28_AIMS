"""Parallel 4-GPU HPC Job Scheduler for SemEval-2027 Task 12 (ArtEmotion-28) — Subtask 1 Unified Benchmark.

Schedules independent training jobs dynamically across all available NVIDIA L40S GPUs (cuda:0..cuda:3),
respecting DAG dependencies (e.g. Visual Cache -> CPT -> Supervised Encoders -> Multimodal Fusion + LLM Steering -> Ensembling).
"""
from __future__ import annotations

import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from config import BENCHMARK_DIR, LOGS_DIR

PYTHON_BIN = str(BENCHMARK_DIR / ".venv" / "bin" / "python")


@dataclass
class BenchmarkJob:
    name: str
    cmd_args: list[str]
    needs_gpu: bool = True
    depends_on: list[str] = field(default_factory=list)


def run_job_subprocess(job: BenchmarkJob, gpu_id: int | None) -> tuple[str, int, float]:
    t0 = time.time()
    log_path = LOGS_DIR / f"{job.name}.log"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "true"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    full_cmd = [PYTHON_BIN] + job.cmd_args
    if gpu_id is not None:
        # Pass --device cuda:<gpu_id> explicitly (keeps all 4 GPUs visible or isolates to target GPU)
        full_cmd = [arg.replace("{DEVICE}", f"cuda:{gpu_id}") for arg in full_cmd]

    dev_tag = f"cuda:{gpu_id}" if gpu_id is not None else "CPU"
    print(f"[LAUNCH] {job.name} on {dev_tag} -> {log_path.name}", flush=True)

    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            full_cmd,
            cwd=str(BENCHMARK_DIR),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
        rc = proc.wait()

    dur = time.time() - t0
    status = "OK" if rc == 0 else f"FAILED(rc={rc})"
    print(f"[FINISH] {job.name} on {dev_tag} | {status} in {dur:.1f}s", flush=True)
    return job.name, rc, dur


def execute_dag_on_gpus(jobs: list[BenchmarkJob], gpu_ids: list[int]) -> dict[str, int]:
    """Dynamic multi-GPU DAG scheduler: assigns ready GPU jobs to free GPUs immediately."""
    completed: set[str] = set()
    failed: set[str] = set()
    running: set[str] = set()
    return_codes: dict[str, int] = {}

    free_gpus: queue.Queue[int] = queue.Queue()
    for g in gpu_ids:
        free_gpus.put(g)

    lock = threading.Lock()
    done_event = threading.Event()

    def _worker(job: BenchmarkJob, gpu_id: int | None) -> None:
        _, rc, _ = run_job_subprocess(job, gpu_id)
        with lock:
            running.remove(job.name)
            return_codes[job.name] = rc
            if rc == 0:
                completed.add(job.name)
            else:
                failed.add(job.name)
            if gpu_id is not None:
                free_gpus.put(gpu_id)
            done_event.set()

    pending = list(jobs)
    active_threads: list[threading.Thread] = []

    while pending or running:
        launched_any = False
        with lock:
            still_pending: list[BenchmarkJob] = []
            for job in pending:
                if any(dep in failed for dep in job.depends_on):
                    print(f"[SKIP] {job.name} skipped because dependency failed: {job.depends_on}", flush=True)
                    failed.add(job.name)
                    return_codes[job.name] = -1
                    continue

                if all(dep in completed for dep in job.depends_on):
                    if not job.needs_gpu:
                        running.add(job.name)
                        t = threading.Thread(target=_worker, args=(job, None), daemon=True)
                        t.start()
                        active_threads.append(t)
                        launched_any = True
                    elif not free_gpus.empty():
                        g_id = free_gpus.get()
                        running.add(job.name)
                        t = threading.Thread(target=_worker, args=(job, g_id), daemon=True)
                        t.start()
                        active_threads.append(t)
                        launched_any = True
                    else:
                        still_pending.append(job)
                else:
                    still_pending.append(job)
            pending = still_pending

        if not (pending or running):
            break
        if not launched_any:
            done_event.wait(timeout=2.0)
            done_event.clear()

    for t in active_threads:
        t.join()

    return return_codes


def build_full_benchmark_jobs() -> list[BenchmarkJob]:
    """Complete DAG covering EVERY course slide approach + EVERY advanced multimodal/anti-decoy approach."""
    return [
        # --- Wave 0: CPU N-Gram TF-IDF + Pre-Transformer RNN/CNN ---
        BenchmarkJob(
            name="01_ngram_tfidf_logreg",
            cmd_args=["classical_and_pretransformer.py", "--model", "ngram_tfidf_logreg"],
            needs_gpu=False,
        ),
        BenchmarkJob(
            name="02_bilstm_bahdanau_attn",
            cmd_args=["classical_and_pretransformer.py", "--model", "bilstm_bahdanau_attn", "--epochs", "8", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="03_kim_cnn",
            cmd_args=["classical_and_pretransformer.py", "--model", "kim_cnn", "--epochs", "8", "--device", "{DEVICE}"],
        ),

        # --- Wave 1: Continual / Adaptive Pretraining (CPT: LAPT/MAFT, DAPT, TAPT, Stacked) ---
        BenchmarkJob(
            name="04_cpt_stacked_afroxlmr",
            cmd_args=["adaptive_pretraining.py", "--mode", "stacked_lapt_dapt_tapt", "--base_backbone", "Davlan/afro-xlmr-base", "--tag", "afroxlmr", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="05_cpt_dapt_only_afroxlmr",
            cmd_args=["adaptive_pretraining.py", "--mode", "dapt", "--base_backbone", "Davlan/afro-xlmr-base", "--tag", "afroxlmr_dapt", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="06_cpt_tapt_only_afroxlmr",
            cmd_args=["adaptive_pretraining.py", "--mode", "tapt", "--base_backbone", "Davlan/afro-xlmr-base", "--tag", "afroxlmr_tapt", "--device", "{DEVICE}"],
        ),

        # --- Wave 2: Encoder-Only Family & Input Formatting + All 6 Fine-Tuning Strategies ---
        BenchmarkJob(
            name="07_enc_xlmr_base_caption_only",
            cmd_args=["train_encoder.py", "--run_name", "enc_xlmr_base_caption_only", "--backbone", "xlm-roberta-base", "--ft_strategy", "full_finetuning", "--text_format", "caption_only", "--epochs", "4", "--batch_size", "128", "--lr", "2.5e-5", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="08_enc_xlmr_base_lang_prefix",
            cmd_args=["train_encoder.py", "--run_name", "enc_xlmr_base_lang_prefix", "--backbone", "xlm-roberta-base", "--ft_strategy", "full_finetuning", "--text_format", "lang_prefix", "--epochs", "4", "--batch_size", "128", "--lr", "2.5e-5", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="09_enc_distilbert_m_full_ft",
            cmd_args=["train_encoder.py", "--run_name", "enc_distilbert_multilingual", "--backbone", "distilbert-base-multilingual-cased", "--ft_strategy", "full_finetuning", "--text_format", "lang_prefix", "--epochs", "4", "--batch_size", "192", "--lr", "3.5e-5", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="10_enc_afroxlmr_base_feature_extraction",
            cmd_args=["train_encoder.py", "--run_name", "enc_afroxlmr_feature_extraction", "--backbone", "Davlan/afro-xlmr-base", "--ft_strategy", "feature_extraction", "--epochs", "5", "--batch_size", "256", "--lr", "1e-3", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="11_enc_afroxlmr_base_full_ft",
            cmd_args=["train_encoder.py", "--run_name", "enc_afroxlmr_base_full_ft", "--backbone", "Davlan/afro-xlmr-base", "--ft_strategy", "full_finetuning", "--epochs", "4", "--batch_size", "128", "--lr", "2.5e-5", "--save_encoder_as", "enc_afroxlmr_base_ft", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="12_enc_afroxlmr_base_discriminative_ulmfit",
            cmd_args=["train_encoder.py", "--run_name", "enc_afroxlmr_discriminative_ulmfit", "--backbone", "Davlan/afro-xlmr-base", "--ft_strategy", "discriminative_ft", "--epochs", "4", "--batch_size", "128", "--lr", "3.5e-5", "--lr_decay", "1.35", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="13_enc_afroxlmr_base_stilts",
            cmd_args=["train_encoder.py", "--run_name", "enc_afroxlmr_sequential_stilts", "--backbone", "Davlan/afro-xlmr-base", "--ft_strategy", "sequential_stilts", "--epochs", "4", "--batch_size", "128", "--lr", "2.5e-5", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="14_enc_afroxlmr_base_multitask_mlm",
            cmd_args=["train_encoder.py", "--run_name", "enc_afroxlmr_multitask_mlm", "--backbone", "Davlan/afro-xlmr-base", "--ft_strategy", "multitask_ft", "--epochs", "4", "--batch_size", "128", "--lr", "2.5e-5", "--save_encoder_as", "enc_afroxlmr_mtdnn", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="15_enc_afroxlmr_base_peft_adapters",
            cmd_args=["train_encoder.py", "--run_name", "enc_afroxlmr_peft_houlsby_adapters", "--backbone", "Davlan/afro-xlmr-base", "--ft_strategy", "peft_adapters", "--epochs", "4", "--batch_size", "128", "--lr", "5e-4", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="16_enc_afroxlmr_base_peft_lora",
            cmd_args=["train_encoder.py", "--run_name", "enc_afroxlmr_peft_lora", "--backbone", "Davlan/afro-xlmr-base", "--ft_strategy", "peft_lora", "--epochs", "4", "--batch_size", "128", "--lr", "3.5e-4", "--device", "{DEVICE}"],
        ),

        # CPT-Adapted Supervised Runs (LAPT -> DAPT -> TAPT -> FT, plus individual CPT ablations)
        BenchmarkJob(
            name="17_enc_cpt_lapt_maft_ft",
            cmd_args=["train_encoder.py", "--run_name", "enc_cpt_lapt_maft_afroxlmr", "--backbone", "checkpoints/cpt_lapt_maft_afroxlmr", "--ft_strategy", "full_finetuning", "--loss_type", "ce", "--epochs", "4", "--batch_size", "64", "--lr", "3.0e-5", "--device", "{DEVICE}"],
            depends_on=["04_cpt_stacked_afroxlmr"],
        ),
        BenchmarkJob(
            name="18_enc_cpt_dapt_ft",
            cmd_args=["train_encoder.py", "--run_name", "enc_cpt_dapt_afroxlmr", "--backbone", "checkpoints/cpt_dapt_afroxlmr_dapt", "--ft_strategy", "full_finetuning", "--loss_type", "ce", "--epochs", "4", "--batch_size", "64", "--lr", "3.0e-5", "--device", "{DEVICE}"],
            depends_on=["05_cpt_dapt_only_afroxlmr"],
        ),
        BenchmarkJob(
            name="19_enc_cpt_tapt_ft",
            cmd_args=["train_encoder.py", "--run_name", "enc_cpt_tapt_afroxlmr", "--backbone", "checkpoints/cpt_tapt_afroxlmr_tapt", "--ft_strategy", "full_finetuning", "--loss_type", "cb_focal", "--epochs", "4", "--batch_size", "64", "--lr", "3.5e-5", "--device", "{DEVICE}"],
            depends_on=["06_cpt_tapt_only_afroxlmr"],
        ),
        BenchmarkJob(
            name="20_enc_cpt_stacked_lapt_dapt_tapt_ft",
            cmd_args=["train_encoder.py", "--run_name", "enc_cpt_stacked_lapt_dapt_tapt", "--backbone", "checkpoints/cpt_stacked_lapt_dapt_tapt_afroxlmr", "--ft_strategy", "multitask_ft", "--loss_type", "ce", "--epochs", "5", "--batch_size", "64", "--lr", "3.0e-5", "--save_encoder_as", "enc_cpt_stacked_ft", "--device", "{DEVICE}"],
            depends_on=["04_cpt_stacked_afroxlmr"],
        ),

        # Heavy Flagship Encoders: mDeBERTa-v3-base & Afro-XLMR-Large
        BenchmarkJob(
            name="21_enc_mdeberta_v3_base",
            cmd_args=["train_encoder.py", "--run_name", "enc_mdeberta_v3_base", "--backbone", "microsoft/mdeberta-v3-base", "--ft_strategy", "full_finetuning", "--loss_type", "ce", "--epochs", "4", "--batch_size", "64", "--lr", "2.5e-5", "--save_encoder_as", "enc_mdeberta_v3_ft", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="22_enc_afroxlmr_large",
            cmd_args=["train_encoder.py", "--run_name", "enc_afroxlmr_large_multitask", "--backbone", "Davlan/afro-xlmr-large", "--ft_strategy", "multitask_ft", "--loss_type", "ce", "--epochs", "5", "--batch_size", "64", "--lr", "2.2e-5", "--save_encoder_as", "enc_afroxlmr_large_ft", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="22b_enc_xlmr_base_ce_highstep",
            cmd_args=["train_encoder.py", "--run_name", "enc_xlmr_base_ce_highstep", "--backbone", "xlm-roberta-base", "--ft_strategy", "full_finetuning", "--loss_type", "ce", "--epochs", "5", "--batch_size", "64", "--lr", "3.0e-5", "--save_encoder_as", "enc_xlmr_base_ce_ft", "--device", "{DEVICE}"],
        ),

        # --- Wave 3: Encoder-Decoder Seq2Seq (mT5), State-Space Model (Mamba), and Decoder-Only LLM Steering 1/2/3 ---
        BenchmarkJob(
            name="23_seq2seq_mt5_base",
            cmd_args=["train_seq2seq_and_ssm.py", "--arch", "seq2seq", "--run_name", "seq2seq_mt5_base", "--backbone", "google/mt5-base", "--epochs", "5", "--batch_size", "64", "--lr", "1.5e-4", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="24_ssm_mamba_130m",
            cmd_args=["train_seq2seq_and_ssm.py", "--arch", "mamba", "--run_name", "ssm_mamba_130m", "--backbone", "state-spaces/mamba-130m-hf", "--epochs", "5", "--batch_size", "128", "--lr", "1.0e-4", "--device", "{DEVICE}"],
        ),
        BenchmarkJob(
            name="25_llm_steering_1_and_2_qwen25_3b",
            cmd_args=["llm_steering.py", "--mode", "steering_1_2", "--llm_id", "Qwen/Qwen2.5-3B-Instruct", "--batch_size", "32", "--device", "{DEVICE}"],
            depends_on=["11_enc_afroxlmr_base_full_ft"],
        ),
        BenchmarkJob(
            name="26_llm_steering_3_sft_dpo_qwen25_3b",
            cmd_args=["llm_steering.py", "--mode", "steering_3", "--llm_id", "Qwen/Qwen2.5-3B-Instruct", "--sft_samples", "80000", "--dpo_samples", "24000", "--batch_size", "32", "--device", "{DEVICE}"],
            depends_on=["25_llm_steering_1_and_2_qwen25_3b"],
        ),

        # --- Wave 4: All 4 Advanced Anti-Decoy Multimodal Fusion Architectures ---
        BenchmarkJob(
            name="27_mm_concat_afroxlmr_3vis",
            cmd_args=["train_multimodal.py", "--run_name", "mm_concat_cpt_afroxlmr_3vis", "--fusion_type", "mm_concat", "--text_backbone", "checkpoints/enc_cpt_stacked_ft", "--vis_backbones", "vit,siglip,dinov2", "--epochs", "4", "--batch_size", "128", "--text_lr", "1.5e-5", "--fusion_lr", "1.2e-4", "--device", "{DEVICE}"],
            depends_on=["20_enc_cpt_stacked_lapt_dapt_tapt_ft"],
        ),
        BenchmarkJob(
            name="28_mm_gmu_afroxlmr_large_3vis",
            cmd_args=["train_multimodal.py", "--run_name", "mm_gmu_afroxlmr_large_3vis", "--fusion_type", "mm_gmu", "--text_backbone", "checkpoints/enc_afroxlmr_large_ft", "--vis_backbones", "vit,siglip,dinov2", "--epochs", "4", "--batch_size", "64", "--text_lr", "1.2e-5", "--fusion_lr", "1.0e-4", "--device", "{DEVICE}"],
            depends_on=["22_enc_afroxlmr_large"],
        ),
        BenchmarkJob(
            name="29_mm_cross_attn_mdeberta_siglip_patches",
            cmd_args=["train_multimodal.py", "--run_name", "mm_cross_attn_mdeberta_3vis_patches", "--fusion_type", "mm_cross_attn", "--text_backbone", "checkpoints/enc_mdeberta_v3_ft", "--vis_backbones", "vit,siglip,dinov2", "--patch_backbone", "siglip", "--epochs", "4", "--batch_size", "96", "--text_lr", "1.5e-5", "--fusion_lr", "1.2e-4", "--device", "{DEVICE}"],
            depends_on=["21_enc_mdeberta_v3_base"],
        ),
        BenchmarkJob(
            name="30_mm_film_afroxlmr_large_3vis",
            cmd_args=["train_multimodal.py", "--run_name", "mm_film_afroxlmr_large_3vis", "--fusion_type", "mm_film", "--text_backbone", "checkpoints/enc_afroxlmr_large_ft", "--vis_backbones", "vit,siglip,dinov2", "--epochs", "4", "--batch_size", "64", "--text_lr", "1.2e-5", "--fusion_lr", "1.0e-4", "--device", "{DEVICE}"],
            depends_on=["22_enc_afroxlmr_large"],
        ),
        BenchmarkJob(
            name="31_mm_cross_attn_cpt_afroxlmr_patches",
            cmd_args=["train_multimodal.py", "--run_name", "mm_cross_attn_cpt_afroxlmr_patches", "--fusion_type", "mm_cross_attn", "--text_backbone", "checkpoints/enc_cpt_stacked_ft", "--vis_backbones", "vit,siglip,dinov2", "--patch_backbone", "siglip", "--epochs", "4", "--batch_size", "128", "--text_lr", "1.5e-5", "--fusion_lr", "1.2e-4", "--device", "{DEVICE}"],
            depends_on=["20_enc_cpt_stacked_lapt_dapt_tapt_ft"],
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default=None, help="Comma-separated GPU IDs, e.g. 0,1,2,3")
    parser.add_argument("--only", default=None, help="Substring filter on job names")
    args = parser.parse_args()

    if args.gpus:
        gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    else:
        n_g = torch.cuda.device_count()
        gpu_ids = list(range(n_g)) if n_g > 0 else [0]

    print(f"=== ST1 Parallel Multi-GPU Scheduler starting on GPUs: {gpu_ids} ===", flush=True)
    jobs = build_full_benchmark_jobs()
    if args.only:
        filters = [f.strip() for f in args.only.split(",")]
        jobs = [j for j in jobs if any(f in j.name for f in filters)]
        active_names = {j.name for j in jobs}
        for j in jobs:
            j.depends_on = [d for d in j.depends_on if d in active_names]

    t0 = time.time()
    rcs = execute_dag_on_gpus(jobs, gpu_ids=gpu_ids)
    failed = {k: v for k, v in rcs.items() if v != 0}
    print(f"\n=== Scheduler finished {len(rcs)} jobs in {(time.time()-t0)/60.0:.1f} min | Failed: {len(failed)} ===", flush=True)
    if failed:
        print("Failed jobs:", failed, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
