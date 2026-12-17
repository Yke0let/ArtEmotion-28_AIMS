"""Master End-to-End 4-GPU Orchestrator for Phase 2 Dedicated African-11 Experiment (`run_all_african11.py`).

Executes all stages autonomously and idempotently across all 4× NVIDIA L40S GPUs:
- Stage 0 : `precompute_large_vision.py` (SigLIP-Large-384, DINOv2-Large, ViT-Large-224 + 32D HSV/CIELAB)
- Stage 1 : `run_cpt_large.py` (12-Epoch Stacked LAPT+DAPT+TAPT on `Davlan/afro-xlmr-large` via 4-GPU DDP)
- Stage 2 & 3 (Unified 4-GPU Dynamic DAG Scheduler with zero GPU idle bubbles):
  * Text-Only Champions 1..6 (`txt_1`, `txt_2`, `txt_3`, `txt_4` [4 regional specialists + merge], `txt_5` [AfriBERTa-Large + mDeBERTa-v3 + merge], `txt_6` [Multi-scale Dense kNN])
  * Multimodal Champions 1..5 (`mm_1` Cross-Attn, `mm_2` GMU, `mm_3` FiLM, `mm_4` Hybrid CrossAttn+FiLM+GMU, `mm_5` [4 regional multimodal specialists + merge])
- Stage 4 : `ensemble_african11.py` (Global / Regional / Per-Language Dirichlet-L2 Ensembling + OOF Calibration + Codabench & African-11 Submissions)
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

import torch

from config import AFRICAN_EXP_DIR, CHECKPOINTS_DIR, LOGS_DIR, PYTHON_BIN


@dataclass
class AfricanJob:
    name: str
    cmd_args: list[str]
    needs_gpu: bool = True
    depends_on: list[str] = field(default_factory=list)


def run_single_job(job: AfricanJob, gpu_id: int | None) -> tuple[str, int, float]:
    t0 = time.time()
    log_path = LOGS_DIR / f"{job.name}.log"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    cmd = [PYTHON_BIN] + [
        (arg.replace("{DEVICE}", f"cuda:{gpu_id}") if gpu_id is not None else arg)
        for arg in job.cmd_args
    ]
    dev_str = f"cuda:{gpu_id}" if gpu_id is not None else "CPU"
    print(f"[LAUNCH] {job.name} on {dev_str} -> {log_path.name}", flush=True)

    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(AFRICAN_EXP_DIR), env=env, stdout=lf, stderr=subprocess.STDOUT)
        rc = proc.wait()

    dur = time.time() - t0
    st = "OK" if rc == 0 else f"FAILED(rc={rc})"
    print(f"[FINISH] {job.name} on {dev_str} | {st} in {dur:.1f}s ({dur/60:.1f}m)", flush=True)
    return job.name, rc, dur


def execute_dag_on_gpus(jobs: list[AfricanJob], gpu_ids: list[int]) -> dict[str, int]:
    completed: set[str] = set()
    failed: set[str] = set()
    running: set[str] = set()
    rcs: dict[str, int] = {}

    free_gpus: queue.Queue[int] = queue.Queue()
    for g in gpu_ids:
        free_gpus.put(g)

    lock = threading.Lock()
    done_ev = threading.Event()

    def _worker(j: AfricanJob, gid: int | None) -> None:
        _, rc, _ = run_single_job(j, gid)
        with lock:
            running.remove(j.name)
            rcs[j.name] = rc
            if rc == 0:
                completed.add(j.name)
            else:
                failed.add(j.name)
            if gid is not None:
                free_gpus.put(gid)
            done_ev.set()

    pending = list(jobs)
    threads: list[threading.Thread] = []

    while pending or running:
        launched = False
        with lock:
            next_pending: list[AfricanJob] = []
            for j in pending:
                if any(d in failed for d in j.depends_on):
                    print(f"[SKIP] {j.name} skipped due to failed dependency: {j.depends_on}", flush=True)
                    failed.add(j.name)
                    rcs[j.name] = -1
                    continue
                if all(d in completed for d in j.depends_on):
                    if not j.needs_gpu:
                        running.add(j.name)
                        t = threading.Thread(target=_worker, args=(j, None), daemon=True)
                        t.start()
                        threads.append(t)
                        launched = True
                    elif not free_gpus.empty():
                        gid = free_gpus.get()
                        running.add(j.name)
                        t = threading.Thread(target=_worker, args=(j, gid), daemon=True)
                        t.start()
                        threads.append(t)
                        launched = True
                    else:
                        next_pending.append(j)
                else:
                    next_pending.append(j)
            pending = next_pending

        if not (pending or running):
            break
        if not launched:
            done_ev.wait(timeout=2.0)
            done_ev.clear()

    for t in threads:
        t.join()
    return rcs


def build_stage2_and_3_dag() -> list[AfricanJob]:
    return [
        # --- Étape 2: The 6 Champion African-11 Text-Only Models ---
        AfricanJob("10_txt1_afroxlmr_large_cpt_multitask", ["train_african_text.py", "--model_key", "txt_1", "--device", "{DEVICE}"]),
        AfricanJob("11_txt2_afroxlmr_large_cpt_full_ce", ["train_african_text.py", "--model_key", "txt_2", "--device", "{DEVICE}"]),
        AfricanJob("12_txt3_afroxlmr_large_cpt_cb_focal", ["train_african_text.py", "--model_key", "txt_3", "--device", "{DEVICE}"]),
        AfricanJob("13_txt5b_afriberta_large", ["train_african_text.py", "--model_key", "txt_5b", "--device", "{DEVICE}"]),
        AfricanJob("14_txt5a_mdeberta_v3_base", ["train_african_text.py", "--model_key", "txt_5a", "--device", "{DEVICE}"]),
        AfricanJob(
            "15_txt5_merge_diversity",
            ["train_african_text.py", "--model_key", "txt_5_merge"],
            needs_gpu=False,
            depends_on=["13_txt5b_afriberta_large", "14_txt5a_mdeberta_v3_base"],
        ),

        # Regional Text Specialists (North, West, East, South) + Dense kNN (depend on txt_1)
        AfricanJob("16_txt4_north_africa", ["train_african_text.py", "--model_key", "txt_4_region", "--region", "North Africa", "--device", "{DEVICE}"], depends_on=["10_txt1_afroxlmr_large_cpt_multitask"]),
        AfricanJob("17_txt4_west_africa", ["train_african_text.py", "--model_key", "txt_4_region", "--region", "West Africa", "--device", "{DEVICE}"], depends_on=["10_txt1_afroxlmr_large_cpt_multitask"]),
        AfricanJob("18_txt4_east_africa", ["train_african_text.py", "--model_key", "txt_4_region", "--region", "East Africa", "--device", "{DEVICE}"], depends_on=["10_txt1_afroxlmr_large_cpt_multitask"]),
        AfricanJob("19_txt4_south_africa", ["train_african_text.py", "--model_key", "txt_4_region", "--region", "South Africa", "--device", "{DEVICE}"], depends_on=["10_txt1_afroxlmr_large_cpt_multitask"]),
        AfricanJob(
            "20_txt4_merge_regional",
            ["train_african_text.py", "--model_key", "txt_4_merge"],
            needs_gpu=False,
            depends_on=["16_txt4_north_africa", "17_txt4_west_africa", "18_txt4_east_africa", "19_txt4_south_africa"],
        ),
        AfricanJob("21_txt6_dense_knn", ["train_african_text.py", "--model_key", "txt_6", "--device", "{DEVICE}"], depends_on=["10_txt1_afroxlmr_large_cpt_multitask"]),

        # --- Étape 3: The 5 Champion African-11 Multimodal Models (Large Vision + Decoy-Aware + EMA) ---
        AfricanJob("30_mm1_cross_attn_large_cpt", ["train_african_multimodal.py", "--model_key", "mm_1", "--device", "{DEVICE}"]),
        AfricanJob("31_mm2_gmu_large_cpt", ["train_african_multimodal.py", "--model_key", "mm_2", "--device", "{DEVICE}"]),
        AfricanJob("32_mm3_film_large_cpt", ["train_african_multimodal.py", "--model_key", "mm_3", "--device", "{DEVICE}"]),
        AfricanJob("33_mm4_hybrid_cross_gmu_film", ["train_african_multimodal.py", "--model_key", "mm_4", "--device", "{DEVICE}"], depends_on=["11_txt2_afroxlmr_large_cpt_full_ce"]),

        # Regional Multimodal Specialists (North, West, East, South, 10 epochs warm-started from mm_4)
        AfricanJob("34_mm5_north_africa", ["train_african_multimodal.py", "--model_key", "mm_5_region", "--region", "North Africa", "--device", "{DEVICE}"], depends_on=["33_mm4_hybrid_cross_gmu_film"]),
        AfricanJob("35_mm5_west_africa", ["train_african_multimodal.py", "--model_key", "mm_5_region", "--region", "West Africa", "--device", "{DEVICE}"], depends_on=["33_mm4_hybrid_cross_gmu_film"]),
        AfricanJob("36_mm5_east_africa", ["train_african_multimodal.py", "--model_key", "mm_5_region", "--region", "East Africa", "--device", "{DEVICE}"], depends_on=["33_mm4_hybrid_cross_gmu_film"]),
        AfricanJob("37_mm5_south_africa", ["train_african_multimodal.py", "--model_key", "mm_5_region", "--region", "South Africa", "--device", "{DEVICE}"], depends_on=["33_mm4_hybrid_cross_gmu_film"]),
        AfricanJob(
            "38_mm5_merge_regional_mm",
            ["train_african_multimodal.py", "--model_key", "mm_5_merge"],
            needs_gpu=False,
            depends_on=["34_mm5_north_africa", "35_mm5_west_africa", "36_mm5_east_africa", "37_mm5_south_africa"],
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default=None, help="Comma-separated GPU IDs (default: all available, preferring 0,3,1,2)")
    parser.add_argument("--skip_stage01", action="store_true", help="Skip Stage 0 & 1 checks if already completed")
    args = parser.parse_args()

    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    if args.gpus:
        gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    else:
        # Put completely free 46GB GPUs (0, 3) first in queue, followed by (1, 2)
        gpu_ids = [0, 3, 1, 2] if n_gpus >= 4 else list(range(n_gpus))

    print(f"[AFRICAN-11 MASTER PIPELINE] Active GPUs: {gpu_ids}", flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    if not args.skip_stage01:
        # Stage 0: Large Vision Precomputation (idempotent)
        print("[Stage 0] Ensuring Large Vision & 32D Color caches exist...", flush=True)
        subprocess.run([PYTHON_BIN, "precompute_large_vision.py"], cwd=str(AFRICAN_EXP_DIR), env=env, check=True)

        # Stage 1: 12-Epoch Stacked LAPT+DAPT+TAPT on AfroXLMR-Large via 4-GPU DDP (idempotent)
        cpt_dir = CHECKPOINTS_DIR / "afroxlmr_large_cpt_african11"
        if not (cpt_dir / "config.json").is_file():
            print("[Stage 1] Running 12-Epoch Stacked LAPT+DAPT+TAPT on Davlan/afro-xlmr-large across 4 GPUs...", flush=True)
            subprocess.run(
                [
                    PYTHON_BIN, "-m", "torch.distributed.run",
                    f"--nproc_per_node={len(gpu_ids)}", "--master_port=29561",
                    "run_cpt_large.py", "--epochs", "12", "--epoch_size", "72000",
                    "--micro_batch_size", "32", "--grad_accum", "2", "--lr", "2.5e-5",
                ],
                cwd=str(AFRICAN_EXP_DIR),
                env=env,
                check=True,
            )

    # Stage 2 & 3: Unified 4-GPU DAG across all 6 Text-Only Champions + 5 Multimodal Champions
    jobs = build_stage2_and_3_dag()
    rcs = execute_dag_on_gpus(jobs, gpu_ids)
    n_fail = sum(1 for v in rcs.values() if v != 0)
    if n_fail > 0:
        print(f"[ERROR] {n_fail} job(s) failed in Stage 2/3: { {k: v for k, v in rcs.items() if v != 0} }", flush=True)
        return 1

    # Stage 4: Hierarchical African-11 Ensembling, Calibration, Leaderboard & Codabench Packaging
    print("[Stage 4] Running Dedicated African-11 Hierarchical Ensembling & Submission Packaging...", flush=True)
    subprocess.run([PYTHON_BIN, "ensemble_african11.py"], cwd=str(AFRICAN_EXP_DIR), env=env, check=True)

    print(f"\n[AFRICAN-11 MASTER PIPELINE COMPLETE] Total elapsed: {(time.time() - t0)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
