#!/usr/bin/env python3
"""Modal L4 orchestration for Spark-X2.6-1.7B deep pruning, recovery, GGUF export, and fast eval.

Reuses cached /vol/work/base_hf, /vol/work/llama.cpp, /vol/work/repo, and /vol/work/pyvenv on
volume `spark-loop-a`. Builds and caches CUDA llama-server (SM 89 for L4) on /vol/work/llama.cpp/build-cuda
so base vs pruned benchmarking uses fast GGUF inference instead of slow PyTorch eager hf_server.py.

Cost / Timeout Guard (Modal L4 = $0.80/hr = $0.000222/s):
- Hard timeout: 2400s (40 min) -> hard ceiling $0.53 (well under $5.00 cap).
- Typical cold run (with one-time CUDA llama-server build + base GGUF export): ~12-16 min (~$0.16-$0.22).
- Typical warm run (cached CUDA llama-server + base GGUF): ~5-8 min (~$0.07-$0.11).

Example launch (GPU Owner only):
    modal run scripts/pruning/modal_prune.py --target-intermediate-size 4608 --drop-swa-layers 0 --method wanda
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import modal

# Cost constants for reporting & budget guardrails
MODAL_L4_USD_PER_HOUR = 0.80
HARD_TIMEOUT_SECONDS = 2400  # 40 min -> max $0.53/run (well under $5 cap)

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_ROOT = Path("/var/tmp/spark-rl-iteration1")

app = modal.App("spark-deep-pruning")
vol = modal.Volume.from_name("spark-loop-a", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install(
        "git",
        "curl",
        "ca-certificates",
        "build-essential",
        "cmake",
        "ninja-build",
        "ripgrep",
        "xz-utils",
        "pkg-config",
        "libcurl4-openssl-dev",
    )
    .run_commands("curl -fsSL https://deb.nodesource.com/setup_24.x | bash - && apt-get install -y nodejs")
    .pip_install(
        "torch==2.7.1",
        "transformers==4.57.1",
        "trl==0.21.0",
        "peft==0.22.0",
        "accelerate==1.10.1",
        "bitsandbytes",
        "datasets",
        "huggingface_hub",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "openpyxl",
        "python-docx",
        "python-pptx",
        "pypdf",
        "reportlab",
        "pillow",
        "requests",
    )
    .add_local_dir(str(SCRIPT_DIR), "/pilot/pruning", ignore=["__pycache__", "*.pyc", ".pytest_cache"])
    .add_local_dir(str(PILOT_ROOT / "loop_a"), "/pilot/loop_a", ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(PILOT_ROOT / "pilot"), "/pilot/pilot", ignore=["__pycache__", "*.pyc"])
)


def _sh(cmd: str, cwd: Path | str | None = None, timeout: int | None = None, check: bool = True) -> str:
    print("+", cmd, flush=True)
    proc = subprocess.run(
        cmd,
        shell=True,
        cwd=str(cwd) if cwd is not None else None,
        timeout=timeout,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if proc.stdout:
        print(proc.stdout[-10000:], flush=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {cmd}")
    return proc.stdout or ""


def _ensure_cached_assets(work: Path) -> tuple[Path, Path, Path, Path]:
    """Ensure base_hf, XHToken/llama.cpp, llama-quantize, and CUDA llama-server exist on /vol/work."""
    base_hf = work / "base_hf"
    if not (base_hf / "config.json").exists():
        from huggingface_hub import snapshot_download

        snapshot_download("XHToken/Spark-X2.6-1.7B", local_dir=str(base_hf), local_dir_use_symlinks=False)

    llama_dir = work / "llama.cpp"
    if not (llama_dir / "convert_hf_to_gguf.py").exists():
        _sh(f"git clone --depth 1 https://github.com/XHToken/llama.cpp.git {llama_dir}", timeout=240)

    # Reuse existing CPU llama-quantize or build CUDA build (both server & quantize) once on /vol.
    cuda_build = llama_dir / "build-cuda"
    llama_server_bin = cuda_build / "bin/llama-server"
    llama_quantize_bin = llama_dir / "build/bin/llama-quantize"
    if not llama_quantize_bin.exists():
        llama_quantize_bin = cuda_build / "bin/llama-quantize"

    if not llama_server_bin.exists() or not llama_quantize_bin.exists():
        _sh(
            "cmake -B build-cuda -G Ninja "
            "-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 "
            "-DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF "
            "-DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_COMMON=ON "
            "-DBUILD_SHARED_LIBS=OFF",
            cwd=llama_dir,
            timeout=240,
        )
        targets = "llama-server llama-quantize" if not llama_quantize_bin.exists() else "llama-server"
        _sh(f"cmake --build build-cuda --target {targets} -j $(nproc)", cwd=llama_dir, timeout=600)
        if not llama_quantize_bin.exists():
            llama_quantize_bin = cuda_build / "bin/llama-quantize"

    return base_hf, llama_dir, llama_quantize_bin, llama_server_bin


def _ensure_harness_env(work: Path) -> dict[str, str]:
    """Reuse cached SparkACEHarness repo + pyvenv on /vol/work for harness eval."""
    repo = work / "repo"
    if not repo.exists():
        _sh(
            f"git clone --depth 1 --branch feat/m5-optimize-s1plus "
            f"https://github.com/TeddyJubu/spark-ace-harness.git {repo}",
            timeout=300,
        )
        _sh("git checkout f8cf6179e9d8590ce15bec7350d3601dc1ffcd0a", cwd=repo, timeout=60)
    _sh("npm install -g pnpm@11.5.2", timeout=180)
    if not (repo / "node_modules").exists():
        _sh("pnpm install --frozen-lockfile", cwd=repo, timeout=420)

    uvdir = repo / "resources/bin/linux-x64"
    uvdir.mkdir(parents=True, exist_ok=True)
    if not (uvdir / "uv").exists():
        shutil.copy("/bin/true", uvdir / "uv")
        os.chmod(uvdir / "uv", 0o755)

    venv = work / "pyvenv"
    if not (venv / "bin/python").exists():
        _sh(f"python3 -m venv {venv}", timeout=60)
        _sh(f"{venv}/bin/pip install -q openpyxl pillow pypdf python-docx python-pptx reportlab", timeout=180)
    lock_file = repo / "resources/python/requirements.lock"
    if lock_file.exists():
        lock_sha = hashlib.sha256(lock_file.read_bytes()).hexdigest()
        (venv / ".sparkaceharness-lock.json").write_text(json.dumps({"sha256": lock_sha}))

    _sh("cp /pilot/pilot/bridge_custom.mjs /pilot/bridge_custom.mjs && chmod 755 /pilot /pilot/bridge_custom.mjs", check=False)
    for priv in ("/pilot/loop_a/tasks", "/pilot/expert", "/pilot/pilot/expert", "/vol/pruning"):
        if Path(priv).exists():
            _sh(f"chmod -R go-rwx {priv}", check=False)

    env = os.environ.copy()
    env.update(
        {
            "SPARK_ENTRY": str(repo / "packages/core/src/engine/engine.js"),
            "SPARK_RESOURCES": str(repo / "resources"),
            "SPARK_PYTHON": str(venv),
            "SPARK_BASE_URL": "http://127.0.0.1:18080/v1",
        }
    )
    return env


@app.function(image=image, gpu="L4", timeout=HARD_TIMEOUT_SECONDS, volumes={"/vol": vol})
def run_deep_pruning(
    target_intermediate_size: int = 4608,
    drop_swa_layers: int = 0,
    method: str = "wanda",
    epochs: float = 3.0,
    lr: float = 1.5e-4,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.10,
    use_qlora: bool = False,
    eval_limit: int = 8,
    skip_harness_eval: bool = False,
    run_name: str = "",
) -> dict:
    sys.path.insert(0, "/pilot/pruning")
    from prune_spark import run_pruning_pipeline
    from recover_and_export import (
        benchmark_gguf_models,
        evaluate_val_nll_comparison,
        export_gguf,
        recover_lora,
    )

    t_start = time.monotonic()
    tag = run_name or f"ffn{target_intermediate_size}_drop{drop_swa_layers}_{method}"
    work = Path("/vol/work")
    work.mkdir(parents=True, exist_ok=True)
    run_dir = Path("/vol/pruning") / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    train_sft = Path("/pilot/pilot/expert/train_sft.jsonl")
    val_sft = Path("/pilot/pilot/expert/val_sft.jsonl")
    report: dict = {"run_name": tag, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    try:
        base_hf, llama_dir, quant_bin, server_bin = _ensure_cached_assets(work)
        vol.commit()

        # 1. Calibrate & structurally prune base_hf -> pruned_hf
        pruned_hf = run_dir / "pruned_hf"
        report["pruning"] = run_pruning_pipeline(
            base_model_dir=base_hf,
            calibration_data=train_sft,
            output_dir=pruned_hf,
            target_intermediate_size=target_intermediate_size,
            drop_swa_layers=drop_swa_layers,
            method=method,
            max_seq_len=8192,
            max_samples=64,
        )
        vol.commit()

        # 2. Recovery LoRA/QLoRA on 64 synthetic trajectories with best-val-NLL checkpoint selection + merge
        adapter_dir = run_dir / "adapter"
        merged_hf = run_dir / "merged_hf"
        report["recovery"] = recover_lora(
            pruned_dir=pruned_hf,
            train_data=train_sft,
            val_data=val_sft,
            adapter_dir=adapter_dir,
            merged_dir=merged_hf,
            epochs=epochs,
            lr=lr,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            use_qlora=use_qlora,
        )
        vol.commit()

        # 3. Export pruned-Q4_K_M.gguf (enforcing < 1,107,458,944 bytes size gate) + cached base-Q4_K_M.gguf
        pruned_gguf = run_dir / "pruned-Q4_K_M.gguf"
        report["pruned_gguf"] = export_gguf(
            hf_dir=merged_hf,
            llama_dir=llama_dir,
            gguf_out=pruned_gguf,
            quant_type="Q4_K_M",
            llama_quantize_bin=quant_bin,
            enforce_size_gate=True,
        )

        base_gguf = work / "base-Q4_K_M.gguf"
        if not base_gguf.exists():
            report["base_gguf"] = export_gguf(
                hf_dir=base_hf,
                llama_dir=llama_dir,
                gguf_out=base_gguf,
                quant_type="Q4_K_M",
                llama_quantize_bin=quant_bin,
                enforce_size_gate=False,
            )
        else:
            report["base_gguf"] = {
                "gguf_path": str(base_gguf),
                "gguf_bytes": base_gguf.stat().st_size,
                "cached": True,
            }
        vol.commit()

        # 4. Held-out 16-task val NLL comparison (base vs pruned_pre_recovery vs pruned_recovered)
        report["val_nll"] = evaluate_val_nll_comparison(
            base_hf=base_hf,
            val_data=val_sft,
            out_json=run_dir / "val_nll.json",
            pruned_hf=pruned_hf,
            merged_hf=merged_hf,
        )
        vol.commit()

        # 5. Fast CUDA llama-server benchmark (speed probe + SparkACEHarness val suite)
        eval_env = None
        eval_script = None
        if not skip_harness_eval and Path("/pilot/pilot/eval_val.py").is_file():
            eval_env = _ensure_harness_env(work)
            eval_script = Path("/pilot/pilot/eval_val.py")

        report["gguf_benchmark"] = benchmark_gguf_models(
            llama_server_bin=server_bin,
            base_gguf=base_gguf,
            pruned_gguf=pruned_gguf,
            out_dir=run_dir / "bench",
            eval_script=eval_script,
            eval_env=eval_env,
            eval_limit=eval_limit,
            eval_reps=1,
            eval_timeout=120,
        )

        elapsed = round(time.monotonic() - t_start, 2)
        report["elapsed_seconds"] = elapsed
        report["estimated_usd"] = round(elapsed * MODAL_L4_USD_PER_HOUR / 3600.0, 4)
        report["status"] = "succeeded"
        (run_dir / "PRUNING_REPORT.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        vol.commit()
        print(
            f"DONE tag={tag} gguf_bytes={report['pruned_gguf']['gguf_bytes']} "
            f"val_nll_delta={report['val_nll'].get('delta_vs_base')} "
            f"elapsed={elapsed}s est_usd=${report['estimated_usd']}",
            flush=True,
        )
        return report
    except Exception as exc:
        elapsed = round(time.monotonic() - t_start, 2)
        report["status"] = "failed"
        report["elapsed_seconds"] = elapsed
        report["estimated_usd"] = round(elapsed * MODAL_L4_USD_PER_HOUR / 3600.0, 4)
        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()
        (run_dir / "PRUNING_REPORT.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        vol.commit()
        raise


@app.local_entrypoint()
def main(
    target_intermediate_size: int = 4608,
    drop_swa_layers: int = 0,
    method: str = "wanda",
    epochs: float = 3.0,
    lr: float = 1.5e-4,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.10,
    use_qlora: bool = False,
    eval_limit: int = 8,
    skip_harness_eval: bool = False,
    run_name: str = "",
):
    res = run_deep_pruning.remote(
        target_intermediate_size=target_intermediate_size,
        drop_swa_layers=drop_swa_layers,
        method=method,
        epochs=epochs,
        lr=lr,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        use_qlora=use_qlora,
        eval_limit=eval_limit,
        skip_harness_eval=skip_harness_eval,
        run_name=run_name,
    )
    print(json.dumps({k: v for k, v in res.items() if k not in ("gguf_benchmark", "val_nll")}, indent=2))
