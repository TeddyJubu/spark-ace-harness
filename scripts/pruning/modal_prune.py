#!/usr/bin/env python3
"""Modal orchestration for Spark-X2.6-1.7B deep pruning, recovery, GGUF export, and fast eval.

Architecture (two-stage so CUDA compilation NEVER burns L4 GPU time):
1. `build_cuda_llama_server` (CPU-only: cpu=16, memory=32768, timeout=1800, NO gpu):
   - Fast no-op if `/vol/work/llama.cpp/build-cuda/bin/{llama-server,llama-quantize}` already exist.
   - Reuses partial `/vol/work/llama.cpp/build-cuda` ninja cache if valid (clean fallback otherwise).
   - Builds SM-89 CUDA `llama-server` + `llama-quantize` at `-j 16` linking against CUDA stubs at
     link time only (`-DCMAKE_SKIP_BUILD_RPATH=ON` + `-Wl,-rpath-link,...` — zero stub RPATH).
   - Verifies ELF headers (`readelf -d` / `ldd`) contain no stub runtime paths and calls `vol.commit()`.
2. `run_deep_pruning` (L4 GPU: gpu="L4", cpu=8, memory=32768, timeout=2400):
   - Calls `vol.reload()` at startup to see the committed CUDA binaries immediately.
   - Refuses to compile on L4; verifies `ldd` resolves the real NVIDIA driver `libcuda.so.1`.
   - Runs Wanda/Activation/Taylor pruning -> BF16 LoRA/QLoRA recovery -> Q4_K_M GGUF export
     (size gate < 1,107,458,944 bytes) -> 16-task val NLL -> fast CUDA `llama-server` eval.

Example launch (GPU Owner only):
    modal run scripts/pruning/modal_prune.py --target-intermediate-size 4608 --drop-swa-layers 0 --method wanda --epochs 3.0
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import modal

# Resource & cost constants for reporting and budget guardrails
BUILD_CPU_COUNT = 16
BUILD_MEMORY_MIB = 32768
BUILD_TIMEOUT_SECONDS = 1800

L4_CPU_COUNT = 8
L4_MEMORY_MIB = 32768
HARD_TIMEOUT_SECONDS = 2400  # 40 min hard ceiling

MODAL_L4_USD_PER_HOUR = 0.80
MODAL_CPU_USD_PER_CORE_HOUR = 0.0472
MODAL_MEM_USD_PER_GIB_HOUR = 0.0080

CUDA_STUBS_DIR = "/usr/local/cuda/lib64/stubs"
CUDA_LIB_DIR = "/usr/local/cuda/lib64"
CUDA_DRIVER_STUB = f"{CUDA_STUBS_DIR}/libcuda.so"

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


DEFAULT_LOG_TAIL_CHARS = 40000


def _sh(
    cmd: str,
    cwd: Path | str | None = None,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
    check: bool = True,
    max_output_chars: int = DEFAULT_LOG_TAIL_CHARS,
) -> str:
    print("+", cmd, flush=True)
    proc = subprocess.run(
        cmd,
        shell=True,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        timeout=timeout,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    out = proc.stdout or ""
    if out:
        print(out[-max_output_chars:], flush=True)
    if check and proc.returncode != 0:
        tail = out[-max_output_chars:]
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {cmd}\n--- output tail ---\n{tail}")
    return out


def _clean_stale_ui_assets(cuda_build: Path) -> list[str]:
    """Remove stale prebuilt UI assets inside build-cuda/tools/ui without touching CUDA objects."""
    removed: list[str] = []
    ui_dir = cuda_build / "tools/ui"
    dist_dir = ui_dir / "dist"
    if dist_dir.exists():
        shutil.rmtree(dist_dir)
        removed.append(str(dist_dir))
    for stamp_name in (".ui-stamp", ".ui-embed.sha256"):
        stamp_path = ui_dir / stamp_name
        if stamp_path.exists():
            stamp_path.unlink()
            removed.append(str(stamp_path))
    if removed:
        print(f"Cleaned stale UI assets (preserving build-cuda objects): {removed}", flush=True)
    return removed


def _build_cmake_configure_cmd(stub_link_dir: str) -> str:
    """Build CMake configure flags for GPU-less CUDA SM-89 build with zero stub RPATH and no UI."""
    # -DCMAKE_SKIP_BUILD_RPATH=ON stops CMake from embedding /usr/local/cuda/lib64/stubs into DT_RUNPATH.
    # -L and -Wl,-rpath-link are link-time only (never written to ELF RPATH/RUNPATH), while
    # -Wl,-rpath,/usr/local/cuda/lib64 points only at the real CUDA runtime libraries.
    link_flags = (
        f"-L{stub_link_dir} "
        f"-Wl,-rpath,{CUDA_LIB_DIR} "
        f"-Wl,-rpath-link,{stub_link_dir} "
        f"-Wl,-rpath-link,{CUDA_STUBS_DIR}"
    )
    return (
        "cmake -B build-cuda -G Ninja "
        "-DGGML_CUDA=ON "
        "-DCMAKE_CUDA_ARCHITECTURES=89 "
        f"-DCUDA_cuda_driver_LIBRARY={CUDA_DRIVER_STUB} "
        "-DCMAKE_SKIP_BUILD_RPATH=ON "
        "-DCMAKE_BUILD_WITH_INSTALL_RPATH=OFF "
        f'-DCMAKE_EXE_LINKER_FLAGS="{link_flags}" '
        f'-DCMAKE_SHARED_LINKER_FLAGS="{link_flags}" '
        "-DLLAMA_CURL=OFF "
        "-DLLAMA_BUILD_TESTS=OFF "
        "-DLLAMA_BUILD_EXAMPLES=OFF "
        "-DLLAMA_BUILD_SERVER=ON "
        "-DLLAMA_BUILD_TOOLS=ON "
        "-DLLAMA_BUILD_COMMON=ON "
        "-DLLAMA_BUILD_UI=OFF "
        "-DLLAMA_USE_PREBUILT_UI=OFF "
        "-DBUILD_SHARED_LIBS=OFF"
    )


def _verify_no_stub_rpath(binary: Path) -> dict[str, str]:
    """Verify binary exists, is executable, and has NO runtime RPATH/RUNPATH or ldd hit on CUDA stubs."""
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError(f"Expected executable binary not found: {binary}")

    readelf_out = _sh(f"readelf -d {binary}", timeout=30)
    rpath_lines = [
        line.strip()
        for line in readelf_out.splitlines()
        if "RPATH" in line or "RUNPATH" in line
    ]
    for line in rpath_lines:
        low = line.lower()
        if "stubs" in low or "cuda-link-stubs" in low:
            raise RuntimeError(f"Binary {binary} has forbidden stub RPATH/RUNPATH: {line}")

    ldd_out = _sh(f"ldd {binary}", timeout=30, check=False)
    for line in ldd_out.splitlines():
        low = line.lower()
        if "stubs" in low or "cuda-link-stubs" in low:
            raise RuntimeError(f"Binary {binary} resolves a library inside CUDA stubs: {line}")

    return {"binary": str(binary), "rpath": "; ".join(rpath_lines), "ldd_clean": "true"}


def _verify_l4_cuda_driver_linkage(binary: Path) -> None:
    """On an L4 GPU container, confirm llama-server links to real NVIDIA driver libcuda.so.1 (not stubs)."""
    ldd_out = _sh(f"ldd {binary}", timeout=30, check=False)
    for line in ldd_out.splitlines():
        low = line.lower()
        if "stubs" in low or "cuda-link-stubs" in low:
            raise RuntimeError(f"On L4, {binary} resolved CUDA stubs instead of real driver: {line}")
        if "libcuda.so" in low and "not found" in low:
            raise RuntimeError(f"On L4, {binary} could not find real NVIDIA driver libcuda.so: {line}")


@app.function(
    image=image,
    cpu=BUILD_CPU_COUNT,
    memory=BUILD_MEMORY_MIB,
    timeout=BUILD_TIMEOUT_SECONDS,
    volumes={"/vol": vol},
)
def build_cuda_llama_server(force_rebuild: bool = False) -> dict:
    """CPU-only builder for SM-89 CUDA llama-server & llama-quantize (zero L4 GPU spend)."""
    t0 = time.monotonic()
    vol.reload()

    work = Path("/vol/work")
    work.mkdir(parents=True, exist_ok=True)
    llama_dir = work / "llama.cpp"
    if not (llama_dir / "convert_hf_to_gguf.py").exists():
        _sh(f"git clone --depth 1 https://github.com/XHToken/llama.cpp.git {llama_dir}", timeout=240)

    cuda_build = llama_dir / "build-cuda"
    llama_server_bin = cuda_build / "bin/llama-server"
    llama_quantize_bin = cuda_build / "bin/llama-quantize"

    if not force_rebuild and llama_server_bin.is_file() and llama_quantize_bin.is_file():
        checks = {
            "llama_server": _verify_no_stub_rpath(llama_server_bin),
            "llama_quantize": _verify_no_stub_rpath(llama_quantize_bin),
        }
        elapsed = round(time.monotonic() - t0, 2)
        print(f"Cached CUDA binaries verified in {elapsed}s (skipping build)", flush=True)
        return {
            "status": "cached",
            "llama_server_bin": str(llama_server_bin),
            "llama_quantize_bin": str(llama_quantize_bin),
            "checks": checks,
            "elapsed_seconds": elapsed,
        }

    if force_rebuild and cuda_build.exists():
        shutil.rmtree(cuda_build, ignore_errors=True)
    else:
        # Remove stale prebuilt UI assets without touching libggml-cuda.a or CUDA objects.
        _clean_stale_ui_assets(cuda_build)

    # Cap ninja jobs to BUILD_CPU_COUNT so nvcc (1-1.5 GiB/job) stays well within 32 GiB RAM.
    jobs = min(BUILD_CPU_COUNT, os.cpu_count() or BUILD_CPU_COUNT)
    stub_link_dir = Path(tempfile.mkdtemp(prefix="cuda-link-stubs-"))
    try:
        os.symlink(CUDA_DRIVER_STUB, stub_link_dir / "libcuda.so")
        os.symlink(CUDA_DRIVER_STUB, stub_link_dir / "libcuda.so.1")

        build_env = os.environ.copy()
        prev_lib_path = build_env.get("LIBRARY_PATH", "")
        build_env["LIBRARY_PATH"] = f"{stub_link_dir}:{CUDA_STUBS_DIR}" + (f":{prev_lib_path}" if prev_lib_path else "")

        cfg_cmd = _build_cmake_configure_cmd(str(stub_link_dir))
        build_cmd = f"cmake --build build-cuda --target llama-server llama-quantize -j {jobs}"

        reused_cache = (cuda_build / "build.ninja").is_file()
        try:
            # Re-run CMake configure on existing build-cuda to update LLAMA_USE_PREBUILT_UI=OFF
            # and stub link flags without invalidating compiled libggml-cuda.a / .cu.o files.
            _sh(cfg_cmd, cwd=llama_dir, env=build_env, timeout=240)
        except Exception as cfg_exc:
            if not reused_cache:
                raise
            print(f"Incremental cmake configure failed ({cfg_exc!r}); wiping build-cuda for clean configure", flush=True)
            shutil.rmtree(cuda_build, ignore_errors=True)
            reused_cache = False
            _sh(cfg_cmd, cwd=llama_dir, env=build_env, timeout=240)

        _sh(build_cmd, cwd=llama_dir, env=build_env, timeout=1500)
    finally:
        shutil.rmtree(stub_link_dir, ignore_errors=True)

    checks = {
        "llama_server": _verify_no_stub_rpath(llama_server_bin),
        "llama_quantize": _verify_no_stub_rpath(llama_quantize_bin),
    }
    vol.commit()

    elapsed = round(time.monotonic() - t0, 2)
    est_usd = round(
        elapsed * (BUILD_CPU_COUNT * MODAL_CPU_USD_PER_CORE_HOUR + (BUILD_MEMORY_MIB / 1024.0) * MODAL_MEM_USD_PER_GIB_HOUR) / 3600.0,
        4,
    )
    print(
        f"Built CUDA llama-server & llama-quantize in {elapsed}s "
        f"(jobs={jobs}, reused_cache={reused_cache}, est_cpu_usd=${est_usd})",
        flush=True,
    )
    return {
        "status": "built",
        "reused_cache": reused_cache,
        "jobs": jobs,
        "llama_server_bin": str(llama_server_bin),
        "llama_quantize_bin": str(llama_quantize_bin),
        "checks": checks,
        "elapsed_seconds": elapsed,
        "estimated_cpu_usd": est_usd,
    }


def _resolve_prebuilt_assets(work: Path) -> tuple[Path, Path, Path, Path]:
    """Resolve cached base_hf, llama.cpp source, and prebuilt CUDA binaries (never compiles on L4)."""
    base_hf = work / "base_hf"
    if not (base_hf / "config.json").exists():
        from huggingface_hub import snapshot_download

        snapshot_download("XHToken/Spark-X2.6-1.7B", local_dir=str(base_hf), local_dir_use_symlinks=False)

    llama_dir = work / "llama.cpp"
    if not (llama_dir / "convert_hf_to_gguf.py").exists():
        raise RuntimeError(
            f"Missing {llama_dir}/convert_hf_to_gguf.py on /vol; run build_cuda_llama_server first."
        )

    cuda_build = llama_dir / "build-cuda"
    llama_server_bin = cuda_build / "bin/llama-server"
    llama_quantize_bin = cuda_build / "bin/llama-quantize"
    if not llama_quantize_bin.is_file():
        fallback_quant = llama_dir / "build/bin/llama-quantize"
        if fallback_quant.is_file():
            llama_quantize_bin = fallback_quant

    if not llama_server_bin.is_file() or not llama_quantize_bin.is_file():
        raise RuntimeError(
            "Prebuilt CUDA llama-server/llama-quantize missing on /vol "
            f"(server={llama_server_bin.is_file()}, quantize={llama_quantize_bin.is_file()}). "
            "Refusing to compile on L4 GPU; run build_cuda_llama_server.remote() first."
        )

    _verify_l4_cuda_driver_linkage(llama_server_bin)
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
    for priv in ("/pilot/loop_a/tasks", "/pilot/pilot/expert", "/vol/pruning"):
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


@app.function(
    image=image,
    gpu="L4",
    cpu=L4_CPU_COUNT,
    memory=L4_MEMORY_MIB,
    timeout=HARD_TIMEOUT_SECONDS,
    volumes={"/vol": vol},
)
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
    vol.reload()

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
        base_hf, llama_dir, quant_bin, server_bin = _resolve_prebuilt_assets(work)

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
            f"elapsed={elapsed}s est_gpu_usd=${report['estimated_usd']}",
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
    force_rebuild: bool = False,
    run_name: str = "",
):
    build_res = build_cuda_llama_server.remote(force_rebuild=force_rebuild)
    print("BUILD_STAGE:", json.dumps(build_res, indent=2), flush=True)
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
