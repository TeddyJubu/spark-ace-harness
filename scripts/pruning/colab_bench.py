#!/usr/bin/env python3
"""Colab/CUDA benchmark runner for the 12-task Mac admin benchmark (240s harness limits).

Sets up a T4 CUDA llama-server (sm_75), Node harness repo + venv, optional base GGUF export,
then runs scripts/pruning/bench_mac_admin.py for each NAME=GGUF model on the same machine.

Example:
  python scripts/pruning/colab_bench.py run \
    --work-dir /content/work/mac-bench \
    --model base=/content/work/mac-bench/base-Q4_K_M.gguf \
    --model attempt10=/content/work/attempt10-Q4_K_M.gguf \
    --model attempt11=/content/work/attempt11-Q4_K_M.gguf \
    --download-base --build-server --setup-repo \
    --limit 12 --wall-ms 240000 --max-steps 35 --timeout 270

Notes:
  - Do not run base GGUF export (`llama-quantize`) concurrently with the CUDA `llama-server`
    build on 2-core Colab boxes; `colab_bench.py` runs them sequentially.
  - Pass `--llama-server /path/to/llama-server` to reuse a saved binary and skip rebuilding.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

UPSTREAM = "https://github.com/XHToken/spark-ace-harness.git"
SIBLING_SCRIPTS = (
    "__init__.py",
    "bench_mac_admin.py",
    "build_mac_admin_sft.py",
    "bench_bridge.mjs",
    "eval_suite.py",
    "prune_spark.py",
    "recover_and_export.py",
    "distill_data.py",
    "colab_runner.py",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], *, cwd: Path | None = None, timeout: int | None = None, check: bool = True, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    log("+ " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, timeout=timeout, text=True, env=env)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {cmd}")
    return proc


def ensure_node() -> None:
    if shutil.which("node"):
        return
    run(["bash", "-c", "curl -fsSL https://deb.nodesource.com/setup_24.x | bash - && apt-get install -y nodejs"], timeout=600)


BENCH_EXTRA_PACKAGES = (
    "openpyxl",
    "python-docx",
    "python-pptx",
    "pypdf",
    "reportlab",
    "pillow",
    "xlsxwriter",
    "typing-extensions",
    "lxml",
)


def _write_harness_lock_marker(venv: Path, repo_dir: Path) -> None:
    req_lock = repo_dir / "resources/python/requirements.lock"
    if req_lock.is_file():
        lock_sha = hashlib.sha256(req_lock.read_bytes()).hexdigest()
        marker = venv / ".sparkaceharness-lock.json"
        marker.write_text(json.dumps({"sha256": lock_sha}), encoding="utf-8")


def _ensure_linux_uv_placeholder(repo_dir: Path) -> None:
    """Ensure resources/bin/linux-<arch>/uv exists so SparkACEHarness.open() succeeds on Linux."""
    if sys.platform != "linux":
        return
    machine = os.uname().machine.lower()
    arch = "x64" if machine in ("x86_64", "amd64") else ("arm64" if machine in ("aarch64", "arm64") else machine)
    uv_path = repo_dir / "resources" / "bin" / f"linux-{arch}" / "uv"
    if uv_path.is_file():
        return
    uv_path.parent.mkdir(parents=True, exist_ok=True)
    src = shutil.which("uv") or "/bin/true"
    if Path(src).is_file():
        shutil.copy2(src, uv_path)
    else:
        uv_path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(uv_path, 0o755)


def ensure_bench_venv(venv: Path, repo_dir: Path, *, python_exe: str | None = None) -> Path:
    """Create and populate the benchmark venv without requiring ensurepip (safe on Colab Python 3.13)."""
    base_py = python_exe or sys.executable
    py = venv / "bin/python"
    ready_marker = venv / ".bench-venv-ready"
    if py.is_file() and ready_marker.is_file():
        _write_harness_lock_marker(venv, repo_dir)
        return venv

    # Remove any partial/broken venv (e.g. left behind by a failed ensurepip run).
    if venv.exists():
        shutil.rmtree(venv, ignore_errors=True)

    req = repo_dir / "resources/python/requirements.in"
    pkg_args: list[str] = []
    if req.is_file():
        pkg_args += ["-r", str(req)]
    pkg_args += list(BENCH_EXTRA_PACKAGES)

    installed = False
    # 1) stdlib `venv --without-pip` (never invokes ensurepip) + host `pip --python <venv/bin/python>`.
    venv_proc = run([base_py, "-m", "venv", "--without-pip", str(venv)], timeout=120, check=False)
    if venv_proc.returncode == 0 and py.is_file():
        pip_proc = run([base_py, "-m", "pip", "--python", str(py), "install", "-q", *pkg_args], timeout=600, check=False)
        if pip_proc.returncode == 0:
            installed = True
        else:
            uv_bin = shutil.which("uv")
            if uv_bin:
                uv_pip = run([uv_bin, "pip", "install", "--python", str(py), *pkg_args], timeout=600, check=False)
                if uv_pip.returncode == 0:
                    installed = True

    # 2) `uv venv` + `uv pip install` when stdlib venv is unavailable or host pip lacks --python.
    if not installed:
        uv_bin = shutil.which("uv")
        if uv_bin:
            shutil.rmtree(venv, ignore_errors=True)
            uv_venv = run([uv_bin, "venv", str(venv), "--python", base_py], timeout=120, check=False)
            if uv_venv.returncode == 0 and py.is_file():
                uv_pip = run([uv_bin, "pip", "install", "--python", str(py), *pkg_args], timeout=600, check=False)
                if uv_pip.returncode == 0:
                    installed = True

    # 3) `virtualenv` fallback (bundles pip wheel, never calls ensurepip).
    if not installed:
        shutil.rmtree(venv, ignore_errors=True)
        ve_bin = shutil.which("virtualenv")
        if ve_bin:
            run([ve_bin, "-p", base_py, str(venv)], timeout=180)
        else:
            check_ve = run([base_py, "-m", "virtualenv", "--version"], timeout=60, check=False)
            if check_ve.returncode != 0:
                run([base_py, "-m", "pip", "install", "-q", "virtualenv"], timeout=180)
            run([base_py, "-m", "virtualenv", "-p", base_py, str(venv)], timeout=180)
        run([str(py), "-m", "pip", "install", "-q", *pkg_args], timeout=600)

    if not py.is_file():
        raise FileNotFoundError(f"Benchmark venv python missing after setup: {py}")
    _write_harness_lock_marker(venv, repo_dir)
    ready_marker.write_text("ok\n", encoding="utf-8")
    return venv


def ensure_repo(repo_dir: Path, setup: bool) -> Path:
    if not (repo_dir / "packages/core/src/engine/engine.js").is_file():
        if not setup:
            raise FileNotFoundError(f"Harness repo missing at {repo_dir}; pass --setup-repo")
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--depth", "1", UPSTREAM, str(repo_dir)], timeout=300)
    target = repo_dir / "scripts" / "pruning"
    target.mkdir(parents=True, exist_ok=True)
    for name in SIBLING_SCRIPTS:
        src = SCRIPT_DIR / name
        dst = target / name
        if src.is_file() and src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
    if setup:
        ensure_node()
        if not (repo_dir / "node_modules").is_dir():
            if not shutil.which("pnpm"):
                run(["npm", "install", "-g", "pnpm"], timeout=300)
            run(["pnpm", "install", "--frozen-lockfile", "--reporter=append-only"], cwd=repo_dir, timeout=900)
        _ensure_linux_uv_placeholder(repo_dir)
    venv = repo_dir / ".bench-venv"
    py = venv / "bin/python"
    if setup:
        ensure_bench_venv(venv, repo_dir)
    if not py.is_file():
        raise FileNotFoundError(f"Benchmark venv missing at {venv}; pass --setup-repo")
    return repo_dir


DEFAULT_CUDA_DRIVER_DIRS: tuple[str, ...] = (
    "/usr/lib/x86_64-linux-gnu",
    "/usr/local/nvidia/lib64",
    "/usr/lib64",
    "/usr/lib/aarch64-linux-gnu",
)
DEFAULT_CUDA_STUB_PATTERNS: tuple[str, ...] = (
    "/usr/local/cuda/lib64/stubs/libcuda.so",
    "/usr/local/cuda/targets/*/lib/stubs/libcuda.so",
    "/usr/local/cuda-*/targets/*/lib/stubs/libcuda.so",
)


def prepare_cuda_driver_cmake_env(
    base_env: dict[str, str] | None = None,
    *,
    driver_dirs: Sequence[str | Path] | None = None,
    stub_patterns: Sequence[str] | None = None,
) -> tuple[dict[str, str], Path | None]:
    """Ensure CMake can find `libcuda.so` for CUDA::cuda_driver on CUDA 13 images.

    When `libcuda.so.1` exists in a driver directory without an unversioned `libcuda.so`,
    creates a temporary directory containing a `libcuda.so` symlink and prepends it to
    `CMAKE_LIBRARY_PATH`. Falls back to CUDA toolkit stubs if no driver `.so.1` is present.
    Returns `(env, temp_dir_to_cleanup_or_None)`.
    """
    env = dict(os.environ if base_env is None else base_env)
    dirs = DEFAULT_CUDA_DRIVER_DIRS if driver_dirs is None else driver_dirs
    patterns = DEFAULT_CUDA_STUB_PATTERNS if stub_patterns is None else stub_patterns
    existing_cmake_dirs = [p for p in env.get("CMAKE_LIBRARY_PATH", "").split(os.pathsep) if p]
    for d in list(dirs) + existing_cmake_dirs:
        if (Path(d) / "libcuda.so").exists():
            return env, None

    for d in dirs:
        so1 = Path(d) / "libcuda.so.1"
        if so1.exists():
            tmp_dir = Path(tempfile.mkdtemp(prefix="colab-libcuda-"))
            os.symlink(str(so1), str(tmp_dir / "libcuda.so"))
            env["CMAKE_LIBRARY_PATH"] = os.pathsep.join([str(tmp_dir), *existing_cmake_dirs])
            log(f"Created libcuda.so fallback symlink in {tmp_dir} -> {so1}")
            return env, tmp_dir

    for pattern in patterns:
        hits = sorted(glob.glob(pattern))
        if hits:
            stub_dir = str(Path(hits[0]).parent)
            env["CMAKE_LIBRARY_PATH"] = os.pathsep.join([stub_dir, *existing_cmake_dirs])
            log(f"Using CUDA toolkit stub directory for CMAKE_LIBRARY_PATH: {stub_dir}")
            return env, None

    return env, None


def ensure_server(llama_dir: Path, build: bool, *, server_bin: str | Path | None = None) -> Path:
    if server_bin:
        custom = Path(server_bin).expanduser().resolve()
        if not custom.is_file():
            raise FileNotFoundError(f"Saved llama-server binary missing at {custom}")
        return custom
    server = llama_dir / "build-t4" / "bin" / "llama-server"
    if server.is_file():
        return server
    if not (llama_dir / "convert_hf_to_gguf.py").is_file():
        llama_dir.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--depth", "1", "https://github.com/XHToken/llama.cpp.git", str(llama_dir)], timeout=300)
    if not build:
        raise FileNotFoundError(f"T4 llama-server missing at {server}; pass --build-server or --llama-server")
    jobs = str(max(1, min(4, os.cpu_count() or 2)))
    cmake_env, cuda_tmp_dir = prepare_cuda_driver_cmake_env()
    try:
        run(
            [
                "cmake", "-S", str(llama_dir), "-B", str(llama_dir / "build-t4"),
                "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75",
                "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
                "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_UI=OFF",
            ],
            timeout=600,
            env=cmake_env,
        )
        run(["cmake", "--build", str(llama_dir / "build-t4"), "--target", "llama-server", "-j", jobs], timeout=3600, env=cmake_env)
    finally:
        if cuda_tmp_dir is not None:
            shutil.rmtree(cuda_tmp_dir, ignore_errors=True)
    if not server.is_file():
        raise RuntimeError(f"llama-server build produced no binary at {server}")
    return server


def ensure_base_gguf(
    work: Path,
    base_hf: Path,
    llama_dir: Path,
    download: bool,
    build_quantize: bool,
    *,
    quantize_timeout: int = 1200,
) -> Path:
    out = work / "base-Q4_K_M.gguf"
    if out.is_file():
        return out
    from scripts.pruning.colab_runner import ensure_base_hf, ensure_quantize_binary
    from scripts.pruning.recover_and_export import export_gguf

    base_hf = ensure_base_hf(base_hf, download)
    quant = ensure_quantize_binary(llama_dir, build_quantize)
    log("Exporting base GGUF Q4_K_M")
    export_gguf(
        hf_dir=base_hf,
        llama_dir=llama_dir,
        gguf_out=out,
        quant_type="Q4_K_M",
        llama_quantize_bin=quant,
        enforce_size_gate=False,
        quantize_timeout=quantize_timeout,
    )
    return out


def wait_health(port: int, proc: subprocess.Popen, timeout: int = 180) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"llama-server health timeout on port {port}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="Run Colab/CUDA Mac admin benchmark")
    r.add_argument("--work-dir", required=True)
    r.add_argument("--model", action="append", default=[], help="NAME=GGUF path (repeatable)")
    r.add_argument("--base-hf", default="/content/base_hf")
    r.add_argument("--llama-dir", default="/content/llama.cpp")
    r.add_argument("--llama-server", default="", help="Optional path to a prebuilt llama-server binary (skips build)")
    r.add_argument("--repo-dir", default="/content/spark-ace-harness")
    r.add_argument("--download-base", action="store_true")
    r.add_argument("--build-quantize", action="store_true")
    r.add_argument("--build-server", action="store_true")
    r.add_argument("--setup-repo", action="store_true")
    r.add_argument("--quantize-timeout", type=int, default=1200, help="Timeout in seconds for llama-quantize base export")
    r.add_argument("--limit", type=int, default=12)
    r.add_argument("--wall-ms", type=int, default=240000)
    r.add_argument("--max-steps", type=int, default=35)
    r.add_argument("--timeout", type=int, default=270)
    r.add_argument("--port", type=int, default=18080)
    r.add_argument("--seed", type=int, default=None, help="Optional llama-server --seed for reproducible repeated passes")
    r.add_argument("--trace-dir", default="", help="Optional directory to dump full per-task traces + verifier diffs")
    return ap


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    raw = list(sys.argv[1:] if argv is None else argv)
    # Accept both documented `colab_bench.py run --work-dir ...` and flag-only `colab_bench.py --work-dir ...`.
    if raw and raw[0].startswith("-") and raw[0] not in ("-h", "--help"):
        raw = ["run", *raw]
    return build_parser().parse_args(raw)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    work = Path(args.work_dir).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    repo = ensure_repo(Path(args.repo_dir).expanduser().resolve(), args.setup_repo)
    server = ensure_server(
        Path(args.llama_dir).expanduser().resolve(),
        args.build_server,
        server_bin=args.llama_server or None,
    )
    models: list[tuple[str, Path]] = []
    for spec in args.model:
        name, path = spec.split("=", 1)
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Model GGUF missing for {name}: {p}")
        models.append((name, p))
    if not any(name == "base" for name, _ in models):
        base_gguf = ensure_base_gguf(
            work,
            Path(args.base_hf),
            Path(args.llama_dir),
            args.download_base,
            args.build_quantize,
            quantize_timeout=args.quantize_timeout,
        )
        models.insert(0, ("base", base_gguf))

    from scripts.pruning.recover_and_export import build_llama_server_cmd

    report: dict[str, Any] = {
        "models": {},
        "seed": args.seed,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    venv_py = repo / ".bench-venv" / "bin" / "python"
    for name, gguf in models:
        out_jsonl = work / f"macbench-{name}.jsonl"
        server_log = work / f"server-{name}.log"
        cmd = build_llama_server_cmd(server, gguf, port=args.port, seed=args.seed)
        log(f"Starting llama-server for {name}: {gguf}")
        with server_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
            try:
                wait_health(args.port, proc)
                env = os.environ.copy()
                env.update({
                    "PYTHONNOUSERSITE": "1",
                    "SPARK_ENTRY": str(repo / "packages/core/src/engine/engine.js"),
                    "SPARK_RESOURCES": str(repo / "resources"),
                    "SPARK_PYTHON": str(repo / ".bench-venv"),
                    "SPARK_BASE_URL": f"http://127.0.0.1:{args.port}/v1",
                    "SPARK_LOOP_A_DIR": str(SCRIPT_DIR / "data"),
                })
                env.pop("PYTHONPATH", None)
                env.pop("PYTHONHOME", None)
                env.pop("PYTHONSTARTUP", None)
                t0 = time.monotonic()
                bench_cmd = [
                    str(venv_py), str(repo / "scripts/pruning/bench_mac_admin.py"), name, str(out_jsonl),
                    "--limit", str(args.limit), "--wall-ms", str(args.wall_ms),
                    "--max-steps", str(args.max_steps), "--timeout", str(args.timeout),
                ]
                if args.trace_dir:
                    bench_cmd.extend(["--trace-dir", str(Path(args.trace_dir).expanduser().resolve())])
                run(
                    bench_cmd,
                    env=env,
                    timeout=max(600, args.limit * (args.timeout + 30)),
                )
                rows = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
                passed = sum(1 for row in rows if row.get("passed"))
                report["models"][name] = {
                    "gguf": str(gguf),
                    "gguf_bytes": gguf.stat().st_size,
                    "elapsed_seconds": round(time.monotonic() - t0, 2),
                    "passed": passed,
                    "total": len(rows),
                    "seed": args.seed,
                    "rows": rows,
                    "cancels": server_log.read_text(encoding="utf-8", errors="ignore").count("cancel task"),
                    **({"trace_dir": str(Path(args.trace_dir).expanduser().resolve() / name)} if args.trace_dir else {}),
                }
                log(f"{name}: passed {passed}/{len(rows)} cancels={report['models'][name]['cancels']}")
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        report["models"][name]["server_log"] = str(server_log)
    (work / "mac_bench_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"DONE report={work / 'mac_bench_report.json'}")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("rows", "server_log")} for k, v in report["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
