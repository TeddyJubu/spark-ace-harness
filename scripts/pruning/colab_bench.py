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
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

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
        if src.is_file():
            shutil.copy2(src, target / name)
    if setup:
        ensure_node()
        if not (repo_dir / "node_modules").is_dir():
            if not shutil.which("pnpm"):
                run(["npm", "install", "-g", "pnpm"], timeout=300)
            run(["pnpm", "install", "--frozen-lockfile", "--reporter=append-only"], cwd=repo_dir, timeout=900)
    venv = repo_dir / ".bench-venv"
    py = venv / "bin/python"
    if setup and not py.is_file():
        run([sys.executable, "-m", "venv", str(venv)], timeout=120)
        req = repo_dir / "resources/python/requirements.in"
        pkgs = [str(py), "-m", "pip", "install", "-q"]
        if req.is_file():
            pkgs += ["-r", str(req)]
        pkgs += ["openpyxl", "python-docx", "python-pptx", "pypdf", "reportlab", "pillow", "xlsxwriter", "typing-extensions", "lxml"]
        run(pkgs, timeout=600)
    if not py.is_file():
        raise FileNotFoundError(f"Benchmark venv missing at {venv}; pass --setup-repo")
    return repo_dir


def ensure_server(llama_dir: Path, build: bool) -> Path:
    server = llama_dir / "build-t4" / "bin" / "llama-server"
    if server.is_file():
        return server
    if not (llama_dir / "convert_hf_to_gguf.py").is_file():
        llama_dir.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--depth", "1", "https://github.com/XHToken/llama.cpp.git", str(llama_dir)], timeout=300)
    if not build:
        raise FileNotFoundError(f"T4 llama-server missing at {server}; pass --build-server")
    jobs = str(max(1, min(4, os.cpu_count() or 2)))
    run(
        [
            "cmake", "-S", str(llama_dir), "-B", str(llama_dir / "build-t4"),
            "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75",
            "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_UI=OFF",
        ],
        timeout=600,
    )
    run(["cmake", "--build", str(llama_dir / "build-t4"), "--target", "llama-server", "-j", jobs], timeout=3600)
    if not server.is_file():
        raise RuntimeError(f"llama-server build produced no binary at {server}")
    return server


def ensure_base_gguf(work: Path, base_hf: Path, llama_dir: Path, download: bool, build_quantize: bool) -> Path:
    out = work / "base-Q4_K_M.gguf"
    if out.is_file():
        return out
    from scripts.pruning.colab_runner import ensure_base_hf, ensure_quantize_binary
    from scripts.pruning.recover_and_export import export_gguf

    base_hf = ensure_base_hf(base_hf, download)
    quant = ensure_quantize_binary(llama_dir, build_quantize)
    log("Exporting base GGUF Q4_K_M")
    export_gguf(hf_dir=base_hf, llama_dir=llama_dir, gguf_out=out, quant_type="Q4_K_M", llama_quantize_bin=quant, enforce_size_gate=False)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--work-dir", required=True)
    r.add_argument("--model", action="append", default=[], help="NAME=GGUF path (repeatable)")
    r.add_argument("--base-hf", default="/content/base_hf")
    r.add_argument("--llama-dir", default="/content/llama.cpp")
    r.add_argument("--repo-dir", default="/content/spark-ace-harness")
    r.add_argument("--download-base", action="store_true")
    r.add_argument("--build-quantize", action="store_true")
    r.add_argument("--build-server", action="store_true")
    r.add_argument("--setup-repo", action="store_true")
    r.add_argument("--limit", type=int, default=12)
    r.add_argument("--wall-ms", type=int, default=240000)
    r.add_argument("--max-steps", type=int, default=35)
    r.add_argument("--timeout", type=int, default=270)
    r.add_argument("--port", type=int, default=18080)
    args = r.parse_args()

    work = Path(args.work_dir).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    repo = ensure_repo(Path(args.repo_dir).expanduser().resolve(), args.setup_repo)
    server = ensure_server(Path(args.llama_dir).expanduser().resolve(), args.build_server)
    models: list[tuple[str, Path]] = []
    for spec in args.model:
        name, path = spec.split("=", 1)
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Model GGUF missing for {name}: {p}")
        models.append((name, p))
    if not any(name == "base" for name, _ in models):
        base_gguf = ensure_base_gguf(work, Path(args.base_hf), Path(args.llama_dir), args.download_base, args.build_quantize)
        models.insert(0, ("base", base_gguf))

    from scripts.pruning.recover_and_export import build_llama_server_cmd

    report: dict[str, Any] = {"models": {}, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    venv_py = repo / ".bench-venv" / "bin" / "python"
    for name, gguf in models:
        out_jsonl = work / f"macbench-{name}.jsonl"
        server_log = work / f"server-{name}.log"
        cmd = build_llama_server_cmd(server, gguf, port=args.port)
        log(f"Starting llama-server for {name}: {gguf}")
        with server_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
            try:
                wait_health(args.port, proc)
                env = os.environ.copy()
                env.update({
                    "SPARK_ENTRY": str(repo / "packages/core/src/engine/engine.js"),
                    "SPARK_RESOURCES": str(repo / "resources"),
                    "SPARK_PYTHON": str(repo / ".bench-venv"),
                    "SPARK_BASE_URL": f"http://127.0.0.1:{args.port}/v1",
                    "SPARK_LOOP_A_DIR": str(SCRIPT_DIR / "data"),
                })
                env.pop("PYTHONPATH", None)
                env.pop("PYTHONHOME", None)
                t0 = time.monotonic()
                run(
                    [
                        str(venv_py), str(repo / "scripts/pruning/bench_mac_admin.py"), name, str(out_jsonl),
                        "--limit", str(args.limit), "--wall-ms", str(args.wall_ms),
                        "--max-steps", str(args.max_steps), "--timeout", str(args.timeout),
                    ],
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
                    "rows": rows,
                    "cancels": server_log.read_text(encoding="utf-8", errors="ignore").count("cancel task"),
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
