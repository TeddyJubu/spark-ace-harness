#!/usr/bin/env python3
"""Local Apple Silicon Metal llama-server benchmark (file size, peak RSS, prefill/decode tok/s at 32K ctx)."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

BASE_DOC = (
    "Quarter Q4 regional ledger summary for North, South, East, and West operations. "
    "Each line item includes batch code, SKU identifier, unit count, unit price in USD, "
    "audit flag (VALID or VOID), owner department, and ISO due date. "
    "Verify totals using exact arithmetic without modifying protected source files. "
) * 32


def get_rss_mib(pid: int) -> float:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
    return int(out) / 1024.0 if out else 0.0


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"llama-server health timeout on port {port}")


def send_probe(port: int, salt: str, max_tokens: int = 192) -> dict[str, Any]:
    payload = {
        "model": "spark-x2.6-1.7b",
        "messages": [
            {"role": "system", "content": "You are a concise office assistant. Respond in plain numbered steps."},
            {"role": "user", "content": f"[{salt}]\n{BASE_DOC}\nSummarize the 5 key verification rules in concise bullet points."},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def benchmark_model(
    llama_server: str | Path,
    name: str,
    model_path: str | Path,
    *,
    ctx_size: int = 32768,
    port: int = 18191,
    trials: int = 2,
) -> dict[str, Any]:
    p = Path(model_path)
    size_b = p.stat().st_size
    cmd = [
        str(llama_server),
        "--model", str(p),
        "--alias", "spark-x2.6-1.7b",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", str(ctx_size),
        "--n-predict", "2048",
        "--parallel", "1",
        "--gpu-layers", "99",
        "--flash-attn", "on",
        "--jinja",
        "--cache-ram", "1024",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    peak_rss = 0.0
    try:
        wait_health(port, proc)
        peak_rss = max(peak_rss, get_rss_mib(proc.pid))
        _ = send_probe(port, f"warmup-{name}", max_tokens=32)
        peak_rss = max(peak_rss, get_rss_mib(proc.pid))
        pp_list, tg_list = [], []
        prompt_n = gen_n = 0
        for t_idx in range(trials):
            resp = send_probe(port, f"trial-{name}-{t_idx}-{time.time_ns()}", max_tokens=192)
            peak_rss = max(peak_rss, get_rss_mib(proc.pid))
            tim = resp.get("timings") or {}
            pp_list.append(float(tim.get("prompt_per_second", 0.0)))
            tg_list.append(float(tim.get("predicted_per_second", 0.0)))
            prompt_n = int(tim.get("prompt_n", 0))
            gen_n = int(tim.get("predicted_n", 0))
        return {
            "model": name,
            "path": str(p),
            "bytes": size_b,
            "mib": round(size_b / (1024 * 1024), 1),
            "peak_rss_mib": round(peak_rss, 1),
            "ctx_size": ctx_size,
            "prompt_n": prompt_n,
            "gen_n": gen_n,
            "prefill_tps": round(sum(pp_list) / len(pp_list), 1),
            "decode_tps": round(sum(tg_list) / len(tg_list), 1),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)
        time.sleep(0.5)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Benchmark GGUF models on Apple Silicon Metal llama-server at 32K ctx")
    p.add_argument("--llama-server", required=True)
    p.add_argument("--model", action="append", required=True, help="NAME=PATH (repeatable)")
    p.add_argument("--ctx-size", type=int, default=32768)
    p.add_argument("--port", type=int, default=18191)
    p.add_argument("--trials", type=int, default=2)
    args = p.parse_args(argv)
    rows = []
    for spec in args.model:
        name, path = spec.split("=", 1)
        row = benchmark_model(args.llama_server, name, path, ctx_size=args.ctx_size, port=args.port, trials=args.trials)
        rows.append(row)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
