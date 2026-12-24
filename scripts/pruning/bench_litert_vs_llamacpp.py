#!/usr/bin/env python3
"""Apples-to-apples M5 benchmark: LiteRT-LM vs llama.cpp Metal.

Measures file size (MiB), TTFT (s), prefill tok/s, decode tok/s, and external
process Peak RSS / Peak Memory Footprint (via /usr/bin/time -l) across identical
short (~50 tok) and long (~1.7k tok) prompts with 1 warmup + 3 timed runs and
max_output_tokens=256 (temperature=0.0, thinking disabled).

Note: Spark-X2.5-1.7B (.litertlm) and Spark-X2.6-1.7B (.gguf) share the
spark2_5 1.71B architecture (28L, H=2048, GQA 8/2 head_dim=256, 3:1 SWA-512)
but have different post-training weights; speed/RAM is apples-to-apples while
task accuracy is not.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = "You are a concise technical assistant."

SHORT_PROMPT = (
    "Write a 12-step checklist for safely upgrading a local macOS developer "
    "setup without breaking Python virtualenvs or Git branches. Number steps "
    "1 to 12 with two sentences each."
)


def build_long_prompt(target_blocks: int = 15) -> str:
    """Builds a deterministic ~1.6k-1.8k token structured audit-log prompt."""
    lines = [
        "Quarterly Local Workstation Audit Log (Apple Silicon Fleet, FY26 Q4).",
        "Each entry records workstation ID, macOS build, active branch, disk usage, "
        "Python venv isolation status, and remediation flag.",
        "",
    ]
    owners = ["Platform", "Security", "DataOps", "Release", "Mobile", "CoreAI"]
    statuses = ["OK", "WARN_STALE_CACHE", "WARN_VENV_DRIFT", "ACTION_REQUIRED"]
    for i in range(1, target_blocks + 1):
        owner = owners[i % len(owners)]
        status = statuses[i % len(statuses)]
        disk_gb = 42 + (i * 7) % 180
        rss_mb = 1100 + (i * 137) % 2400
        lines.append(
            f"Entry {i:02d} | Host: mac-m5-{i:03d} | Owner: {owner} | "
            f"Build: macOS 27.4 (26D5036l) | Branch: exp/deep-model-pruning | "
            f"ScratchDisk: {disk_gb} GiB | PeakRSS: {rss_mb} MiB | Status: {status} | "
            f"Notes: Verify isolated scratch venv outside git repo, confirm no stray "
            f"inference servers on localhost ports, and validate checksums before archiving."
        )
    lines.append("")
    lines.append(
        "Based on the audit log above, write a detailed 12-item remediation checklist "
        "covering security, disk hygiene, branch isolation, and backup verification. "
        "Number each item 1 to 12 with two sentences each."
    )
    return "\n".join(lines)


LONG_PROMPT = build_long_prompt()


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def parse_macos_time_l(stderr_text: str) -> dict[str, float | None]:
    """Parses /usr/bin/time -l output on macOS (bytes -> MiB)."""
    max_rss_b = None
    peak_fp_b = None
    m_rss = re.search(r"^\s*(\d+)\s+maximum resident set size\s*$", stderr_text, re.M)
    if m_rss:
        max_rss_b = int(m_rss.group(1))
    m_fp = re.search(r"^\s*(\d+)\s+peak memory footprint\s*$", stderr_text, re.M)
    if m_fp:
        peak_fp_b = int(m_fp.group(1))
    return {
        "max_rss_mib": round(max_rss_b / (1024 * 1024), 1) if max_rss_b is not None else None,
        "peak_footprint_mib": round(peak_fp_b / (1024 * 1024), 1) if peak_fp_b is not None else None,
    }


def get_ps_rss_mib(pid: int) -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return round(int(out) / 1024.0, 1) if out else 0.0
    except Exception:
        return 0.0


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    def agg(key: str) -> dict[str, float]:
        vals = [float(r[key]) for r in runs if r.get(key) is not None]
        if not vals:
            return {"median": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0}
        return {
            "median": round(statistics.median(vals), 3),
            "mean": round(statistics.mean(vals), 3),
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
        }

    return {
        "runs": runs,
        "prompt_tokens": int(round(statistics.median([r["prompt_tokens"] for r in runs]))),
        "output_tokens": int(round(statistics.median([r["output_tokens"] for r in runs]))),
        "ttft_s": agg("ttft_s"),
        "wall_ttft_s": agg("wall_ttft_s"),
        "prefill_tps": agg("prefill_tps"),
        "decode_tps": agg("decode_tps"),
        "coherent": all(bool(r.get("coherent")) for r in runs),
        "sample_output_prefix": runs[0]["output_preview"] if runs else "",
    }


def is_coherent_text(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 40:
        return False
    words = re.findall(r"[A-Za-z]{2,}", stripped)
    if len(words) < 12:
        return False
    # Guard against degenerate repetition loops
    unique_ratio = len(set(w.lower() for w in words)) / max(1, len(words))
    return unique_ratio >= 0.2


def wait_llama_health(port: int, proc: subprocess.Popen[Any], timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"llama-server health timeout on port {port}")


def llama_stream_completion(
    port: int,
    prompt_text: str,
    max_tokens: int,
) -> dict[str, Any]:
    payload = {
        "model": "bench-model",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "cache_prompt": False,
        "timings_per_token": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.perf_counter()
    t_first: float | None = None
    chunks: list[str] = []
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(content)
    t_end = time.perf_counter()
    full_text = "".join(chunks)

    prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    predicted_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    predicted_ms = float(timings.get("predicted_ms") or 0.0)
    prefill_tps = float(timings.get("prompt_per_second") or (prompt_n / (prompt_ms / 1000.0) if prompt_ms > 0 else 0.0))
    decode_tps = float(timings.get("predicted_per_second") or (predicted_n / (predicted_ms / 1000.0) if predicted_ms > 0 else 0.0))
    wall_ttft = (t_first - t_start) if t_first is not None else (t_end - t_start)
    # llama.cpp TTFT = prompt_ms + first token decode time; wall_ttft captures end-to-end client TTFT
    ttft_s = wall_ttft

    return {
        "prompt_tokens": prompt_n,
        "cache_tokens": int(timings.get("cache_n") or 0),
        "output_tokens": predicted_n,
        "ttft_s": round(ttft_s, 4),
        "wall_ttft_s": round(wall_ttft, 4),
        "prompt_ms": round(prompt_ms, 2),
        "predicted_ms": round(predicted_ms, 2),
        "prefill_tps": round(prefill_tps, 2),
        "decode_tps": round(decode_tps, 2),
        "total_s": round(t_end - t_start, 4),
        "coherent": is_coherent_text(full_text),
        "output_len_chars": len(full_text),
        "output_preview": full_text.strip()[:220],
    }


def run_llama_benchmark(
    label: str,
    llama_server: str,
    model_path: str,
    ctx_size: int,
    max_tokens: int,
    trials: int,
) -> dict[str, Any]:
    p = Path(model_path)
    size_bytes = p.stat().st_size
    port = find_free_port()
    with tempfile.NamedTemporaryFile(prefix=f"llama_{label}_", suffix=".log", delete=False) as tf:
        time_log_path = Path(tf.name)

    cmd = [
        "/usr/bin/time", "-l",
        llama_server,
        "--model", str(p),
        "--alias", "bench-model",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", str(ctx_size),
        "--parallel", "1",
        "--gpu-layers", "99",
        "--flash-attn", "on",
        "--jinja",
        "--cache-ram", "0",
    ]
    t0 = time.perf_counter()
    with open(time_log_path, "wb") as errf:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=errf)
    peak_ps_rss = 0.0
    child_pid: int | None = None
    prompts_out: dict[str, Any] = {}
    init_s = 0.0
    try:
        wait_llama_health(port, proc)
        init_s = round(time.perf_counter() - t0, 3)
        # Find actual llama-server child PID under /usr/bin/time
        try:
            pgrep_out = subprocess.check_output(["pgrep", "-P", str(proc.pid)], text=True).strip()
            if pgrep_out:
                child_pid = int(pgrep_out.splitlines()[0])
        except Exception:
            child_pid = None

        def sample_rss() -> None:
            nonlocal peak_ps_rss
            target_pid = child_pid or proc.pid
            peak_ps_rss = max(peak_ps_rss, get_ps_rss_mib(target_pid))

        sample_rss()
        for pname, ptext in [("short", SHORT_PROMPT), ("long", LONG_PROMPT)]:
            # 1 warmup
            _ = llama_stream_completion(port, ptext, max_tokens=max_tokens)
            sample_rss()
            runs: list[dict[str, Any]] = []
            for _ in range(trials):
                res = llama_stream_completion(port, ptext, max_tokens=max_tokens)
                sample_rss()
                runs.append(res)
            prompts_out[pname] = summarize_runs(runs)
    finally:
        # Terminate child llama-server cleanly so /usr/bin/time -l prints rusage
        if child_pid is not None:
            try:
                os.kill(child_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        else:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            if child_pid is not None:
                try:
                    os.kill(child_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.kill()
            proc.wait(timeout=5)
        time.sleep(0.5)

    stderr_text = time_log_path.read_text(encoding="utf-8", errors="replace")
    time_log_path.unlink(missing_ok=True)
    mem = parse_macos_time_l(stderr_text)

    return {
        "label": label,
        "engine": "llama.cpp",
        "backend": "metal",
        "model_path": str(p),
        "file_size_bytes": size_bytes,
        "file_size_mib": round(size_bytes / (1024 * 1024), 1),
        "ctx_size": ctx_size,
        "max_output_tokens": max_tokens,
        "init_s": init_s,
        "peak_rss_mib": mem["max_rss_mib"] or peak_ps_rss,
        "peak_footprint_mib": mem["peak_footprint_mib"],
        "ps_peak_rss_mib": peak_ps_rss,
        "prompts": prompts_out,
    }


def litert_worker_main(args: argparse.Namespace) -> None:
    """Runs inside a dedicated subprocess wrapped by /usr/bin/time -l."""
    import litert_lm

    backend_map = {
        "gpu": litert_lm.Backend.GPU(),
        "cpu": litert_lm.Backend.CPU(),
        "npu": litert_lm.Backend.NPU(),
    }
    backend_obj = backend_map[args.backend]
    model_path = Path(args.model)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    engine = litert_lm.Engine(
        str(model_path),
        backend=backend_obj,
        max_num_tokens=args.ctx_size,
        cache_dir=str(cache_dir) if cache_dir else None,
        enable_benchmark=True,
    )
    init_s = round(time.perf_counter() - t0, 3)

    prompts_out: dict[str, Any] = {}
    sampler = litert_lm.SamplerConfig(temperature=0.0, top_k=1, seed=42)
    thinking = litert_lm.ThinkingConfig(enable_thinking=False, thinking_token_budget=0)

    def run_once(prompt_text: str) -> dict[str, Any]:
        with engine.create_conversation(
            system_message=SYSTEM_PROMPT,
            thinking_config=thinking,
            sampler_config=sampler,
            max_output_tokens=args.max_tokens,
        ) as conv:
            t_start = time.perf_counter()
            t_first: float | None = None
            chunks: list[str] = []
            for msg in conv.send_message_async(prompt_text, max_output_tokens=args.max_tokens):
                # Extract text parts from streaming Message.contents
                txt = ""
                contents = getattr(msg, "contents", None)
                if contents:
                    for part in contents:
                        if hasattr(part, "text") and part.text:
                            txt += str(part.text)
                        elif isinstance(part, dict) and part.get("type") == "text":
                            txt += str(part.get("text", ""))
                if not txt:
                    content = getattr(msg, "content", None)
                    if isinstance(content, str):
                        txt = content
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(txt)
            t_end = time.perf_counter()
            binfo = conv.get_benchmark_info()
            full_text = "".join(chunks)
            wall_ttft = (t_first - t_start) if t_first is not None else (t_end - t_start)
            return {
                "prompt_tokens": int(binfo.last_prefill_token_count),
                "output_tokens": int(binfo.last_decode_token_count),
                "ttft_s": round(float(binfo.time_to_first_token_in_second), 4),
                "wall_ttft_s": round(wall_ttft, 4),
                "prefill_tps": round(float(binfo.last_prefill_tokens_per_second), 2),
                "decode_tps": round(float(binfo.last_decode_tokens_per_second), 2),
                "total_s": round(t_end - t_start, 4),
                "coherent": is_coherent_text(full_text),
                "output_len_chars": len(full_text),
                "output_preview": full_text.strip()[:220],
            }

    try:
        for pname, ptext in [("short", SHORT_PROMPT), ("long", LONG_PROMPT)]:
            # 1 warmup
            _ = run_once(ptext)
            runs: list[dict[str, Any]] = []
            for _ in range(args.trials):
                runs.append(run_once(ptext))
            prompts_out[pname] = summarize_runs(runs)
    finally:
        engine.close()

    size_bytes = model_path.stat().st_size
    result = {
        "label": args.label,
        "engine": "litert-lm",
        "backend": args.backend,
        "model_path": str(model_path),
        "file_size_bytes": size_bytes,
        "file_size_mib": round(size_bytes / (1024 * 1024), 1),
        "ctx_size": args.ctx_size,
        "max_output_tokens": args.max_tokens,
        "init_s": init_s,
        "prompts": prompts_out,
    }
    Path(args.out_json).write_text(json.dumps(result, indent=2), encoding="utf-8")


def run_litert_benchmark_external(
    litert_python: str,
    label: str,
    model_path: str,
    backend: str,
    ctx_size: int,
    max_tokens: int,
    trials: int,
    cache_dir: str,
) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(prefix=f"litert_{label}_", suffix=".json", delete=False) as tf:
        out_json = Path(tf.name)
    cmd = [
        "/usr/bin/time", "-l",
        litert_python,
        str(Path(__file__).resolve()),
        "--litert-worker",
        "--label", label,
        "--model", model_path,
        "--backend", backend,
        "--ctx-size", str(ctx_size),
        "--max-tokens", str(max_tokens),
        "--trials", str(trials),
        "--cache-dir", cache_dir,
        "--out-json", str(out_json),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        out_json.unlink(missing_ok=True)
        raise RuntimeError(
            f"litert worker failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    mem = parse_macos_time_l(proc.stderr)
    data = json.loads(out_json.read_text(encoding="utf-8"))
    out_json.unlink(missing_ok=True)
    data["peak_rss_mib"] = mem["max_rss_mib"]
    data["peak_footprint_mib"] = mem["peak_footprint_mib"]
    return data


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Benchmark LiteRT-LM vs llama.cpp Metal on Apple M5")
    p.add_argument("--litert-worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--label", default="")
    p.add_argument("--model", default="")
    p.add_argument("--backend", default="gpu")
    p.add_argument("--ctx-size", type=int, default=4096)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--cache-dir", default="")
    p.add_argument("--out-json", default="")

    # Coordinator args
    p.add_argument("--llama-server", default="/opt/homebrew/bin/llama-server")
    p.add_argument(
        "--base-gguf",
        default=os.path.expanduser(
            "~/.sparkaceharness/local-model/models/spark-x2.6-1.7b/Spark-X2.6-1.7B-Q4_K_M.gguf"
        ),
    )
    p.add_argument(
        "--pruned-gguf",
        default=os.path.expanduser(
            "~/Downloads/spark-pruning-exp1/ffn5632-mac-admin/pruned-Q4_K_M.gguf"
        ),
    )
    p.add_argument(
        "--litert-model",
        default="/tmp/litert-m5-bench/models/Spark-X2.5-1.7B_int4.litertlm",
    )
    p.add_argument(
        "--litert-python",
        default="/tmp/litert-m5-bench/venv/bin/python",
    )
    p.add_argument(
        "--scratch-dir",
        default="/tmp/litert-m5-bench",
    )
    p.add_argument(
        "--results-json",
        default="/tmp/litert-m5-bench/benchmark_results.json",
    )
    args = p.parse_args(argv)

    if args.litert_worker:
        litert_worker_main(args)
        return

    results: list[dict[str, Any]] = []

    # 1. llama.cpp Metal — Base Spark-X2.6-1.7B Q4_K_M at 4096 (apples-to-apples) & 32768 (production)
    for ctx in (4096, 32768):
        lbl = f"llama_cpp_metal_base_{ctx // 1024}k"
        print(f"Running {lbl}...", flush=True)
        row = run_llama_benchmark(
            lbl, args.llama_server, args.base_gguf, ctx, args.max_tokens, args.trials
        )
        results.append(row)
        print(
            f"  done: size={row['file_size_mib']} MiB, peak_rss={row['peak_rss_mib']} MiB, "
            f"footprint={row['peak_footprint_mib']} MiB, "
            f"short decode={row['prompts']['short']['decode_tps']['median']} tok/s, "
            f"long prefill={row['prompts']['long']['prefill_tps']['median']} tok/s, "
            f"long decode={row['prompts']['long']['decode_tps']['median']} tok/s",
            flush=True,
        )

    # 2. llama.cpp Metal — Pruned Attempt 11 ffn5632 Q4_K_M (if present)
    if Path(args.pruned_gguf).is_file():
        for ctx in (4096, 32768):
            lbl = f"llama_cpp_metal_pruned_ffn5632_{ctx // 1024}k"
            print(f"Running {lbl}...", flush=True)
            row = run_llama_benchmark(
                lbl, args.llama_server, args.pruned_gguf, ctx, args.max_tokens, args.trials
            )
            results.append(row)
            print(
                f"  done: size={row['file_size_mib']} MiB, peak_rss={row['peak_rss_mib']} MiB, "
                f"footprint={row['peak_footprint_mib']} MiB, "
                f"short decode={row['prompts']['short']['decode_tps']['median']} tok/s, "
                f"long prefill={row['prompts']['long']['prefill_tps']['median']} tok/s, "
                f"long decode={row['prompts']['long']['decode_tps']['median']} tok/s",
                flush=True,
            )

    # 3. LiteRT-LM — Spark-X2.5-1.7B_int4.litertlm on GPU (Metal/WebGPU) and CPU (XNNPACK)
    for backend in ("gpu", "cpu"):
        lbl = f"litert_lm_{backend}_spark25_int4_4k"
        print(f"Running {lbl}...", flush=True)
        cache_dir = str(Path(args.scratch_dir) / f"cache-{backend}")
        row = run_litert_benchmark_external(
            args.litert_python,
            lbl,
            args.litert_model,
            backend,
            4096,
            args.max_tokens,
            args.trials,
            cache_dir,
        )
        results.append(row)
        print(
            f"  done: size={row['file_size_mib']} MiB, peak_rss={row['peak_rss_mib']} MiB, "
            f"footprint={row['peak_footprint_mib']} MiB, "
            f"short decode={row['prompts']['short']['decode_tps']['median']} tok/s, "
            f"long prefill={row['prompts']['long']['prefill_tps']['median']} tok/s, "
            f"long decode={row['prompts']['long']['decode_tps']['median']} tok/s",
            flush=True,
        )

    out_path = Path(args.results_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "short_prompt_chars": len(SHORT_PROMPT),
            "long_prompt_chars": len(LONG_PROMPT),
            "max_output_tokens": args.max_tokens,
            "warmup_runs": 1,
            "timed_runs": args.trials,
            "temperature": 0.0,
            "thinking": False,
        },
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
