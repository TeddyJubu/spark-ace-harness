#!/usr/bin/env python3
"""Fixed SparkACEHarness synthetic evaluation runner + Python skill-runtime health gate.

Fixes all three Attempt-3 benchmark bugs that caused unpruned base to score 0/8:
1. Installs and verifies the FULL resources/python/requirements.in dependency set
   (jsonschema, duckdb, python-docx + typing_extensions + lxml, python-pptx, openpyxl,
   pypdf, pdfplumber, markdown-it-py, PyYAML, pydantic, httpx, xlsxwriter, pillow, reportlab)
   and chmods a+rX before verifying imports (as `nobody` when run as root on Linux).
2. Replaces the hardcoded 90s / 20-step bridge cap with configurable 240s / 35-step limits
   via scripts/pruning/bench_bridge.mjs.
3. Works identically on macOS Apple Silicon (Metal llama-server) and Modal Linux L4 (CUDA llama-server).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pwd
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

REQUIRED_RUNTIME_IMPORTS = (
    "docx",
    "docx.oxml.section",
    "typing_extensions",
    "lxml.etree",
    "openpyxl",
    "pptx",
    "pypdf",
    "pdfplumber",
    "duckdb",
    "jsonschema",
    "markdown_it",
    "yaml",
    "pydantic",
    "httpx",
    "xlsxwriter",
    "PIL",
)

EXTRA_RUNTIME_PACKAGES = (
    "xlsxwriter",
    "pillow",
    "reportlab",
    "typing-extensions",
    "lxml",
)

DEFAULT_LOOP_A_DIR = Path(os.environ.get("SPARK_LOOP_A_DIR", "/var/tmp/spark-rl-iteration1/loop_a"))
DEFAULT_BRIDGE_PATH = Path(__file__).resolve().parent / "bench_bridge.mjs"


def clean_python_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Return an env copy isolated from Modal's root-only /pkg sitecustomize and PYTHONPATH."""
    out = dict(os.environ if env is None else env)
    out.pop("PYTHONPATH", None)
    out.pop("PYTHONHOME", None)
    out["PYTHONNOUSERSITE"] = "1"
    return out


def verify_python_runtime(
    python_bin: str | Path,
    *,
    run_as_nobody: bool = False,
    required_imports: Sequence[str] = REQUIRED_RUNTIME_IMPORTS,
) -> dict[str, Any]:
    """Verify all SparkACEHarness skill & office Python dependencies import cleanly."""
    py = Path(python_bin)
    if not py.is_file():
        raise FileNotFoundError(f"Python runtime executable not found: {py}")

    code = (
        "import importlib, json\n"
        f"mods = {list(required_imports)!r}\n"
        "for m in mods:\n"
        "    importlib.import_module(m)\n"
        "from docx import Document\n"
        "d = Document(); d.add_heading('ok', 1); d.add_paragraph('probe')\n"
        "print(json.dumps({'ok': True, 'checked': len(mods)}))\n"
    )
    env = clean_python_env()
    if run_as_nobody and os.geteuid() == 0:
        # `runuser` preserves PYTHONPATH, so strip it explicitly inside the child as well.
        cmd = [
            "runuser",
            "-u",
            "nobody",
            "--",
            "env",
            "-u",
            "PYTHONPATH",
            "-u",
            "PYTHONHOME",
            "PYTHONNOUSERSITE=1",
            str(py),
            "-c",
            code,
        ]
    else:
        cmd = [str(py), "-c", code]

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Python runtime health gate FAILED for {py} (run_as_nobody={run_as_nobody}, rc={proc.returncode}):\n"
            f"STDOUT: {proc.stdout[-2000:]}\nSTDERR: {proc.stderr[-3000:]}"
        )
    return {"ok": True, "python": str(py), "checked_modules": list(required_imports), "run_as_nobody": run_as_nobody}


def ensure_skill_python_venv(
    venv_dir: str | Path,
    repo_root: str | Path,
    *,
    python_exe: str | None = None,
    run_as_nobody: bool = False,
) -> Path:
    """Create or repair a SparkACEHarness Python skill venv with ALL requirements.in packages."""
    venv = Path(venv_dir)
    repo = Path(repo_root)
    req_in = repo / "resources/python/requirements.in"
    req_lock = repo / "resources/python/requirements.lock"
    py_bin = venv / "bin/python"

    needs_install = not py_bin.is_file()
    rebuild = False
    if not needs_install:
        try:
            verify_python_runtime(py_bin, run_as_nobody=run_as_nobody)
        except Exception as exc:
            print(f"[eval_suite] Existing venv failed health check ({exc}); repairing {venv}", flush=True)
            needs_install = True
            rebuild = True

    clean_env = clean_python_env()
    if needs_install:
        base_py = python_exe or sys.executable
        # Rebuild a failed venv from scratch so stale partial installs cannot linger.
        if rebuild:
            shutil.rmtree(venv, ignore_errors=True)
        if not py_bin.is_file():
            subprocess.run([base_py, "-m", "venv", str(venv)], check=True, timeout=120, env=clean_env)
        # `--isolated --ignore-installed` stops pip from treating Modal's root-only /pkg packages
        # as already satisfied, which left typing_extensions/attrs missing for the `nobody` user.
        subprocess.run(
            [str(py_bin), "-m", "pip", "install", "-q", "--isolated", "--no-cache-dir", "--upgrade", "pip"],
            check=False,
            timeout=120,
            env=clean_env,
        )
        pip_cmd = [str(py_bin), "-m", "pip", "install", "-q", "--isolated", "--ignore-installed", "--no-cache-dir"]
        if req_in.is_file():
            pip_cmd.extend(["-r", str(req_in)])
        pip_cmd.extend(EXTRA_RUNTIME_PACKAGES)
        subprocess.run(pip_cmd, check=True, timeout=420, env=clean_env)

    # Ensure unprivileged `nobody` can read every .py/.so inside the venv on Linux Modal runs.
    if os.name == "posix":
        subprocess.run(["chmod", "-R", "a+rX", str(venv)], check=False, timeout=120)

    if req_lock.is_file():
        lock_sha = hashlib.sha256(req_lock.read_bytes()).hexdigest()
        marker = venv / ".sparkaceharness-lock.json"
        marker.write_text(json.dumps({"sha256": lock_sha}), encoding="utf-8")
        os.chmod(marker, 0o644)

    verify_python_runtime(py_bin, run_as_nobody=run_as_nobody)
    return venv


def run_single_task(
    task: Path,
    rep: int,
    policy: str,
    *,
    bridge_path: Path,
    loop_a_dir: Path,
    wall_ms: int = 240000,
    max_steps: int = 35,
    timeout: int = 270,
    use_nobody: bool | None = None,
) -> dict[str, Any]:
    if str(loop_a_dir) not in sys.path:
        sys.path.insert(0, str(loop_a_dir))
    from reward import reward  # type: ignore[import-not-found]
    from rollout import normalize  # type: ignore[import-not-found]
    from verify_core import verify  # type: ignore[import-not-found]

    prompt = (task / "prompt.txt").read_text(encoding="utf-8").strip()
    drop_privs = (os.geteuid() == 0) if use_nobody is None else use_nobody

    with tempfile.TemporaryDirectory(prefix="spark-eval-", ignore_cleanup_errors=True) as temp:
        root = Path(temp)
        ws = root / "work"
        record = root / "trace.json"
        shutil.copytree(task / "inputs", ws / "inputs")
        (ws / "output").mkdir()

        if drop_privs:
            try:
                uid = pwd.getpwnam("nobody").pw_uid
                gid = pwd.getpwnam("nobody").pw_gid
                for dp, _dns, fns in os.walk(root):
                    os.chown(dp, uid, gid)
                    for fn in fns:
                        os.chown(os.path.join(dp, fn), uid, gid)
            except Exception:
                pass

        env = clean_python_env()
        env["SPARK_WALL_MS"] = str(wall_ms)
        env["SPARK_MAX_STEPS"] = str(max_steps)

        if drop_privs:
            cmd = [
                "runuser",
                "-u",
                "nobody",
                "--",
                "env",
                "-u",
                "PYTHONPATH",
                "-u",
                "PYTHONHOME",
                "PYTHONNOUSERSITE=1",
                f"HOME={root}",
                f"SPARK_WALL_MS={wall_ms}",
                f"SPARK_MAX_STEPS={max_steps}",
                "node",
                str(bridge_path),
                str(ws),
                prompt,
                str(record),
            ]
        else:
            env["HOME"] = str(root)
            cmd = ["node", str(bridge_path), str(ws), prompt, str(record)]

        start = time.monotonic()
        raw: dict[str, Any] = {}
        msgs: list[dict[str, Any]] = []
        steps = tokens = 0
        try:
            proc = subprocess.Popen(cmd, cwd=ws, env=env, start_new_session=True)
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise
            if code:
                raise RuntimeError(f"bridge exit {code}")
            raw = json.loads(record.read_text(encoding="utf-8"))
            msgs, steps, tokens = normalize(prompt, raw)
        except subprocess.TimeoutExpired:
            raw["status"] = "timeout"
        except Exception as exc:
            raw.update(status="failed", error=str(exc))

        meta = {
            "status": raw.get("status", "failed"),
            "error": raw.get("error"),
            "seconds": round(time.monotonic() - start, 2),
            "steps": steps,
            "tokens": tokens,
        }
        check = verify(task, ws, meta)
        if check.get("score") != 1:
            print("DEBUG_FAIL", task.name, meta, check, flush=True)
        return {
            "id": task.name,
            "rep": rep,
            "policy": policy,
            "run": meta,
            "check": check,
            "reward": reward(check, meta),
        }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run fixed SparkACEHarness synthetic val suite")
    p.add_argument("policy", help="Label for model being evaluated (e.g. base, pruned)")
    p.add_argument("out", help="Output JSONL path")
    p.add_argument("--loop-a-dir", default=str(DEFAULT_LOOP_A_DIR))
    p.add_argument("--bridge", default=str(DEFAULT_BRIDGE_PATH))
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--wall-ms", type=int, default=240000)
    p.add_argument("--max-steps", type=int, default=35)
    p.add_argument("--timeout", type=int, default=270)
    p.add_argument("--no-nobody", action="store_true")
    p.add_argument("--only", default="", help="Optional substring filter on task id")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    loop_a_dir = Path(args.loop_a_dir)
    if str(loop_a_dir) not in sys.path:
        sys.path.insert(0, str(loop_a_dir))
    from rollout import catalog  # type: ignore[import-not-found]

    # Verify Python skill runtime before starting any task.
    spark_py = os.environ.get("SPARK_PYTHON")
    if spark_py:
        py_exe = Path(spark_py) / "bin/python"
        verify_python_runtime(py_exe, run_as_nobody=(not args.no_nobody and os.geteuid() == 0))

    tasks = {k: v for k, v in catalog("val").items() if k.endswith("-08")}
    if args.only:
        tasks = {k: v for k, v in tasks.items() if args.only in k}
    tasks = dict(list(sorted(tasks.items()))[: args.limit])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with out_path.open("w", encoding="utf-8") as f:
        for name, task in tasks.items():
            for rep in range(1, args.reps + 1):
                row = run_single_task(
                    task,
                    rep,
                    args.policy,
                    bridge_path=Path(args.bridge),
                    loop_a_dir=loop_a_dir,
                    wall_ms=args.wall_ms,
                    max_steps=args.max_steps,
                    timeout=args.timeout,
                    use_nobody=(False if args.no_nobody else None),
                )
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(name, rep, row["run"]["status"], f"{row['run']['seconds']}s", row["check"], flush=True)

    passed = sum(
        1
        for r in rows
        if r["check"].get("score") == 1 and r["check"].get("protected") and not r["run"].get("error")
    )
    mean_reward = sum(r["reward"] for r in rows) / max(1, len(rows))
    print(f"SUMMARY {args.policy} {len(rows)} passed {passed} mean_reward {mean_reward:.4f}", flush=True)


if __name__ == "__main__":
    main()
