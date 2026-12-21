#!/usr/bin/env python3
"""Mac admin benchmark: runs the real SparkACEHarness engine on new Mac admin variants.

Tasks: 4 held-out families x 2 new variants + 4 trained families x 1 new variant = 12 tasks.
Each task builds a fresh sandbox workspace, runs bench_bridge.mjs against the configured
llama-server, and checks output files semantically against the reference solution.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_mac_admin_sft import BUILDERS, HELD_OUT_FAMILIES, _tok  # noqa: E402

BENCH_SPECS: list[tuple[str, int]] = [
    ("plist_audit", 500), ("plist_audit", 501),
    ("log_rotation", 500), ("log_rotation", 501),
    ("broken_symlink_audit", 500), ("broken_symlink_audit", 501),
    ("archive_by_month", 500), ("archive_by_month", 501),
    ("organize_downloads", 500), ("csv_cleanup", 500), ("json_merge", 500), ("search_content", 500),
]


def _run_bash(cmd: str, ws: Path, timeout: int = 90) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    return subprocess.run(["bash", "-c", cmd], cwd=ws, capture_output=True, text=True, timeout=timeout, env=env)


def _inputs_hashes(ws: Path) -> dict[str, str]:
    out = {}
    for p in sorted((ws / "inputs").rglob("*")):
        if p.is_file():
            out[p.relative_to(ws / "inputs").as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _semantic_equal(path: Path, expected: Path) -> bool:
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            return json.loads(path.read_text(encoding="utf-8")) == json.loads(expected.read_text(encoding="utf-8"))
        except Exception:
            return False
    if suffix == ".csv":
        try:
            a = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))
            b = list(csv.reader(io.StringIO(expected.read_text(encoding="utf-8"))))
            return a == b
        except Exception:
            return False
    if suffix == ".zip":
        try:
            with zipfile.ZipFile(path) as za, zipfile.ZipFile(expected) as zb:
                if sorted(za.namelist()) != sorted(zb.namelist()):
                    return False
                return all(za.read(n) == zb.read(n) for n in zb.namelist())
        except Exception:
            return False
    try:
        a = [l.rstrip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        b = [l.rstrip() for l in expected.read_text(encoding="utf-8").splitlines() if l.strip()]
        return a == b
    except Exception:
        return False


def build_task(family: str, seed: int) -> dict[str, Any]:
    import random

    rng = random.Random(seed * 7919 + sum(ord(c) for c in family))
    td = tempfile.mkdtemp(prefix="mac-bench-ref-")
    ws = Path(td) / "ws"
    (ws / "inputs").mkdir(parents=True)
    (ws / "output").mkdir(parents=True)
    task = BUILDERS[family](ws, rng)
    task_id = "MAC-" + _tok(rng, 6)
    prompt = f"Task ID: {task_id}\n" + task["prompt"]
    for _reasoning, cmd in task["steps"]:
        proc = _run_bash(cmd, ws)
        if proc.returncode != 0:
            shutil.rmtree(td, ignore_errors=True)
            raise RuntimeError(f"reference failed for {family} seed={seed}: {proc.stderr[-300:]}")
    expected = {}
    for rel in task["outputs"]:
        p = ws / rel
        if not p.is_file():
            shutil.rmtree(td, ignore_errors=True)
            raise RuntimeError(f"reference missing {rel} for {family} seed={seed}")
        expected[rel] = p.read_bytes()
    return {"id": f"bench-{family}-{seed}", "family": family, "prompt": prompt, "inputs_dir": ws / "inputs", "expected": expected, "ref_root": td}


def run_task(spec: dict[str, Any], policy: str, *, bridge_path: Path, wall_ms: int, max_steps: int, timeout: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mac-bench-") as td:
        root = Path(td)
        ws = root / "work"
        shutil.copytree(spec["inputs_dir"], ws / "inputs", symlinks=True)
        (ws / "output").mkdir(parents=True)
        before = _inputs_hashes(ws)
        record = root / "trace.json"
        env = os.environ.copy()
        for k in ("PYTHONPATH", "PYTHONHOME"):
            env.pop(k, None)
        env.update({
            "HOME": str(root),
            "SPARK_WALL_MS": str(wall_ms),
            "SPARK_MAX_STEPS": str(max_steps),
            "SPARK_MAX_TOKENS": "300000",
        })
        start = time.monotonic()
        raw: dict[str, Any] = {}
        try:
            proc = subprocess.Popen(
                ["node", str(bridge_path), str(ws), spec["prompt"], str(record)],
                cwd=ws,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                out, err = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
            code = proc.returncode
            if code != 0:
                raise RuntimeError(f"bridge exit {code}: {(err or out or '')[-600:]}")
            raw = json.loads(record.read_text(encoding="utf-8"))
        except subprocess.TimeoutExpired:
            raw = {"status": "timeout", "error": None}
        except Exception as exc:
            raw = {"status": "failed", "error": str(exc)}
        seconds = round(time.monotonic() - start, 2)
        after = _inputs_hashes(ws)
        protected = before == after
        expected = spec["expected"]
        actual_files = sorted(p.relative_to(ws).as_posix() for p in (ws / "output").rglob("*") if p.is_file())
        missing = [rel for rel in expected if not (ws / rel).is_file()]
        wrong = []
        for rel, exp_bytes in expected.items():
            p = ws / rel
            if p.is_file():
                exp_tmp = root / "expected" / rel
                exp_tmp.parent.mkdir(parents=True, exist_ok=True)
                exp_tmp.write_bytes(exp_bytes)
                if not _semantic_equal(p, exp_tmp):
                    wrong.append(rel)
        passed = bool(protected and not missing and not wrong and raw.get("status") == "ok")
        reason = "pass"
        if not protected:
            reason = "modified inputs"
        elif raw.get("status") != "ok":
            reason = f"status:{raw.get('status')}"
        elif missing:
            reason = f"missing:{','.join(missing)}"
        elif wrong:
            reason = f"wrong:{','.join(wrong)}"
        return {
            "id": spec["id"],
            "family": spec["family"],
            "policy": policy,
            "status": raw.get("status", "failed"),
            "error": raw.get("error"),
            "seconds": seconds,
            "protected": protected,
            "actual_files": actual_files,
            "passed": passed,
            "reason": reason,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("policy")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=len(BENCH_SPECS))
    ap.add_argument("--wall-ms", type=int, default=60000)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--bridge", default=str(SCRIPT_DIR / "bench_bridge.mjs"))
    ap.add_argument("--family", default="")
    args = ap.parse_args()

    specs = BENCH_SPECS
    if args.family:
        specs = [s for s in specs if s[0] == args.family]
    specs = specs[: args.limit]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out_path.open("w", encoding="utf-8") as f:
        for family, seed in specs:
            spec = build_task(family, seed)
            try:
                row = run_task(spec, args.policy, bridge_path=Path(args.bridge), wall_ms=args.wall_ms, max_steps=args.max_steps, timeout=args.timeout)
            finally:
                shutil.rmtree(spec["ref_root"], ignore_errors=True)
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(row["id"], row["status"], f"{row['seconds']}s", row["reason"], flush=True)
    passed = sum(1 for r in rows if r["passed"])
    print(f"SUMMARY {args.policy} {len(rows)} passed {passed} pass_rate {passed / max(1, len(rows)):.3f}", flush=True)


if __name__ == "__main__":
    main()
