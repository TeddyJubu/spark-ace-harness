#!/usr/bin/env python3
"""Mac admin benchmark: runs the real SparkACEHarness engine on new Mac admin variants.

Tasks: 4 held-out families x 2 new variants + 4 trained families x 1 new variant = 12 tasks.
Each task builds a fresh sandbox workspace, runs bench_bridge.mjs against the configured
llama-server, and checks output files semantically against the reference solution.
"""

from __future__ import annotations

import argparse
import csv
import difflib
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


def _format_for_diff(suffix: str, data: bytes) -> list[str]:
    if suffix == ".zip":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                return [f"{n} ({zf.getinfo(n).file_size}B)" for n in sorted(zf.namelist())]
        except Exception as exc:
            return [f"<invalid zip: {exc}>"]
    text = data.decode("utf-8", errors="replace")
    if suffix == ".json":
        try:
            return json.dumps(json.loads(text), indent=2, sort_keys=True, ensure_ascii=False).splitlines()
        except Exception:
            return text.splitlines()
    return text.splitlines()


def _compare_output_file(rel: str, actual_path: Path, exp_bytes: bytes, exp_tmp: Path) -> dict[str, Any]:
    suffix = actual_path.suffix.lower()
    exp_lines = _format_for_diff(suffix, exp_bytes)
    if not actual_path.is_file():
        return {
            "status": "missing",
            "expected_bytes": len(exp_bytes),
            "actual_bytes": None,
            "expected_preview": "\n".join(exp_lines)[:4000],
            "actual_preview": None,
            "diff": f"missing file: {rel}",
        }
    act_bytes = actual_path.read_bytes()
    exp_tmp.parent.mkdir(parents=True, exist_ok=True)
    exp_tmp.write_bytes(exp_bytes)
    if _semantic_equal(actual_path, exp_tmp):
        return {
            "status": "match",
            "expected_bytes": len(exp_bytes),
            "actual_bytes": len(act_bytes),
        }
    act_lines = _format_for_diff(suffix, act_bytes)
    diff_lines = list(
        difflib.unified_diff(
            exp_lines,
            act_lines,
            fromfile=f"expected/{rel}",
            tofile=f"actual/{rel}",
            lineterm="",
        )
    )
    diff_text = "\n".join(diff_lines)
    if len(diff_text) > 12000:
        diff_text = diff_text[:12000] + "\n... [diff truncated]"
    return {
        "status": "wrong",
        "expected_bytes": len(exp_bytes),
        "actual_bytes": len(act_bytes),
        "expected_preview": "\n".join(exp_lines)[:4000],
        "actual_preview": "\n".join(act_lines)[:4000],
        "diff": diff_text or "semantic mismatch (no line diff)",
    }


def _salvage_runtime_trace(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Recover conversation messages and kernel session JSONL when bridge exits/times out early."""
    messages: list[dict[str, Any]] = []
    session_entries: list[dict[str, Any]] = []
    conv_root = root / "runtime-data" / "conversations"
    if not conv_root.is_dir():
        return messages, session_entries
    conv_dirs = sorted(p for p in conv_root.iterdir() if p.is_dir())
    if not conv_dirs:
        return messages, session_entries
    cdir = conv_dirs[-1]
    cjson = cdir / "conversation.json"
    if cjson.is_file():
        try:
            messages = json.loads(cjson.read_text(encoding="utf-8")).get("messages") or []
        except Exception:
            pass
    sjsonl = cdir / "sessions" / "conversation.jsonl"
    if sjsonl.is_file():
        for line in sjsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                session_entries.append(json.loads(line))
            except Exception:
                session_entries.append({"type": "parse_error", "raw": line[:2000]})
    return messages, session_entries


def extract_trace_summary(raw: dict[str, Any]) -> dict[str, Any]:
    """Parse kernel sessionEntries (or fallback messages) into structured per-step transcript + totals."""
    session_entries = raw.get("sessionEntries") or []
    steps: list[dict[str, Any]] = []
    tool_calls_by_id: dict[str, dict[str, Any]] = {}
    orphan_tool_results: list[dict[str, Any]] = []
    compactions: list[dict[str, Any]] = []
    stop_reasons: list[str] = []
    token_totals = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "total": 0}
    tool_call_count = 0
    tool_error_count = 0

    if session_entries:
        for entry in session_entries:
            etype = entry.get("type")
            if etype == "compaction":
                compactions.append({
                    "id": entry.get("id"),
                    "tokens_before": entry.get("tokensBefore"),
                    "first_kept_entry_id": entry.get("firstKeptEntryId"),
                    "summary": (entry.get("summary") or "")[:4000],
                })
                continue
            if etype != "message":
                continue
            msg = entry.get("message") or {}
            role = msg.get("role")
            if role == "assistant":
                thinking_parts: list[str] = []
                text_parts: list[str] = []
                step_tools: list[dict[str, Any]] = []
                content = msg.get("content")
                if isinstance(content, str):
                    text_parts.append(content)
                elif isinstance(content, list):
                    for blk in content:
                        if not isinstance(blk, dict):
                            continue
                        btype = blk.get("type")
                        if btype == "thinking":
                            thinking_parts.append(str(blk.get("thinking") or ""))
                        elif btype == "text":
                            text_parts.append(str(blk.get("text") or ""))
                        elif btype == "toolCall":
                            tc = {
                                "id": blk.get("id"),
                                "name": blk.get("name"),
                                "arguments": blk.get("arguments"),
                                "result": None,
                            }
                            step_tools.append(tc)
                            if tc["id"]:
                                tool_calls_by_id[str(tc["id"])] = tc
                            tool_call_count += 1
                stop_reason = msg.get("stopReason")
                if stop_reason is not None:
                    stop_reasons.append(str(stop_reason))
                usage = msg.get("usage") or {}
                in_tok = int(usage.get("input") or 0)
                out_tok = int(usage.get("output") or 0)
                cr_tok = int(usage.get("cacheRead") or 0)
                cw_tok = int(usage.get("cacheWrite") or 0)
                tot_tok = int(usage.get("totalTokens") or (in_tok + out_tok + cr_tok + cw_tok))
                token_totals["input"] += in_tok
                token_totals["output"] += out_tok
                token_totals["cache_read"] += cr_tok
                token_totals["cache_write"] += cw_tok
                token_totals["total"] += tot_tok
                steps.append({
                    "step": len(steps) + 1,
                    "timestamp": entry.get("timestamp") or msg.get("timestamp"),
                    "stop_reason": stop_reason,
                    "error_message": msg.get("errorMessage"),
                    "usage": {
                        "input": in_tok,
                        "output": out_tok,
                        "cache_read": cr_tok,
                        "cache_write": cw_tok,
                        "total": tot_tok,
                    },
                    "thinking": "\n".join(thinking_parts),
                    "text": "\n".join(text_parts),
                    "tool_calls": step_tools,
                })
            elif role == "toolResult":
                res_content = msg.get("content")
                if isinstance(res_content, list):
                    out_text = "\n".join(str(b.get("text") or "") for b in res_content if isinstance(b, dict) and b.get("type") == "text")
                else:
                    out_text = str(res_content or "")
                is_err = bool(msg.get("isError"))
                if is_err:
                    tool_error_count += 1
                res_obj = {
                    "tool_call_id": msg.get("toolCallId"),
                    "tool_name": msg.get("toolName"),
                    "is_error": is_err,
                    "output": out_text,
                }
                tc = tool_calls_by_id.get(str(msg.get("toolCallId") or ""))
                if tc is not None:
                    tc["result"] = res_obj
                else:
                    orphan_tool_results.append(res_obj)
    else:
        for msg in raw.get("messages") or []:
            if msg.get("role") != "assistant":
                continue
            thinking_parts = []
            text_parts = []
            step_tools = []
            for part in msg.get("parts") or []:
                ptype = part.get("type")
                if ptype == "reasoning":
                    thinking_parts.append(str(part.get("text") or ""))
                elif ptype == "text":
                    text_parts.append(str(part.get("text") or ""))
                elif ptype == "tool":
                    is_err = part.get("status") == "failed"
                    if is_err:
                        tool_error_count += 1
                    tool_call_count += 1
                    step_tools.append({
                        "id": part.get("id"),
                        "name": part.get("name"),
                        "arguments": part.get("input"),
                        "result": {
                            "tool_call_id": part.get("id"),
                            "tool_name": part.get("name"),
                            "is_error": is_err,
                            "status": part.get("status"),
                            "output": str(part.get("summary") or ""),
                        },
                    })
                elif ptype == "context-compaction":
                    compactions.append({
                        "id": part.get("id"),
                        "status": part.get("status"),
                        "tokens_before": part.get("tokensBefore"),
                        "tokens_after": part.get("tokensAfter"),
                        "summary": str(part.get("text") or "")[:4000],
                    })
            usage = msg.get("usage") or {}
            in_tok = int(usage.get("inputTokens") or 0)
            out_tok = int(usage.get("outputTokens") or 0)
            cr_tok = int(usage.get("cacheReadTokens") or 0)
            cw_tok = int(usage.get("cacheWriteTokens") or 0)
            tot_tok = int(usage.get("totalTokens") or (in_tok + out_tok))
            token_totals["input"] += in_tok
            token_totals["output"] += out_tok
            token_totals["cache_read"] += cr_tok
            token_totals["cache_write"] += cw_tok
            token_totals["total"] += tot_tok
            steps.append({
                "step": len(steps) + 1,
                "timestamp": msg.get("createdAt"),
                "stop_reason": None,
                "error_message": None,
                "usage": {
                    "input": in_tok,
                    "output": out_tok,
                    "cache_read": cr_tok,
                    "cache_write": cw_tok,
                    "total": tot_tok,
                },
                "thinking": "\n".join(thinking_parts),
                "text": "\n".join(text_parts),
                "tool_calls": step_tools,
            })

    return {
        "step_count": len(steps),
        "tool_call_count": tool_call_count,
        "tool_error_count": tool_error_count,
        "compaction_count": len(compactions),
        "stop_reasons": stop_reasons,
        "token_totals": token_totals,
        "steps": steps,
        "compactions": compactions,
        "orphan_tool_results": orphan_tool_results,
    }


def run_task(
    spec: dict[str, Any],
    policy: str,
    *,
    bridge_path: Path,
    wall_ms: int,
    max_steps: int,
    timeout: int,
    trace_dir: Path | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mac-bench-") as td:
        root = Path(td)
        ws = root / "work"
        shutil.copytree(spec["inputs_dir"], ws / "inputs", symlinks=True)
        (ws / "output").mkdir(parents=True)
        before = _inputs_hashes(ws)
        record = root / "trace.json"
        env = os.environ.copy()
        for k in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"):
            env.pop(k, None)
        env.update({
            "HOME": str(root),
            "PYTHONNOUSERSITE": "1",
            "SPARK_WALL_MS": str(wall_ms),
            "SPARK_MAX_STEPS": str(max_steps),
            "SPARK_MAX_TOKENS": "300000",
        })
        start = time.monotonic()
        raw: dict[str, Any] = {}
        bridge_stderr = ""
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
                out, err = proc.communicate()
                bridge_stderr = (err or out or "")[-4000:]
                raise
            bridge_stderr = (err or "")[-4000:]
            code = proc.returncode
            if code != 0:
                raise RuntimeError(f"bridge exit {code}: {(err or out or '')[-600:]}")
            raw = json.loads(record.read_text(encoding="utf-8"))
        except subprocess.TimeoutExpired:
            msgs, sentries = _salvage_runtime_trace(root)
            raw = {"status": "timeout", "error": None, "messages": msgs, "sessionEntries": sentries}
        except Exception as exc:
            msgs, sentries = _salvage_runtime_trace(root)
            raw = {"status": "failed", "error": str(exc), "messages": msgs, "sessionEntries": sentries}
        seconds = round(time.monotonic() - start, 2)
        after = _inputs_hashes(ws)
        protected = before == after
        expected = spec["expected"]
        actual_files = sorted(p.relative_to(ws).as_posix() for p in (ws / "output").rglob("*") if p.is_file())
        extra_files = [rel for rel in actual_files if rel not in expected]
        missing = []
        wrong = []
        diffs: dict[str, dict[str, Any]] = {}
        for rel, exp_bytes in expected.items():
            p = ws / rel
            exp_tmp = root / "expected" / rel
            cmp_res = _compare_output_file(rel, p, exp_bytes, exp_tmp)
            diffs[rel] = cmp_res
            if cmp_res["status"] == "missing":
                missing.append(rel)
            elif cmp_res["status"] == "wrong":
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

        summary = extract_trace_summary(raw)
        row: dict[str, Any] = {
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
            "steps": summary["step_count"],
            "tool_calls": summary["tool_call_count"],
            "tool_errors": summary["tool_error_count"],
            "stop_reasons": summary["stop_reasons"],
            "token_totals": summary["token_totals"],
        }
        if trace_dir is not None:
            t_out = Path(trace_dir) / policy / f"{spec['id']}.json"
            t_out.parent.mkdir(parents=True, exist_ok=True)
            trace_payload = {
                "id": spec["id"],
                "family": spec["family"],
                "policy": policy,
                "prompt": spec["prompt"],
                "status": row["status"],
                "error": row["error"],
                "seconds": seconds,
                "passed": passed,
                "reason": reason,
                "protected": protected,
                "limits": raw.get("limits") or {"wallMs": wall_ms, "steps": max_steps, "timeout": timeout},
                "run_finished": raw.get("runFinished"),
                "phases": raw.get("phases") or [],
                "interactions": raw.get("interactions") or [],
                "gateway_warnings": raw.get("gatewayWarnings") or [],
                "bridge_stderr": bridge_stderr,
                "summary": {k: v for k, v in summary.items() if k != "steps"},
                "steps": summary["steps"],
                "verifier": {
                    "expected_files": sorted(expected.keys()),
                    "actual_files": actual_files,
                    "extra_files": extra_files,
                    "missing": missing,
                    "wrong": wrong,
                    "protected": protected,
                    "passed": passed,
                    "reason": reason,
                    "diffs": diffs,
                },
                "messages": raw.get("messages") or [],
                "session_entries": raw.get("sessionEntries") or [],
            }
            t_out.write_text(json.dumps(trace_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            row["trace_path"] = str(t_out)
        return row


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
    ap.add_argument("--tasks", default="", help="Optional comma-separated family-seed filter (e.g. log_rotation-500,json_merge-500)")
    ap.add_argument("--trace-dir", default="", help="Optional directory to write full per-task trace + verifier diff JSONs")
    args = ap.parse_args()

    specs = BENCH_SPECS
    if args.family:
        specs = [s for s in specs if s[0] == args.family]
    if args.tasks:
        wanted = {t.strip().removeprefix("bench-") for t in args.tasks.split(",") if t.strip()}
        specs = [s for s in specs if f"{s[0]}-{s[1]}" in wanted]
    specs = specs[: args.limit]
    trace_dir = Path(args.trace_dir).expanduser().resolve() if args.trace_dir else None
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out_path.open("w", encoding="utf-8") as f:
        for family, seed in specs:
            spec = build_task(family, seed)
            try:
                row = run_task(
                    spec,
                    args.policy,
                    bridge_path=Path(args.bridge),
                    wall_ms=args.wall_ms,
                    max_steps=args.max_steps,
                    timeout=args.timeout,
                    trace_dir=trace_dir,
                )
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
