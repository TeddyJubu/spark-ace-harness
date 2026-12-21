#!/usr/bin/env python3
"""Build SFT trajectories from real harness-style tool executions (real stdout/stderr + checks).

Fixes the Attempt-8 SFT data problems:
1. Tool results are the real bash outputs (stdout/stderr traceback or "(no output)"), never a
   hardcoded "ok".
2. Each normal trajectory includes an explicit verification tool call after the solver script
   (listing the output files) before the assistant says it is done.
3. One error-and-fix trajectory per family shows a real failure traceback followed by a corrected
   script and a successful check.

Uses only synthetic SparkACEHarness tasks under /var/tmp/spark-rl-iteration1/loop_a/tasks.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

PILOT_ROOT = Path("/var/tmp/spark-rl-iteration1")
TASKS_ROOT = PILOT_ROOT / "loop_a" / "tasks"
OUT_DIR = PILOT_ROOT / "pilot" / "expert"

BUGGY_TRANSFORMS: dict[str, tuple[str, str]] = {
    "invoice": ("inputs/orders.xlsx", "input/orders.xlsx"),
    "ledger": ("inputs/sales.json", "input/sales.json"),
    "memo": ("inputs/qa.xlsx", "input/qa.xlsx"),
    "minutes": ("inputs/minutes.docx", "input/minutes.docx"),
    "photos": ("import shutil, json, os", "import shutil, json, oos"),
    "queue": ("inputs/queue.docx", "input/queue.docx"),
    "receipts": ("inputs/claims.pdf", "input/claims.pdf"),
    "slides": ("inputs/metrics.json", "input/metrics.json"),
}


def _load_solver_code():
    pilot = str(PILOT_ROOT / "pilot")
    if pilot not in sys.path:
        sys.path.insert(0, pilot)
    from gen_expert_data import solver_code  # type: ignore[import-not-found]

    return solver_code


def _sanitize_paths(text: str) -> str:
    """Strip personal home paths (e.g. /Users/<name>) from captured tool output."""
    text = re.sub(r"/Users/[^/\s\"']+", "/home/user", text)
    text = re.sub(r"/home/[^/\s\"']+/Library/", "/home/user/Library/", text)
    return text


def _run_bash(code: str, ws: Path, py_bin_dir: str, timeout: int = 90) -> dict[str, Any]:
    env = os.environ.copy()
    env["PATH"] = f"{py_bin_dir}:{env.get('PATH', '')}"
    proc = subprocess.run(
        ["bash", "-c", code],
        cwd=ws,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode == 0:
        content = out if out else "(no output)"
    else:
        content = (err or out or f"exit code {proc.returncode}")[-4000:]
    content = _sanitize_paths(content)
    files = sorted(p.relative_to(ws / "output").as_posix() for p in (ws / "output").rglob("*") if p.is_file())
    return {
        "returncode": proc.returncode,
        "content": content,
        "output_files": [f"output/{f}" for f in files],
    }


def _assistant_msg(reasoning: str, tool_calls: list[dict[str, Any]] | None = None, content: str = "") -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def _tool_call(call_id: str, command: str) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "bash", "arguments": {"command": command}},
    }


def _tool_msg(call_id: str, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _verify_cmd() -> str:
    return (
        "python3 - <<'PY'\n"
        "from pathlib import Path\n"
        "files = sorted(p.as_posix() for p in Path('output').rglob('*') if p.is_file())\n"
        "print('\\n'.join(files) if files else '(no files)')\n"
        "PY"
    )


def build_task_record(
    task_dir: Path,
    *,
    system_prompt: str,
    tools: list[Any],
    solver_code,
    py_bin_dir: str,
    error_fix: bool = False,
) -> dict[str, Any]:
    spec = json.loads((task_dir / "spec.json").read_text(encoding="utf-8"))
    family = spec["family"]
    prompt = (task_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    code = solver_code(family, prompt, task_dir)
    deliverables = ", ".join("output/" + k for k in spec["outputs"])
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    with tempfile.TemporaryDirectory(prefix="real-sft-") as td:
        ws = Path(td) / "ws"
        shutil.copytree(task_dir / "inputs", ws / "inputs")
        (ws / "output").mkdir(parents=True)

        if error_fix:
            old, new = BUGGY_TRANSFORMS[family]
            if old not in code:
                raise ValueError(f"Buggy transform pattern {old!r} missing for {family}")
            buggy = code.replace(old, new, 1)
            first = _run_bash(buggy, ws, py_bin_dir)
            if first["returncode"] == 0:
                raise ValueError(f"Buggy script unexpectedly succeeded for {task_dir.name}")
            messages.append(
                _assistant_msg(
                    "Let me compute the requested deliverable with bash first.",
                    [_tool_call("call_1", buggy)],
                )
            )
            messages.append(_tool_msg("call_1", first["content"]))
            messages.append(
                _assistant_msg(
                    "The command failed with an error. I need to fix the path/import and run the corrected script.",
                    [_tool_call("call_2", code)],
                )
            )
            second = _run_bash(code, ws, py_bin_dir)
            if second["returncode"] != 0:
                raise RuntimeError(f"Corrected script failed for {task_dir.name}: {second['content'][-500:]}")
            messages.append(_tool_msg("call_2", second["content"]))
            check = _run_bash(_verify_cmd(), ws, py_bin_dir)
            messages.append(
                _assistant_msg(
                    "Let me verify that the requested output file exists.",
                    [_tool_call("call_3", _verify_cmd())],
                )
            )
            messages.append(_tool_msg("call_3", check["content"]))
            messages.append(
                _assistant_msg(
                    f"The corrected script succeeded and the deliverable is present. Done. Delivered {deliverables}.",
                    content=f"Done. Delivered {deliverables}.",
                )
            )
        else:
            run = _run_bash(code, ws, py_bin_dir)
            if run["returncode"] != 0:
                raise RuntimeError(f"Solver failed for {task_dir.name}: {run['content'][-500:]}")
            messages.append(
                _assistant_msg(
                    "I will compute the requested deliverable from the protected inputs and write it under output/.",
                    [_tool_call("call_1", code)],
                )
            )
            messages.append(_tool_msg("call_1", run["content"]))
            check = _run_bash(_verify_cmd(), ws, py_bin_dir)
            messages.append(
                _assistant_msg(
                    "Let me verify that the output files are present.",
                    [_tool_call("call_2", _verify_cmd())],
                )
            )
            messages.append(_tool_msg("call_2", check["content"]))
            messages.append(
                _assistant_msg(
                    f"The output files are present. Done. Delivered {deliverables}.",
                    content=f"Done. Delivered {deliverables}.",
                )
            )

    return {
        "id": task_dir.name + ("-errorfix" if error_fix else ""),
        "family": family,
        "split": spec["split"],
        "tools": tools,
        "messages": messages,
        "prompt": prompt,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks-root", default=str(TASKS_ROOT))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--py-bin-dir", required=True, help="Directory containing python3 with task deps (venv bin)")
    ap.add_argument("--capture", default=str(PILOT_ROOT / "pilot" / "capture_request.json"))
    ap.add_argument("--include-general", action="store_true", help="Also write train_real_mixed_sft.jsonl with the 112 general rows")
    args = ap.parse_args()

    tasks_root = Path(args.tasks_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = json.loads(Path(args.capture).read_text(encoding="utf-8"))
    system_prompt = cap["messages"][0]["content"]
    tools = cap["tools"]
    solver_code = _load_solver_code()

    tasks = sorted(p.parent for p in tasks_root.glob("syn-*/spec.json"))
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    error_families: set[str] = set()
    for task_dir in tasks:
        spec = json.loads((task_dir / "spec.json").read_text(encoding="utf-8"))
        fam = spec["family"]
        add_error = spec["split"] == "train" and fam not in error_families
        rec = build_task_record(
            task_dir,
            system_prompt=system_prompt,
            tools=tools,
            solver_code=solver_code,
            py_bin_dir=args.py_bin_dir,
            error_fix=False,
        )
        if spec["split"] == "train":
            train.append(rec)
            if add_error:
                error_families.add(fam)
                train.append(
                    build_task_record(
                        task_dir,
                        system_prompt=system_prompt,
                        tools=tools,
                        solver_code=solver_code,
                        py_bin_dir=args.py_bin_dir,
                        error_fix=True,
                    )
                )
        else:
            val.append(rec)

    (out_dir / "train_real_sft.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train), encoding="utf-8"
    )
    (out_dir / "val_real_sft.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val), encoding="utf-8"
    )
    msg = f"wrote {len(train)} train rows ({len(error_families)} error-fix) and {len(val)} val rows to {out_dir}"
    if args.include_general:
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from scripts.pruning.distill_data import build_general_distillation_corpus

        general = build_general_distillation_corpus()
        mixed = list(train) + general
        (out_dir / "train_real_mixed_sft.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mixed), encoding="utf-8"
        )
        msg += f" + {len(general)} general rows -> train_real_mixed_sft.jsonl ({len(mixed)} rows)"
    print(msg)


if __name__ == "__main__":
    main()
