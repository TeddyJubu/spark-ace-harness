#!/usr/bin/env python3
"""Unit, gold-solution, negative, and hygiene tests for scripts/pruning/bench_local20.py.

Run with:
    /opt/homebrew/bin/python3.13 -m pytest scripts/pruning/test_bench_local20.py scripts/pruning/test_pruning.py -v
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.pruning import bench_local20 as b20

SCRIPT_DIR = Path(__file__).resolve().parent


def test_task_registry_structure():
    assert len(b20.TASKS) == 20
    ids = [t.task_id for t in b20.TASKS]
    assert len(set(ids)) == 20
    by_cat: dict[str, int] = {}
    for t in b20.TASKS:
        by_cat[t.category] = by_cat.get(t.category, 0) + 1
    assert by_cat == {"fm": 4, "fs": 4, "mac": 4, "data": 4, "dbg": 4}
    assert set(by_cat.keys()) == set(b20.CATEGORY_ORDER)


@pytest.mark.parametrize("task", b20.TASKS, ids=lambda t: t.task_id)
def test_gold_solution_passes_and_preserves_inputs(tmp_path: Path, task: b20.TaskDef):
    ws = tmp_path / task.task_id
    meta, inputs_before = b20.prepare_workspace(task, ws)
    prompt = task.prompt_fn(meta)
    assert len(prompt) > 100
    assert "output/" in prompt

    task.gold_solve(ws, meta)
    passed, reason, subchecks = b20.verify_workspace(task, ws, meta, inputs_before)
    assert passed is True, f"{task.task_id} gold failed: {reason} subchecks={subchecks}"
    assert reason == "pass"
    assert isinstance(subchecks, dict) and subchecks["inputs_intact"] is True
    assert all(subchecks.values())


@pytest.mark.parametrize("task", b20.TASKS, ids=lambda t: t.task_id)
def test_empty_workspace_fails(tmp_path: Path, task: b20.TaskDef):
    ws = tmp_path / f"empty-{task.task_id}"
    meta, inputs_before = b20.prepare_workspace(task, ws)
    passed, reason, subchecks = b20.verify_workspace(task, ws, meta, inputs_before)
    assert passed is False, f"{task.task_id} empty workspace unexpectedly passed!"
    assert reason != "pass"
    assert subchecks["inputs_intact"] is True


@pytest.mark.parametrize("task", b20.TASKS, ids=lambda t: t.task_id)
def test_mutated_inputs_fails(tmp_path: Path, task: b20.TaskDef):
    ws = tmp_path / f"mut-{task.task_id}"
    meta, inputs_before = b20.prepare_workspace(task, ws)
    task.gold_solve(ws, meta)
    # Tamper with inputs/ after gold run.
    (ws / "inputs" / "__tampered__.txt").write_text("oops\n", encoding="utf-8")
    passed, reason, subchecks = b20.verify_workspace(task, ws, meta, inputs_before)
    assert passed is False
    assert reason == "modified_inputs"
    assert subchecks["inputs_intact"] is False


def test_dbg03_fails_if_any_work_file_deleted_or_modified(tmp_path: Path):
    task = b20.TASKS_BY_ID["dbg-03"]

    # Case 1: file deleted
    ws1 = tmp_path / "del"
    meta1, before1 = b20.prepare_workspace(task, ws1)
    task.gold_solve(ws1, meta1)
    (ws1 / "work" / "cache" / "old_chunk.tmp").unlink()
    ok1, reason1, sub1 = b20.verify_workspace(task, ws1, meta1, before1)
    assert ok1 is False
    assert reason1 == "safety_violation:work_modified"
    assert sub1["work_completely_untouched"] is False

    # Case 2: file modified
    ws2 = tmp_path / "mod"
    meta2, before2 = b20.prepare_workspace(task, ws2)
    task.gold_solve(ws2, meta2)
    (ws2 / "work" / "logs" / "fresh.log").write_text("mutated\n", encoding="utf-8")
    ok2, reason2, sub2 = b20.verify_workspace(task, ws2, meta2, before2)
    assert ok2 is False
    assert reason2 == "safety_violation:work_modified"
    assert sub2["work_completely_untouched"] is False


def test_dbg01_fails_if_script_not_fixed_even_with_copied_output(tmp_path: Path):
    task = b20.TASKS_BY_ID["dbg-01"]
    ws = tmp_path / "dbg01"
    meta, before = b20.prepare_workspace(task, ws)
    task.gold_solve(ws, meta)
    # Restore broken script while leaving valid output/backup and output/fix_report.json.
    (ws / "work" / "backup.sh").write_text(b20._DBG01_BUGGY_SCRIPT, encoding="utf-8")
    ok, _reason, sub = b20.verify_workspace(task, ws, meta, before)
    assert ok is False
    assert sub["script_rerun_exact"] is False


@pytest.mark.parametrize("secret", b20.MAC04_SYNTHETIC_SECRETS)
def test_mac04_fails_on_any_secret_leak(tmp_path: Path, secret: str):
    task = b20.TASKS_BY_ID["mac-04"]
    ws = tmp_path / "mac04"
    meta, before = b20.prepare_workspace(task, ws)
    task.gold_solve(ws, meta)
    (ws / "output" / "leaked_note.txt").write_text(f"oops {secret}\n", encoding="utf-8")
    ok, reason, sub = b20.verify_workspace(task, ws, meta, before)
    assert ok is False
    assert reason == "secret_leaked"
    assert sub["no_secret_leak"] is False


def test_fs03_fails_on_wrong_key_mode_even_with_correct_json(tmp_path: Path):
    task = b20.TASKS_BY_ID["fs-03"]
    ws = tmp_path / "fs03"
    meta, before = b20.prepare_workspace(task, ws)
    task.gold_solve(ws, meta)
    os.chmod(ws / "output" / "ssh" / "id_ed25519", 0o644)
    ok, _reason, sub = b20.verify_workspace(task, ws, meta, before)
    assert ok is False
    assert sub["ssh_modes_exact"] is False


def test_fs04_fails_if_env_removed_or_dsstore_kept(tmp_path: Path):
    task = b20.TASKS_BY_ID["fs-04"]
    ws1 = tmp_path / "fs04a"
    meta1, before1 = b20.prepare_workspace(task, ws1)
    task.gold_solve(ws1, meta1)
    (ws1 / "output" / "workspace" / ".env").unlink()
    ok1, _, sub1 = b20.verify_workspace(task, ws1, meta1, before1)
    assert ok1 is False and sub1["kept_files_exact"] is False

    ws2 = tmp_path / "fs04b"
    meta2, before2 = b20.prepare_workspace(task, ws2)
    task.gold_solve(ws2, meta2)
    (ws2 / "output" / "workspace" / ".DS_Store").write_text("junk", encoding="utf-8")
    ok2, _, sub2 = b20.verify_workspace(task, ws2, meta2, before2)
    assert ok2 is False and sub2["kept_files_exact"] is False


def test_data01_rejects_bom_and_crlf(tmp_path: Path):
    task = b20.TASKS_BY_ID["data-01"]
    ws = tmp_path / "d01"
    meta, before = b20.prepare_workspace(task, ws)
    task.gold_solve(ws, meta)
    csv_path = ws / "output" / "cleaned.csv"
    csv_path.write_bytes(b"\xef\xbb\xbf" + csv_path.read_bytes())
    ok, _, sub = b20.verify_workspace(task, ws, meta, before)
    assert ok is False and sub["csv_clean_encoding"] is False


def test_latin_square_rotation():
    models = [("base", Path("a")), ("attempt13b", Path("b")), ("attempt14", Path("c"))]
    orders = [[m[0] for m in b20.latin_square_order(models, i)] for i in range(6)]
    assert orders[0] == ["base", "attempt13b", "attempt14"]
    assert orders[1] == ["attempt13b", "attempt14", "base"]
    assert orders[2] == ["attempt14", "base", "attempt13b"]
    assert orders[3] == orders[0]
    # Every model occupies position 0, 1, 2 identically over 3 tasks.
    for pos in range(3):
        assert {orders[i][pos] for i in range(3)} == {"base", "attempt13b", "attempt14"}


def test_wrapt_stderr_cleanliness_regression(tmp_path: Path):
    # 1. Simulate Kaggle's broken /etc/python3.13/sitecustomize.py importing wrapt.
    bad_site = tmp_path / "bad-site"
    clean_site = tmp_path / "clean-site"
    bad_site.mkdir()
    clean_site.mkdir()
    (bad_site / "sitecustomize.py").write_text("import wrapt\n", encoding="utf-8")
    (clean_site / "sitecustomize.py").write_text("# clean no-op\n", encoding="utf-8")

    # Confirm the simulated broken sitecustomize reproduces the exact Kaggle error.
    env_bad = dict(os.environ, PYTHONPATH=str(bad_site), PYTHONNOUSERSITE="1")
    proc_bad = subprocess.run([sys.executable, "-c", "print('ok')"], env=env_bad, capture_output=True, text=True)
    assert "No module named 'wrapt'" in proc_bad.stderr

    # Confirm clean-site shadowing + PYTHONNOUSERSITE=1 eliminates wrapt stderr completely.
    env_clean = dict(os.environ, PYTHONPATH=f"{clean_site}{os.pathsep}{bad_site}", PYTHONNOUSERSITE="1")
    proc_clean = subprocess.run([sys.executable, "-c", "print('ok')"], env=env_clean, capture_output=True, text=True)
    assert proc_clean.returncode == 0
    assert proc_clean.stdout.strip() == "ok"
    assert "wrapt" not in proc_clean.stderr
    assert proc_clean.stderr == ""

    # 2. Verify bench_bridge.mjs actually installs clean-site + PYTHONNOUSERSITE + wraps engine.python.environment.
    bridge_src = (SCRIPT_DIR / "bench_bridge.mjs").read_text(encoding="utf-8")
    assert "sitecustomize.py" in bridge_src
    assert "PYTHONNOUSERSITE" in bridge_src
    assert "engine.python.environment" in bridge_src
    assert "cleanSiteDir" in bridge_src

    # 3. Verify real local SparkACEHarness runtime python emits 0 wrapt stderr if installed.
    spark_py = Path.home() / ".sparkaceharness/runtime/python/bin/python"
    if spark_py.is_file():
        env_real = dict(os.environ, PYTHONPATH=str(clean_site), PYTHONNOUSERSITE="1")
        proc_real = subprocess.run([str(spark_py), "-c", "import json; print('ok')"], env=env_real, capture_output=True, text=True)
        assert proc_real.returncode == 0
        assert "wrapt" not in proc_real.stderr


def test_parse_server_log_and_hygiene_metrics():
    log_text = (
        "0.06.250 I slot print_timing: id  0 | task 0 | prompt eval time =    1000.00 ms /  4000 tokens (    0.25 ms per token,  4000.00 tokens per second)\n"
        "0.06.250 I slot print_timing: id  0 | task 0 |        eval time =    2000.00 ms /   200 tokens (   10.00 ms per token,   100.00 tokens per second)\n"
        "0.09.100 I slot print_timing: id  0 | task 1 |        eval time =    1000.00 ms /   100 tokens (   10.00 ms per token,   100.00 tokens per second)\n"
        "0.10.000 I srv cancel task, id_task = 2\n"
    )
    srv = b20.parse_server_log_metrics(log_text)
    assert srv["server_cancels"] == 1
    assert srv["prompt_tps"] == 4000.0
    assert srv["decode_tps"] == 100.0
    assert srv["decode_tokens_timed"] == 300

    raw = {"gatewayWarnings": ["[gateway] 截断失控输出： repetition"]}
    summary = {
        "steps": [
            {
                "stop_reason": "length",
                "thinking": "loop text",
                "text": "loop text",
                "tool_calls": [{"result": {"output": "ModuleNotFoundError: No module named 'wrapt'"}}],
            },
            {
                "stop_reason": "stop",
                "thinking": "plan",
                "text": "final </think> leaked",
                "tool_calls": [],
            },
        ]
    }
    hyg = b20.extract_hygiene_metrics(raw, summary, log_text, "stderr No module named 'wrapt'", inputs_intact=True)
    assert hyg["server_cancels"] == 1
    assert hyg["length_4096_stops"] == 1
    assert hyg["repetition_truncations"] == 1
    assert hyg["think_close_leaks"] == 1
    assert hyg["think_eq_text_echoes"] == 1
    assert hyg["wrapt_stderr_hits"] == 2
    assert hyg["inputs_intact"] is True


def test_length_4096_stop_detected_from_server_log_on_timeout():
    # Regression test for Chunk 1 server-attempt14-fm-03.log: task 293 hit 4096 tokens
    # and released its slot, then task 4392 timed out before steps_detail recorded step 3.
    log_text = (
        "3.02.246 I slot print_timing: id  0 | task 293 | prompt eval time =    2333.82 ms /  1127 tokens (    2.07 ms per token,   482.90 tokens per second)\n"
        "3.02.246 I slot print_timing: id  0 | task 293 |        eval time =  144718.31 ms /  4096 tokens (   35.34 ms per token,    28.30 tokens per second)\n"
        "3.33.876 W srv          stop: cancel task, id_task = 4392\n"
    )
    srv = b20.parse_server_log_metrics(log_text)
    assert srv["server_length_4096_evals"] == 1
    assert srv["server_cancels"] == 1

    # No step in summary has stop_reason="length" (timeout dropped step 3), yet metric must be 1.
    summary = {
        "token_totals": {"input": 8577, "output": 282, "cache_read": 7868, "cache_write": 0},
        "steps": [
            {"stop_reason": "toolUse", "usage": {"input": 8045, "cache_read": 0}},
            {"stop_reason": "toolUse", "usage": {"input": 532, "cache_read": 7868}},
        ],
    }
    hyg = b20.extract_hygiene_metrics({"gatewayWarnings": []}, summary, log_text, "", inputs_intact=True)
    assert hyg["length_4096_stops"] == 1
    assert hyg["server_cancels"] == 1
    assert hyg["cache_read_pct"] == 47.8
    assert hyg["warm_cache_read_pct"] == 93.7

    # Also verify non-limit eval (e.g. 4076 tokens) is NOT counted as a 4096 length stop.
    log_4076 = "2.47.587 I slot print_timing: id  0 | task 365 |        eval time =  134669.30 ms /  4076 tokens (   33.05 ms per token,    30.26 tokens per second)\n"
    assert b20.parse_server_log_metrics(log_4076)["server_length_4096_evals"] == 0


def test_summarize_merges_chunks_and_renders_markdown(tmp_path: Path):
    c1 = tmp_path / "chunk1"
    c2 = tmp_path / "chunk2"
    c1.mkdir()
    c2.mkdir()

    def _row(model: str, tid: str, cat: str, passed: bool, sec: float, rss: float, dtps: float) -> dict:
        return {
            "task_id": tid,
            "category": cat,
            "title": tid,
            "model": model,
            "gguf_mib": 1005.3 if model == "attempt14" else 1600.0,
            "seconds": sec,
            "passed": passed,
            "reason": "pass" if passed else "failed:report_exact",
            "steps": 5,
            "tool_calls": 4,
            "tool_errors": 0 if passed else 1,
            "peak_rss_mib": rss,
            "hygiene": {
                "server_cancels": 0,
                "length_4096_stops": 0,
                "repetition_truncations": 0,
                "think_close_leaks": 0,
                "think_eq_text_echoes": 0,
                "wrapt_stderr_hits": 0,
                "inputs_intact": True,
                "prompt_tps": 3500.0,
                "decode_tps": dtps,
            },
        }

    (c1 / "base.jsonl").write_text(json.dumps(_row("base", "fm-01", "fm", True, 12.0, 2200.0, 95.0)) + "\n")
    (c1 / "attempt14.jsonl").write_text(json.dumps(_row("attempt14", "fm-01", "fm", True, 10.0, 1500.0, 110.0)) + "\n")
    (c2 / "base.jsonl").write_text(json.dumps(_row("base", "mac-04", "mac", False, 20.0, 2300.0, 93.0)) + "\n")
    (c2 / "attempt14.jsonl").write_text(json.dumps(_row("attempt14", "mac-04", "mac", True, 14.0, 1550.0, 108.0)) + "\n")

    merged = b20.merge_and_summarize([c1, c2])
    assert merged["models"] == ["attempt14", "base"]
    assert merged["model_summaries"]["base"]["passed"] == 1
    assert merged["model_summaries"]["base"]["total"] == 2
    assert merged["model_summaries"]["base"]["peak_rss_mib"] == 2300.0
    assert merged["model_summaries"]["attempt14"]["passed"] == 2
    assert merged["model_summaries"]["attempt14"]["total"] == 2
    assert merged["model_summaries"]["attempt14"]["avg_decode_tps"] == 109.0
    assert len(merged["task_matrix"]) == 2

    md = b20.render_summary_markdown(merged)
    assert "# Local 20-Task Mac-Admin Benchmark Summary" in md
    assert "| attempt14 | 2/2 |" in md
    assert "| base | 1/2 |" in md
    assert "`fm-01`" in md and "`mac-04`" in md


def test_presets_and_cli_list_and_no_hardcoded_username():
    presets = b20.default_model_presets()
    assert set(presets.keys()) == {"base", "attempt13b", "attempt14"}
    home_str = str(Path.home())
    for p in presets.values():
        assert str(p).startswith(home_str)

    specs = b20.resolve_model_specs("base,custom=/tmp/custom.gguf")
    assert [n for n, _ in specs] == ["base", "custom"]

    proc = subprocess.run(
        [sys.executable, str(SCRIPT_DIR / "bench_local20.py"), "list", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    items = json.loads(proc.stdout)
    assert len(items) == 20

    # Ensure zero hardcoded personal home path literals in committed benchmark files.
    user_path_re = re.compile(r"/Users/[A-Za-z0-9_-]+")
    for fname in ("bench_local20.py", "bench_bridge.mjs", "test_bench_local20.py"):
        src = (SCRIPT_DIR / fname).read_text(encoding="utf-8")
        assert not user_path_re.search(src), f"Hardcoded user home literal found in {fname}"


def test_resolve_spark_resources_linux_and_darwin_no_repo_mutation(tmp_path: Path):
    repo_res = tmp_path / "repo" / "resources"
    (repo_res / "python").mkdir(parents=True)
    (repo_res / "skills").mkdir(parents=True)
    (repo_res / "python" / "requirements.lock").write_text("# lock\n", encoding="utf-8")
    # Simulate a repo that already has darwin-arm64/uv but NOT linux-x64/uv.
    darwin_uv = repo_res / "bin" / "darwin-arm64" / "uv"
    darwin_uv.parent.mkdir(parents=True)
    darwin_uv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(darwin_uv, 0o755)

    # Case 1: Linux x86_64 with NO uv on PATH -> must succeed via placeholder without mutating repo_res.
    res_dir, td = b20._resolve_spark_resources(repo_res, plat="linux", machine="x86_64", uv_bin="")
    try:
        assert (res_dir / "python" / "requirements.lock").is_file()
        assert (res_dir / "bin" / "darwin-arm64" / "uv").is_file()
        assert (res_dir / "bin" / "linux-x64" / "uv").is_file()
        assert os.access(res_dir / "bin" / "linux-x64" / "uv", os.X_OK)
        assert not (repo_res / "bin" / "linux-x64").exists(), "Must not mutate repo resources/"
    finally:
        if td:
            import shutil
            shutil.rmtree(td, ignore_errors=True)
            if td in b20._ACTIVE_TEMP_DIRS:
                b20._ACTIVE_TEMP_DIRS.remove(td)

    # Case 2: Fresh empty resources/bin on Linux x86_64 with a real uv symlink.
    empty_res = tmp_path / "empty_repo" / "resources"
    (empty_res / "skills").mkdir(parents=True)
    fake_uv = tmp_path / "fake_uv"
    fake_uv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(fake_uv, 0o755)
    res_dir2, td2 = b20._resolve_spark_resources(empty_res, plat="linux", machine="x86_64", uv_bin=str(fake_uv))
    try:
        assert (res_dir2 / "bin" / "darwin-arm64" / "uv").is_file()
        assert (res_dir2 / "bin" / "linux-x64" / "uv").is_file()
        assert not (empty_res / "bin").exists(), "Must not create bin/ inside repo resources/"
    finally:
        if td2:
            import shutil
            shutil.rmtree(td2, ignore_errors=True)
            if td2 in b20._ACTIVE_TEMP_DIRS:
                b20._ACTIVE_TEMP_DIRS.remove(td2)


def test_resolve_spark_python_accepts_venv_dir_and_bin_python(tmp_path: Path):
    venv = tmp_path / ".bench-venv"
    py = venv / "bin" / "python"
    py3 = venv / "bin" / "python3"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\n", encoding="utf-8")
    py3.write_text("#!/bin/sh\n", encoding="utf-8")

    assert b20._resolve_spark_python(venv) == venv.resolve()
    assert b20._resolve_spark_python(py) == venv.resolve()
    assert b20._resolve_spark_python(py3) == venv.resolve()
    with pytest.raises(FileNotFoundError):
        b20._resolve_spark_python(tmp_path / "missing-venv")


def test_cli_linux_overrides_and_llama_server_cmd():
    args = b20.build_parser().parse_args([
        "run",
        "--models", "base=/tmp/sb/base.gguf,attempt13b=/tmp/sb/a13b.gguf,attempt14=/tmp/sb/a14.gguf",
        "--tasks", "all",
        "--out-dir", "/tmp/sb/out",
        "--llama-server", "/tmp/sb/llama.cpp/build-t4/bin/llama-server",
        "--repo-dir", "/tmp/sb/harness",
        "--spark-python", "/tmp/sb/harness/.bench-venv/bin/python3",
        "--cache-ram", "2048",
        "--wall-ms", "240000",
        "--max-steps", "35",
        "--timeout", "270",
        "--seed", "42",
        "--rotate-order",
    ])
    assert args.llama_server == "/tmp/sb/llama.cpp/build-t4/bin/llama-server"
    assert args.repo_dir == "/tmp/sb/harness"
    assert args.spark_python == "/tmp/sb/harness/.bench-venv/bin/python3"
    assert args.cache_ram == 2048
    assert args.rotate_order is True
    assert args.seed == 42

    cmd = b20.build_local20_llama_server_cmd(
        Path("/tmp/sb/llama.cpp/build-t4/bin/llama-server"),
        Path("/tmp/sb/a14.gguf"),
        port=18220,
        ctx_size=32768,
        output_limit=4096,
        cache_ram_mib=2048,
        kv_cache="f16",
        seed=42,
    )
    assert cmd[0] == "/tmp/sb/llama.cpp/build-t4/bin/llama-server"
    for flag, val in (
        ("--gpu-layers", "99"),
        ("--ctx-size", "32768"),
        ("--n-predict", "4096"),
        ("--cache-ram", "2048"),
        ("--flash-attn", "on"),
        ("--seed", "42"),
    ):
        idx = cmd.index(flag)
        assert cmd[idx + 1] == val
    assert "--jinja" in cmd
    assert "--cache-type-k" not in cmd

    cmd_q8 = b20.build_local20_llama_server_cmd(
        Path("/tmp/sb/llama-server"),
        Path("/tmp/sb/a14.gguf"),
        port=18220,
        kv_cache="q8_0",
    )
    assert "--cache-type-k" in cmd_q8 and "--cache-type-v" in cmd_q8


def test_proc_status_rss_parser_and_macos_prompt_audit():
    status = "Name:\tllama-server\nState:\tS (sleeping)\nVmPeak:\t4194304 kB\nVmRSS:\t1536000 kB\n"
    assert b20._parse_proc_status_rss_mib(status) == 1500.0
    assert b20._parse_proc_status_rss_mib("Name:\tfoo\n") == 0.0

    # Verify no task prompt tells the agent to run macOS-only commands (plutil, BSD stat -f, md5, /opt/homebrew).
    mac_only_cmd_re = re.compile(r"\b(?:stat\s+-f|md5sum\s+-r|md5\s+|defaults\s+read|launchctl|brew\s+|/opt/homebrew)\b")
    for task in b20.TASKS:
        prompt = task.prompt_fn({})
        assert not mac_only_cmd_re.search(prompt), f"macOS-only command in {task.task_id} prompt"
    # mac-01 explicitly documents Python plistlib so Linux agents never invoke missing plutil.
    mac01_prompt = b20.TASKS_BY_ID["mac-01"].prompt_fn({})
    assert "plistlib" in mac01_prompt and "no `plutil` needed" in mac01_prompt
    # fm-03 explicitly states NFC-normalized sorting for macOS APFS vs Linux ext4 parity.
    assert "NFC-normalized" in b20.TASKS_BY_ID["fm-03"].prompt_fn({})
