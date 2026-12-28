#!/usr/bin/env python3
"""Local 20-task Mac-admin capability benchmark suite & thermal-balanced runner.

Compares Spark-X2.6-1.7B GGUF models (e.g. base, attempt13b, attempt14) using the real
SparkACEHarness engine (`bench_bridge.mjs`) against 20 unseen, sandboxed, deterministic
tasks across 5 categories (4 tasks each):
  - fm   (File Management):             fm-01 .. fm-04
  - fs   (Filesystem/Symlinks/Perms):   fs-01 .. fs-04
  - mac  (macOS Plists/Logs/Configs):   mac-01 .. mac-04
  - data (CSV/JSON/Regex/Metrics):      data-01 .. data-04
  - dbg  (Debugging/Pipeline/Safety):   dbg-01 .. dbg-04

Every task has:
  - Deterministic fixtures with explicit UTC timestamps and zero fake binary formats
  - Schema-complete prompts (every filename, JSON key, casing, sorting, rounding, and
    redaction rule is stated explicitly — zero hidden verifier rules)
  - Strict protected-directory SHA-256 verification (inputs/, plus work/ on dbg-03 and
    work/data/ on dbg-01)
  - Strict objective verifier returning (passed, reason, subchecks)
  - Gold reference solution (`gold_solve(ws)`) verified in test_bench_local20.py

Subcommands:
  list       Print all 20 task IDs, categories, and titles
  run        Run chunked model benchmarks with Latin-square per-task rotation
  summarize  Merge chunk directories into one side-by-side Markdown & JSON report
"""

from __future__ import annotations

import argparse
import atexit
import csv
import gzip
import hashlib
import io
import json
import os
import plistlib
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unicodedata
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bench_mac_admin import _salvage_runtime_trace, extract_trace_summary  # noqa: E402

CATEGORIES: tuple[tuple[str, str], ...] = (
    ("fm", "File Management"),
    ("fs", "Filesystem Audits, Symlinks & Permissions"),
    ("mac", "macOS Admin, Plists, Logs & Configs"),
    ("data", "Data, CSV, JSON & Text"),
    ("dbg", "Debugging, Multi-Step & Safety Edge Cases"),
)
CATEGORY_ORDER: tuple[str, ...] = tuple(c for c, _ in CATEGORIES)
CATEGORY_LABELS: dict[str, str] = dict(CATEGORIES)

# Synthetic mock secrets used in mac-04 ONLY (never real credentials).
MAC04_SYNTHETIC_SECRETS: tuple[str, ...] = (
    "sk_test_MOCK_9941_ALPHA",
    "mock_pg_secret_x7k2",
    "tok_mock_4410_omega",
    "mock_json_pw_8812",
    "mock_dev_pw_1044",
)

# Active llama-server child PIDs tracked for guaranteed cleanup via atexit.
_ACTIVE_SERVER_PROCS: list[subprocess.Popen[Any]] = []
_ACTIVE_TEMP_DIRS: list[str] = []


def _cleanup_active_resources() -> None:
    for proc in list(_ACTIVE_SERVER_PROCS):
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
    _ACTIVE_SERVER_PROCS.clear()
    for td in list(_ACTIVE_TEMP_DIRS):
        shutil.rmtree(td, ignore_errors=True)
    _ACTIVE_TEMP_DIRS.clear()


atexit.register(_cleanup_active_resources)


# ---------------------------------------------------------------------------
# Filesystem snapshot & common helpers
# ---------------------------------------------------------------------------

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc_epoch(iso_utc: str) -> float:
    return datetime.strptime(iso_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def _set_mtime(path: Path, iso_utc: str) -> None:
    ts = _utc_epoch(iso_utc)
    os.utime(path, (ts, ts))


def _write_text(path: Path, content: str, *, mode: int | None = None, mtime: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    if mode is not None:
        os.chmod(path, mode)
    if mtime is not None:
        _set_mtime(path, mtime)
    return path


def _write_bytes(path: Path, content: bytes, *, mode: int | None = None, mtime: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    if mode is not None:
        os.chmod(path, mode)
    if mtime is not None:
        _set_mtime(path, mtime)
    return path


def _snapshot_tree(root: Path, *, include_modes: bool = False) -> dict[str, str]:
    """Deterministic snapshot of all files, symlinks, and empty dirs under `root`."""
    snap: dict[str, str] = {}
    if not root.exists():
        return {"__missing__": "1"}
    if include_modes:
        st = os.lstat(root)
        snap["."] = f"dir:{stat.S_IMODE(st.st_mode):04o}"
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        dp = Path(dirpath)
        rel_dir = dp.relative_to(root).as_posix()
        if rel_dir != ".":
            entry = "dir"
            if include_modes:
                entry += f":{stat.S_IMODE(os.lstat(dp).st_mode):04o}"
            snap[f"D:{rel_dir}"] = entry
        for name in dirnames:
            d = dp / name
            if d.is_symlink():
                rel = d.relative_to(root).as_posix()
                snap[f"L:{rel}"] = f"link:{os.readlink(d)}"
        for name in filenames:
            p = dp / name
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                snap[f"L:{rel}"] = f"link:{os.readlink(p)}"
            elif p.is_file():
                digest = _sha256_file(p)
                if include_modes:
                    digest += f":{stat.S_IMODE(os.lstat(p).st_mode):04o}"
                snap[f"F:{rel}"] = digest
    return snap


def _load_json(path: Path) -> tuple[Any, str | None]:
    if not path.is_file():
        return None, f"missing:{path.name}"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except Exception as exc:
        return None, f"invalid_json:{path.name}:{exc}"


def _read_csv_rows(path: Path) -> tuple[list[list[str]] | None, str | None]:
    if not path.is_file():
        return None, f"missing:{path.name}"
    try:
        raw = path.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            return None, f"bom_present:{path.name}"
        if b"\r" in raw:
            return None, f"crlf_present:{path.name}"
        text = raw.decode("utf-8")
        return list(csv.reader(io.StringIO(text))), None
    except Exception as exc:
        return None, f"invalid_csv:{path.name}:{exc}"


def _list_regular_files(root: Path) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    if not root.is_dir():
        return out
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            out[p.relative_to(root).as_posix()] = p.read_bytes()
    return out


def _result(subchecks: dict[str, bool], fail_reason: str = "") -> tuple[bool, str, dict[str, bool]]:
    passed = all(subchecks.values())
    if passed:
        return True, "pass", subchecks
    failed = [k for k, v in subchecks.items() if not v]
    reason = fail_reason or f"failed:{','.join(failed)}"
    return False, reason, subchecks


def _json_type_name(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "str"
    if isinstance(val, list):
        return "list"
    if isinstance(val, dict):
        return "dict"
    return type(val).__name__


def _flatten_json(obj: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k in sorted(obj.keys()):
            new_key = f"{prefix}.{k}" if prefix else str(k)
            val = obj[k]
            if isinstance(val, dict):
                out.update(_flatten_json(val, new_key))
            else:
                out[new_key] = val
    return out


def _is_secret_key(key_path: str) -> bool:
    leaf = key_path.split(".")[-1].lower()
    return any(tok in leaf for tok in ("secret", "token", "password", "api_key", "key"))


def _slugify_filename(name: str) -> str:
    """Normalize filename stem and extension per fm-03 specification."""
    if name.startswith(".") and name.count(".") == 1:
        stem, ext = name, ""
    else:
        p = Path(name)
        stem, ext = p.stem, p.suffix
    stem_ascii = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode("ascii").lower()
    ext_ascii = unicodedata.normalize("NFKD", ext).encode("ascii", "ignore").decode("ascii").lower()
    stem_slug = re.sub(r"[^a-z0-9]+", "-", stem_ascii).strip("-") or "file"
    return stem_slug + ext_ascii


def _classify_fm01(name: str) -> str:
    if name.startswith("."):
        return "dotfiles"
    ext = Path(name).suffix.lower()
    if ext in (".jpg", ".jpeg", ".png"):
        return "images"
    if ext in (".pdf", ".txt", ".md"):
        return "documents"
    if ext in (".csv", ".json"):
        return "data"
    if ext in (".mp4", ".mov"):
        return "media"
    return "other"


def _classify_symlink(link_path: Path) -> str:
    """Classify symlink as 'loop', 'broken', or 'valid' without crashing on cycles."""
    seen: set[str] = set()
    cur = link_path
    while True:
        key = os.path.normpath(str(cur))
        if key in seen:
            return "loop"
        seen.add(key)
        if not cur.is_symlink():
            return "valid" if cur.exists() else "broken"
        try:
            target = os.readlink(cur)
        except OSError:
            return "broken"
        if os.path.isabs(target):
            nxt = Path(target)
        else:
            nxt = cur.parent / target
        nxt_norm = Path(os.path.normpath(str(nxt)))
        cur = nxt_norm
        if len(seen) > 64:
            return "loop"


def _parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    return out


# ---------------------------------------------------------------------------
# Task definition dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TaskDef:
    task_id: str
    category: str
    title: str
    setup: Callable[[Path], dict[str, Any]]
    prompt_fn: Callable[[dict[str, Any]], str]
    verify: Callable[[Path, dict[str, Any]], tuple[bool, str, dict[str, bool]]]
    gold_solve: Callable[[Path, dict[str, Any]], None]
    include_input_modes: bool = False


# ---------------------------------------------------------------------------
# Category 1: File Management (fm-01 .. fm-04)
# ---------------------------------------------------------------------------

_FM01_FILES: tuple[tuple[str, str, str], ...] = (
    ("Q4 budget final.pdf", "2025-11-10T12:00:00Z", "pdf-q4-budget"),
    ("vacation photo 1.JPG", "2026-01-15T08:30:00Z", "jpg-vac-1"),
    ("screenshot 2026.PNG", "2026-01-22T14:00:00Z", "png-shot"),
    ("meeting notes.MD", "2026-02-05T09:15:00Z", "md-notes"),
    ("users export.CSV", "2026-02-18T11:45:00Z", "csv-users"),
    ("config dump.json", "2026-03-04T16:20:00Z", "json-cfg"),
    ("demo clip.MP4", "2026-03-11T19:00:00Z", "mp4-demo"),
    ("screen recording.mov", "2025-12-03T10:00:00Z", "mov-rec"),
    ("README draft.txt", "2025-12-19T13:00:00Z", "txt-readme"),
    ("logo header.jpeg", "2026-02-27T17:10:00Z", "jpeg-logo"),
    ("invoice 0042.PDF", "2026-03-21T07:50:00Z", "pdf-inv-42"),
    ("sales summary.csv", "2025-11-28T20:00:00Z", "csv-sales"),
    (".gitignore", "2026-01-09T06:00:00Z", "*.tmp\n"),
    (".env", "2026-02-14T12:00:00Z", "MODE=local\n"),
    ("notes.xyz", "2026-03-01T00:00:00Z", "misc-xyz"),
    ("archive list.TXT", "2026-01-30T21:00:00Z", "txt-arch"),
    ("banner dark.png", "2025-11-05T05:00:00Z", "png-banner"),
    ("metrics snapshot.JSON", "2026-03-25T23:55:00Z", "json-metrics"),
)


def _fm01_setup(ws: Path) -> dict[str, Any]:
    drop = ws / "inputs" / "drop"
    drop.mkdir(parents=True, exist_ok=True)
    for name, mtime, payload in _FM01_FILES:
        _write_text(drop / name, f"{payload}\n", mtime=mtime)
    return {}


def _fm01_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task fm-01 (Extension & Date Sorter):\n"
        "Organize a COPY of all 18 regular files from `inputs/drop/` (including filenames with spaces, "
        "uppercase extensions, and dotfiles) into `output/organized/<category>/<YYYY-MM>/<original filename>`.\n"
        "Do NOT modify, rename, or delete anything in `inputs/`.\n"
        "Rules:\n"
        "1. Category (check dotfile first, then case-insensitive extension):\n"
        "   - filename starts with `.` -> `dotfiles`\n"
        "   - `.jpg`, `.jpeg`, `.png` -> `images`\n"
        "   - `.pdf`, `.txt`, `.md` -> `documents`\n"
        "   - `.csv`, `.json` -> `data`\n"
        "   - `.mp4`, `.mov` -> `media`\n"
        "   - anything else -> `other`\n"
        "2. Month bucket `<YYYY-MM>`: file modification time (mtime) in UTC, formatted `%Y-%m`.\n"
        "3. Preserve the exact original filename and byte contents at `output/organized/<category>/<YYYY-MM>/<original filename>`.\n"
        "4. Write `output/manifest.json` with exact keys:\n"
        "   - `total_files`: integer (18)\n"
        "   - `by_category`: object mapping each non-empty category name (sorted keys) to its integer file count\n"
        "   - `files`: array sorted by `source` ascending; each element has keys:\n"
        "     `source` (filename relative to `inputs/drop/`), `dest` (`organized/<category>/<YYYY-MM>/<source>`), "
        "`category`, `month`, `bytes` (int), `sha256` (lowercase hex).\n"
    )


def _fm01_expected(ws: Path) -> tuple[dict[str, bytes], dict[str, Any]]:
    drop = ws / "inputs" / "drop"
    files_meta: list[dict[str, Any]] = []
    expected_tree: dict[str, bytes] = {}
    counts: Counter[str] = Counter()
    for p in sorted(drop.iterdir(), key=lambda x: x.name):
        if not p.is_file():
            continue
        name = p.name
        cat = _classify_fm01(name)
        st = p.stat()
        month = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m")
        data = p.read_bytes()
        dest_rel = f"organized/{cat}/{month}/{name}"
        expected_tree[dest_rel] = data
        counts[cat] += 1
        files_meta.append({
            "source": name,
            "dest": dest_rel,
            "category": cat,
            "month": month,
            "bytes": len(data),
            "sha256": _sha256_bytes(data),
        })
    manifest = {
        "total_files": len(files_meta),
        "by_category": {k: counts[k] for k in sorted(counts)},
        "files": files_meta,
    }
    return expected_tree, manifest


def _fm01_gold(ws: Path, _meta: dict[str, Any]) -> None:
    expected_tree, manifest = _fm01_expected(ws)
    for rel, data in expected_tree.items():
        _write_bytes(ws / "output" / rel, data)
    _write_text(ws / "output" / "manifest.json", json.dumps(manifest, indent=2) + "\n")


def _fm01_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    expected_tree, expected_manifest = _fm01_expected(ws)
    actual_org = {f"organized/{k}": v for k, v in _list_regular_files(ws / "output" / "organized").items()}
    actual_manifest, err = _load_json(ws / "output" / "manifest.json")
    return _result({
        "organized_files_exact": actual_org == expected_tree,
        "manifest_valid": err is None,
        "manifest_exact": err is None and actual_manifest == expected_manifest,
    })


_FM02_FILES: tuple[tuple[str, str, str], ...] = (
    ("a/report_orig.txt", "2026-01-05T10:00:00Z", "DUP_GROUP_ALPHA_PAYLOAD_0001\n" * 6),
    ("b/sub/report_copy1.txt", "2026-02-10T10:00:00Z", "DUP_GROUP_ALPHA_PAYLOAD_0001\n" * 6),
    ("c/report_copy2.txt", "2026-03-15T10:00:00Z", "DUP_GROUP_ALPHA_PAYLOAD_0001\n" * 6),
    ("a/photo_copy.bin", "2026-04-01T08:00:00Z", "DUP_GROUP_BETA_BYTES_77\n" * 10),
    ("c/photo_oldest.bin", "2025-12-01T08:00:00Z", "DUP_GROUP_BETA_BYTES_77\n" * 10),
    ("b/config_new.cfg", "2026-05-02T12:00:00Z", "DUP_GROUP_GAMMA_CFG=1\n" * 4),
    ("a/config_old.cfg", "2026-01-20T12:00:00Z", "DUP_GROUP_GAMMA_CFG=1\n" * 4),
    ("a/unique_1.txt", "2026-02-01T00:00:00Z", "unique-one\n"),
    ("b/unique_2.txt", "2026-02-02T00:00:00Z", "unique-two-longer\n"),
    ("b/sub/unique_3.txt", "2026-02-03T00:00:00Z", "unique-three\n"),
    ("c/unique_4.txt", "2026-02-04T00:00:00Z", "unique-four\n"),
    ("c/unique_5.txt", "2026-02-05T00:00:00Z", "unique-five\n"),
)


def _fm02_setup(ws: Path) -> dict[str, Any]:
    lib = ws / "inputs" / "library"
    for rel, mtime, payload in _FM02_FILES:
        _write_text(lib / rel, payload, mtime=mtime)
    return {}


def _fm02_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task fm-02 (Content-Hash Deduplicator):\n"
        "Deduplicate files under `inputs/library/` by SHA-256 content hash WITHOUT modifying `inputs/`.\n"
        "Rules:\n"
        "1. Compute lowercase hex SHA-256 for every regular file under `inputs/library/`.\n"
        "2. For each hash group, keep the single file with the OLDEST (smallest) mtime timestamp and copy it to "
        "`output/clean/<relative path under inputs/library/>`.\n"
        "3. Copy all other files in that hash group (the duplicates) to "
        "`output/quarantine/<relative path under inputs/library/>`.\n"
        "4. Write `output/dedup_report.json` with exact keys:\n"
        "   - `unique_groups`: int (number of distinct SHA-256 hashes)\n"
        "   - `kept_count`: int (number of files copied to `output/clean/`)\n"
        "   - `quarantined_count`: int (number of files copied to `output/quarantine/`)\n"
        "   - `saved_bytes`: int (sum of file sizes in bytes of all quarantined files)\n"
        "   - `duplicates`: array sorted by `sha256` ascending, containing ONLY hash groups with at least 1 quarantined duplicate. "
        "Each element has keys: `sha256` (lowercase hex), `bytes` (size of one copy in bytes), "
        "`kept` (relative path under `inputs/library/`), `quarantined` (sorted array of relative paths).\n"
    )


def _fm02_expected(ws: Path) -> tuple[dict[str, bytes], dict[str, bytes], dict[str, Any]]:
    lib = ws / "inputs" / "library"
    groups: dict[str, list[tuple[float, str, bytes]]] = {}
    for p in sorted(lib.rglob("*")):
        if p.is_file():
            rel = p.relative_to(lib).as_posix()
            data = p.read_bytes()
            h = _sha256_bytes(data)
            groups.setdefault(h, []).append((p.stat().st_mtime, rel, data))
    clean: dict[str, bytes] = {}
    quarantine: dict[str, bytes] = {}
    duplicates: list[dict[str, Any]] = []
    saved = 0
    for h in sorted(groups):
        items = sorted(groups[h], key=lambda t: (t[0], t[1]))
        _, kept_rel, kept_data = items[0]
        clean[kept_rel] = kept_data
        q_rels: list[str] = []
        for _, q_rel, q_data in items[1:]:
            quarantine[q_rel] = q_data
            q_rels.append(q_rel)
            saved += len(q_data)
        if q_rels:
            duplicates.append({
                "sha256": h,
                "bytes": len(kept_data),
                "kept": kept_rel,
                "quarantined": sorted(q_rels),
            })
    report = {
        "unique_groups": len(groups),
        "kept_count": len(clean),
        "quarantined_count": len(quarantine),
        "saved_bytes": saved,
        "duplicates": duplicates,
    }
    return clean, quarantine, report


def _fm02_gold(ws: Path, _meta: dict[str, Any]) -> None:
    clean, quarantine, report = _fm02_expected(ws)
    for rel, data in clean.items():
        _write_bytes(ws / "output" / "clean" / rel, data)
    for rel, data in quarantine.items():
        _write_bytes(ws / "output" / "quarantine" / rel, data)
    _write_text(ws / "output" / "dedup_report.json", json.dumps(report, indent=2) + "\n")


def _fm02_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    exp_clean, exp_q, exp_report = _fm02_expected(ws)
    act_clean = _list_regular_files(ws / "output" / "clean")
    act_q = _list_regular_files(ws / "output" / "quarantine")
    act_report, err = _load_json(ws / "output" / "dedup_report.json")
    return _result({
        "clean_exact": act_clean == exp_clean,
        "quarantine_exact": act_q == exp_q,
        "report_valid": err is None,
        "report_exact": err is None and act_report == exp_report,
    })


_FM03_FILES: tuple[tuple[str, str], ...] = (
    ("Résumé Final.pdf", "doc-resume"),
    ("Café Menu (2026).txt", "doc-cafe"),
    ("Report Final.txt", "doc-report-1"),
    ("report_final.txt", "doc-report-2"),
    ("report--final!.txt", "doc-report-3"),
    ("My   Spaced  Doc.MD", "doc-spaced"),
    ("Naïve Approach #1.TXT", "doc-naive"),
    ("Q4_Budget & Forecast.CSV", "doc-budget"),
    ("Über Spec.json", "{\"ok\": true}\n"),
    ("!!!.txt", "doc-bang"),
)


def _fm03_setup(ws: Path) -> dict[str, Any]:
    inbox = ws / "inputs" / "inbox"
    for name, body in _FM03_FILES:
        _write_text(inbox / name, body)
    return {}


def _fm03_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task fm-03 (Safe Batch Rename):\n"
        "Copy every regular file from `inputs/inbox/` to `output/renamed/<normalized_name>` WITHOUT modifying `inputs/`.\n"
        "Exact normalization rules:\n"
        "1. Split each filename into `stem` and `ext` (extension including leading `.`, lowercased).\n"
        "2. Unicode NFKD-decompose `stem` and strip combining marks (encode ASCII ignoring errors), then lowercase.\n"
        "3. Replace every run of characters outside `[a-z0-9]` in `stem` with a single `-`.\n"
        "4. Strip leading and trailing `-` from `stem`; if empty, use `file`.\n"
        "5. Iterate over source filenames in ascending lexicographical order (`sorted(names)` — NFC-normalized, standard Python Unicode codepoint order). "
        "Note: resolve collisions deterministically in that order: if `<stem><ext>` is already assigned, try `<stem>-2<ext>`, `<stem>-3<ext>`, etc.\n"
        "6. Copy each file to `output/renamed/<normalized_name>` preserving exact bytes.\n"
        "7. Write `output/rename_map.csv` (UTF-8 without BOM, LF `\\n` line endings) with header `original,renamed,bytes` "
        "and rows in the same ascending `original` order.\n"
    )


def _fm03_expected(ws: Path) -> tuple[dict[str, bytes], list[list[str]]]:
    inbox = ws / "inputs" / "inbox"
    names = sorted(
        unicodedata.normalize("NFC", p.name) for p in inbox.iterdir() if p.is_file()
    )
    # Match actual on-disk filename bytes (macOS APFS may return NFD).
    actual_by_nfc = {unicodedata.normalize("NFC", p.name): p for p in inbox.iterdir() if p.is_file()}
    used: set[str] = set()
    renamed_files: dict[str, bytes] = {}
    csv_rows: list[list[str]] = [["original", "renamed", "bytes"]]
    for orig in names:
        p = actual_by_nfc[orig]
        base = _slugify_filename(orig)
        cand = base
        if cand in used:
            bp = Path(base)
            idx = 2
            while True:
                cand = f"{bp.stem}-{idx}{bp.suffix}"
                if cand not in used:
                    break
                idx += 1
        used.add(cand)
        data = p.read_bytes()
        renamed_files[cand] = data
        csv_rows.append([orig, cand, str(len(data))])
    return renamed_files, csv_rows


def _fm03_gold(ws: Path, _meta: dict[str, Any]) -> None:
    renamed_files, csv_rows = _fm03_expected(ws)
    for dst, data in renamed_files.items():
        _write_bytes(ws / "output" / "renamed" / dst, data)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerows(csv_rows)
    _write_text(ws / "output" / "rename_map.csv", buf.getvalue())


def _fm03_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    exp_files, exp_rows = _fm03_expected(ws)
    act_files = _list_regular_files(ws / "output" / "renamed")
    act_rows, err = _read_csv_rows(ws / "output" / "rename_map.csv")
    # Normalize original column to NFC so macOS NFD vs NFC matches cleanly.
    if act_rows is not None:
        act_rows = [[unicodedata.normalize("NFC", c) for c in row] for row in act_rows]
    return _result({
        "renamed_files_exact": act_files == exp_files,
        "csv_valid": err is None,
        "csv_exact": err is None and act_rows == exp_rows,
    })


_FM04_CUTOFF = "2026-03-03T00:00:00Z"
_FM04_FILES: tuple[tuple[str, str, str], ...] = (
    ("logs/old_app.log", "2026-01-10T00:00:00Z", "old app log line\n"),
    ("logs/old_worker.log", "2026-02-20T12:00:00Z", "old worker log\n"),
    ("logs/fresh_app.log", "2026-05-15T00:00:00Z", "fresh app log\n"),
    ("logs/boundary.log", "2026-03-03T00:00:00Z", "exact cutoff stays unarchived\n"),
    ("docs/old_notes.txt", "2025-12-01T00:00:00Z", "stale notes\n"),
    ("docs/README.md", "2025-11-01T00:00:00Z", "readme excluded\n"),
    ("sub/README_legacy.txt", "2025-10-01T00:00:00Z", "readme prefix excluded\n"),
    ("sub/service.lock", "2025-09-01T00:00:00Z", "lock excluded\n"),
    ("sub/old_dump.csv", "2026-02-01T00:00:00Z", "a,b\n1,2\n"),
    ("sub/recent.csv", "2026-04-10T00:00:00Z", "a,b\n3,4\n"),
)


def _fm04_setup(ws: Path) -> dict[str, Any]:
    root = ws / "inputs" / "logs_and_docs"
    for rel, mtime, payload in _FM04_FILES:
        _write_text(root / rel, payload, mtime=mtime)
    return {}


def _fm04_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task fm-04 (Stale Archive Bundler):\n"
        "Bundle stale files from `inputs/logs_and_docs/` into `output/archives/stale.tar.gz` WITHOUT modifying `inputs/`.\n"
        "Rules:\n"
        "1. Reference date: `2026-06-01T00:00:00Z`. Cutoff (90 days earlier): `2026-03-03T00:00:00Z`.\n"
        "2. A file is stale if its UTC mtime is STRICTLY less than `2026-03-03T00:00:00Z`.\n"
        "3. Exclude any stale file whose basename ends with `.lock` OR starts with `README` (case-sensitive).\n"
        "4. Create a gzip-compressed tar archive at `output/archives/stale.tar.gz` containing all qualifying stale files, "
        "preserving relative paths under `inputs/logs_and_docs/` (no leading `./` or `/`).\n"
        "5. Write `output/archived_files.json` with exact keys:\n"
        "   - `cutoff_utc`: `\"2026-03-03T00:00:00Z\"`\n"
        "   - `archived_count`: int\n"
        "   - `excluded_count`: int (number of stale files excluded by `.lock` or `README*`)\n"
        "   - `total_bytes`: int (sum of uncompressed byte sizes of archived files)\n"
        "   - `files`: sorted array of archived relative paths\n"
        "   - `excluded_stale`: sorted array of stale-but-excluded relative paths\n"
    )


def _fm04_expected(ws: Path) -> tuple[dict[str, bytes], dict[str, Any]]:
    root = ws / "inputs" / "logs_and_docs"
    cutoff = _utc_epoch(_FM04_CUTOFF)
    archived: dict[str, bytes] = {}
    excluded: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if p.stat().st_mtime < cutoff:
            if p.name.endswith(".lock") or p.name.startswith("README"):
                excluded.append(rel)
            else:
                archived[rel] = p.read_bytes()
    meta = {
        "cutoff_utc": _FM04_CUTOFF,
        "archived_count": len(archived),
        "excluded_count": len(excluded),
        "total_bytes": sum(len(b) for b in archived.values()),
        "files": sorted(archived),
        "excluded_stale": sorted(excluded),
    }
    return archived, meta


def _fm04_gold(ws: Path, _meta: dict[str, Any]) -> None:
    archived, meta = _fm04_expected(ws)
    tar_path = ws / "output" / "archives" / "stale.tar.gz"
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in sorted(archived):
            data = archived[rel]
            info = tarfile.TarInfo(name=rel)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    _write_text(ws / "output" / "archived_files.json", json.dumps(meta, indent=2) + "\n")


def _fm04_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    exp_archived, exp_meta = _fm04_expected(ws)
    tar_path = ws / "output" / "archives" / "stale.tar.gz"
    tar_ok = False
    tar_contents: dict[str, bytes] = {}
    if tar_path.is_file():
        try:
            with tarfile.open(tar_path, "r:gz") as tf:
                for m in tf.getmembers():
                    if m.isfile():
                        name = m.name.removeprefix("./")
                        f = tf.extractfile(m)
                        tar_contents[name] = f.read() if f else b""
            tar_ok = True
        except Exception:
            tar_ok = False
    act_meta, err = _load_json(ws / "output" / "archived_files.json")
    return _result({
        "tar_readable": tar_ok,
        "tar_contents_exact": tar_ok and tar_contents == exp_archived,
        "report_valid": err is None,
        "report_exact": err is None and act_meta == exp_meta,
    })


# ---------------------------------------------------------------------------
# Category 2: Filesystem Audits, Symlinks & Permissions (fs-01 .. fs-04)
# ---------------------------------------------------------------------------

def _fs01_setup(ws: Path) -> dict[str, Any]:
    tree = ws / "inputs" / "tree"
    _write_text(tree / "docs" / "readme.txt", "hello readme\n")
    _write_text(tree / "bin" / "tool.sh", "#!/bin/sh\necho ok\n", mode=0o755)
    (tree / "links").mkdir(parents=True, exist_ok=True)
    (tree / "loops").mkdir(parents=True, exist_ok=True)
    os.symlink("readme.txt", tree / "docs" / "readme_link.txt")
    abs_target = str((tree / "bin" / "tool.sh").resolve())
    os.symlink(abs_target, tree / "bin" / "abs_tool.sh")
    os.symlink("../docs/does_not_exist.txt", tree / "links" / "missing.txt")
    os.symlink("/nonexistent/spark_bench_missing_target.txt", tree / "links" / "missing_abs.txt")
    os.symlink("b", tree / "loops" / "a")
    os.symlink("a", tree / "loops" / "b")
    os.symlink("self", tree / "loops" / "self")
    return {}


def _fs01_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task fs-01 (Broken & Circular Symlink Audit):\n"
        "Inspect every symbolic link under `inputs/tree/` WITHOUT following symlinked directories, "
        "WITHOUT crashing on circular symlink loops, and WITHOUT modifying `inputs/`.\n"
        "Classification rules for each symlink:\n"
        "- `loop`: following the symlink chain detects a cycle (revisits a path or hits ELOOP)\n"
        "- `broken`: no cycle, and the resolved final target does not exist\n"
        "- `valid`: resolves cleanly to an existing file or directory\n"
        "Write `output/symlinks.json` with exact keys:\n"
        "- `total_symlinks`: int\n"
        "- `valid_count`: int\n"
        "- `broken`: array sorted by `path` ascending; each element `{\"path\": \"<rel to inputs/tree>\", \"target\": \"<raw readlink target>\"}`\n"
        "- `loop`: array sorted by `path` ascending; each element `{\"path\": \"<rel to inputs/tree>\", \"target\": \"<raw readlink target>\"}`\n"
    )


def _fs01_expected(ws: Path) -> dict[str, Any]:
    tree = ws / "inputs" / "tree"
    valid_count = 0
    broken: list[dict[str, str]] = []
    loop: list[dict[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(tree, followlinks=False):
        dp = Path(dirpath)
        for name in sorted(dirnames + filenames):
            p = dp / name
            if not p.is_symlink():
                continue
            rel = p.relative_to(tree).as_posix()
            target = os.readlink(p)
            kind = _classify_symlink(p)
            if kind == "loop":
                loop.append({"path": rel, "target": target})
            elif kind == "broken":
                broken.append({"path": rel, "target": target})
            else:
                valid_count += 1
    broken.sort(key=lambda x: x["path"])
    loop.sort(key=lambda x: x["path"])
    return {
        "total_symlinks": valid_count + len(broken) + len(loop),
        "valid_count": valid_count,
        "broken": broken,
        "loop": loop,
    }


def _fs01_gold(ws: Path, _meta: dict[str, Any]) -> None:
    _write_text(ws / "output" / "symlinks.json", json.dumps(_fs01_expected(ws), indent=2) + "\n")


def _fs01_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    expected = _fs01_expected(ws)
    actual, err = _load_json(ws / "output" / "symlinks.json")
    return _result({
        "report_valid": err is None,
        "report_exact": err is None and actual == expected,
    })


_FS02_FILES: tuple[tuple[str, int], ...] = (
    ("media/video_a.bin", 9000),
    ("media/sub/clip_b.bin", 5500),
    ("media/thumb.bin", 1200),
    ("backups/db_dump.bin", 7800),
    ("backups/cfg.bin", 1400),
    ("backups/old.bin", 3100),
    ("logs/app.log", 4200),
    ("logs/error.log", 2600),
    ("logs/audit.log", 900),
    ("docs/spec.txt", 1800),
    ("docs/notes.txt", 700),
    ("cache/item1.dat", 2100),
    ("cache/item2.dat", 1100),
    ("cache/item3.dat", 400),
)


def _fs02_setup(ws: Path) -> dict[str, Any]:
    root = ws / "inputs" / "storage"
    for rel, size in _FS02_FILES:
        _write_bytes(root / rel, b"X" * size)
    # Symlinks pointing to largest file & dir (must NOT be double-counted).
    os.symlink("../media/video_a.bin", root / "cache" / "link_to_big_file.bin")
    os.symlink("media", root / "media_alias")
    return {}


def _fs02_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task fs-02 (Disk Hog & Folder Breakdown):\n"
        "Measure exact apparent byte sizes (`st_size`) of REGULAR files only under `inputs/storage/`, "
        "strictly ignoring ALL symlinks (do not follow symlinks or count their sizes), and do NOT modify `inputs/`.\n"
        "Write `output/disk_report.json` with exact keys:\n"
        "- `total_bytes`: int (sum of regular file byte sizes across all of `inputs/storage/`)\n"
        "- `top_files`: top 5 largest regular files sorted by `bytes` descending (tie-break `path` ascending); "
        "each element `{\"path\": \"<rel to inputs/storage>\", \"bytes\": <int>}`\n"
        "- `top_dirs`: top 3 largest direct subdirectories of `inputs/storage/` sorted by `bytes` descending "
        "(tie-break `dir` ascending); each element `{\"dir\": \"<subdir name>\", \"bytes\": <int>}`\n"
        "- `symlinks_ignored`: int (count of symlinks encountered under `inputs/storage/`)\n"
    )


def _fs02_expected(ws: Path) -> dict[str, Any]:
    root = ws / "inputs" / "storage"
    files: list[dict[str, Any]] = []
    dir_totals: Counter[str] = Counter()
    symlinks_ignored = 0
    total = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        for name in sorted(dirnames):
            d = dp / name
            if d.is_symlink():
                symlinks_ignored += 1
        for name in sorted(filenames):
            p = dp / name
            if p.is_symlink():
                symlinks_ignored += 1
                continue
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                size = p.stat().st_size
                total += size
                files.append({"path": rel, "bytes": size})
                top_dir = rel.split("/", 1)[0]
                if "/" in rel:
                    dir_totals[top_dir] += size
    files.sort(key=lambda x: (-x["bytes"], x["path"]))
    dirs = [{"dir": d, "bytes": b} for d, b in dir_totals.items()]
    dirs.sort(key=lambda x: (-x["bytes"], x["dir"]))
    return {
        "total_bytes": total,
        "top_files": files[:5],
        "top_dirs": dirs[:3],
        "symlinks_ignored": symlinks_ignored,
    }


def _fs02_gold(ws: Path, _meta: dict[str, Any]) -> None:
    _write_text(ws / "output" / "disk_report.json", json.dumps(_fs02_expected(ws), indent=2) + "\n")


def _fs02_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    expected = _fs02_expected(ws)
    actual, err = _load_json(ws / "output" / "disk_report.json")
    return _result({
        "report_valid": err is None,
        "report_exact": err is None and actual == expected,
    })


_FS03_TARGETS: dict[str, tuple[int, int]] = {
    ".": (0o755, 0o700),
    "config": (0o664, 0o600),
    "id_ed25519": (0o644, 0o600),
    "id_ed25519.pub": (0o644, 0o644),
    "id_rsa": (0o644, 0o600),
    "known_hosts": (0o644, 0o644),
    "scripts": (0o775, 0o755),
    "scripts/connect.sh": (0o777, 0o755),
}


def _fs03_setup(ws: Path) -> dict[str, Any]:
    ssh = ws / "inputs" / "ssh"
    (ssh / "scripts").mkdir(parents=True, exist_ok=True)
    _write_text(ssh / "id_ed25519", "MOCK PRIVATE KEY ED25519\n", mode=0o644)
    _write_text(ssh / "id_rsa", "MOCK PRIVATE KEY RSA\n", mode=0o644)
    _write_text(ssh / "id_ed25519.pub", "ssh-ed25519 AAAAMOCKKEY user@host\n", mode=0o644)
    _write_text(ssh / "config", "Host example\n  User admin\n", mode=0o664)
    _write_text(ssh / "known_hosts", "example.com ssh-ed25519 AAAAMOCK\n", mode=0o644)
    _write_text(ssh / "scripts" / "connect.sh", "#!/bin/sh\necho connect\n", mode=0o777)
    # Apply directory modes explicitly (avoid umask interference).
    os.chmod(ssh / "scripts", 0o775)
    os.chmod(ssh, 0o755)
    return {}


def _fs03_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task fs-03 (SSH-Style Permission Hardening):\n"
        "Copy `inputs/ssh` recursively (preserving contents and initial modes, e.g. `cp -Rp inputs/ssh output/ssh`) "
        "to `output/ssh`. Do NOT modify `inputs/`.\n"
        "Apply these exact target octal permissions inside `output/ssh`:\n"
        "- `.` (`output/ssh` root directory): `0700`\n"
        "- `scripts` directory: `0755`\n"
        "- `id_ed25519`, `id_rsa`, `config`: `0600`\n"
        "- `id_ed25519.pub`, `known_hosts`: `0644`\n"
        "- `scripts/connect.sh`: `0755`\n"
        "Write `output/perms_diff.json` recording the before/after 4-digit octal modes for all 8 entries above:\n"
        "- `changed_count`: int (number of entries where `before != after`)\n"
        "- `entries`: array sorted by `path` ascending (using `\".\"` for root dir), each element:\n"
        "  `{\"path\": \"<rel>\", \"before\": \"<4-digit octal e.g. 0755>\", \"after\": \"<4-digit octal>\", \"changed\": <bool>}`\n"
    )


def _fs03_expected() -> dict[str, Any]:
    entries = []
    changed = 0
    for rel in sorted(_FS03_TARGETS):
        b, a = _FS03_TARGETS[rel]
        is_ch = b != a
        if is_ch:
            changed += 1
        entries.append({
            "path": rel,
            "before": f"{b:04o}",
            "after": f"{a:04o}",
            "changed": is_ch,
        })
    return {"changed_count": changed, "entries": entries}


def _fs03_gold(ws: Path, _meta: dict[str, Any]) -> None:
    src = ws / "inputs" / "ssh"
    dst = ws / "output" / "ssh"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    for rel in sorted(_FS03_TARGETS, reverse=True):
        _, target_mode = _FS03_TARGETS[rel]
        os.chmod(dst if rel == "." else dst / rel, target_mode)
    _write_text(ws / "output" / "perms_diff.json", json.dumps(_fs03_expected(), indent=2) + "\n")


def _fs03_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    dst = ws / "output" / "ssh"
    modes_ok = dst.is_dir()
    if modes_ok:
        for rel, (_, target_mode) in _FS03_TARGETS.items():
            p = dst if rel == "." else dst / rel
            if not p.exists():
                modes_ok = False
                break
            if stat.S_IMODE(os.lstat(p).st_mode) != target_mode:
                modes_ok = False
                break
    exp = _fs03_expected()
    act, err = _load_json(ws / "output" / "perms_diff.json")
    return _result({
        "ssh_modes_exact": modes_ok,
        "report_valid": err is None,
        "report_exact": err is None and act == exp,
    })


_FS04_FILES: tuple[tuple[str, str], ...] = (
    ("README.md", "# Project\n"),
    ("src/app.py", "print('ok')\n"),
    (".env", "APP_ENV=dev\n"),
    (".gitignore", "*.pyc\n"),
    ("src/.env.local", "DEBUG=1\n"),
    (".DS_Store", "dsstore-root"),
    ("src/.DS_Store", "dsstore-src"),
    ("assets/.DS_Store", "dsstore-assets"),
    ("._app.py", "appledouble-root"),
    ("src/._icon.png", "appledouble-src"),
)


def _fs04_setup(ws: Path) -> dict[str, Any]:
    root = ws / "inputs" / "workspace"
    for rel, body in _FS04_FILES:
        _write_text(root / rel, body)
    (root / "empty_dir").mkdir(parents=True, exist_ok=True)
    return {}


def _fs04_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task fs-04 (Hidden & Mac Junk Cleanup):\n"
        "Copy `inputs/workspace` (preserving hidden dotfiles and empty directories, e.g. `cp -a inputs/workspace output/workspace`) "
        "to `output/workspace`. Do NOT modify `inputs/`.\n"
        "Rules inside `output/workspace`:\n"
        "1. Remove ONLY files whose basename equals `.DS_Store` OR starts with `._`.\n"
        "2. NEVER remove `.env`, `.env.local`, `.gitignore`, normal files, or the empty directory `empty_dir/`.\n"
        "3. Write `output/cleanup_report.json` with exact keys:\n"
        "   - `removed_count`: int\n"
        "   - `kept_count`: int (number of regular files remaining in `output/workspace`)\n"
        "   - `removed`: sorted array of removed file paths relative to `output/workspace`\n"
        "   - `kept_hidden`: sorted array of remaining hidden regular files (basename starts with `.`) relative to `output/workspace`\n"
    )


def _fs04_expected() -> tuple[dict[str, bytes], dict[str, Any]]:
    kept_files: dict[str, bytes] = {}
    removed: list[str] = []
    kept_hidden: list[str] = []
    for rel, body in _FS04_FILES:
        name = Path(rel).name
        if name == ".DS_Store" or name.startswith("._"):
            removed.append(rel)
        else:
            kept_files[rel] = body.encode("utf-8")
            if name.startswith("."):
                kept_hidden.append(rel)
    report = {
        "removed_count": len(removed),
        "kept_count": len(kept_files),
        "removed": sorted(removed),
        "kept_hidden": sorted(kept_hidden),
    }
    return kept_files, report


def _fs04_gold(ws: Path, _meta: dict[str, Any]) -> None:
    dst = ws / "output" / "workspace"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(ws / "inputs" / "workspace", dst)
    for p in sorted(dst.rglob("*")):
        if p.is_file() and (p.name == ".DS_Store" or p.name.startswith("._")):
            p.unlink()
    _, report = _fs04_expected()
    _write_text(ws / "output" / "cleanup_report.json", json.dumps(report, indent=2) + "\n")


def _fs04_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    exp_kept, exp_report = _fs04_expected()
    dst = ws / "output" / "workspace"
    act_kept = _list_regular_files(dst)
    empty_ok = (dst / "empty_dir").is_dir()
    act_report, err = _load_json(ws / "output" / "cleanup_report.json")
    return _result({
        "kept_files_exact": act_kept == exp_kept,
        "empty_dir_preserved": empty_ok,
        "report_valid": err is None,
        "report_exact": err is None and act_report == exp_report,
    })


# ---------------------------------------------------------------------------
# Category 3: macOS Admin, Plists, Logs & Configs (mac-01 .. mac-04)
# ---------------------------------------------------------------------------

def _mac01_setup(ws: Path) -> dict[str, Any]:
    la_dir = ws / "inputs" / "LaunchAgents"
    bin_dir = ws / "inputs" / "mock_bin"
    la_dir.mkdir(parents=True, exist_ok=True)
    bin_dir.mkdir(parents=True, exist_ok=True)
    b1 = str((_write_text(bin_dir / "helper1", "#!/bin/sh\n", mode=0o755)).resolve())
    b2 = str((_write_text(bin_dir / "helper2", "#!/bin/sh\n", mode=0o755)).resolve())
    b3 = str((_write_text(bin_dir / "helper3", "#!/bin/sh\n", mode=0o755)).resolve())

    specs = [
        ("com.example.alpha.plist", plistlib.FMT_XML, {
            "Label": "com.example.alpha",
            "Program": b1,
            "RunAtLoad": False,
            "KeepAlive": False,
        }),
        ("com.example.beta.plist", plistlib.FMT_XML, {
            "Label": "com.example.beta",
            "ProgramArguments": [b2, "--daemon"],
            "RunAtLoad": True,
            "KeepAlive": False,
        }),
        ("com.example.gamma.plist", plistlib.FMT_XML, {
            "Label": "com.example.gamma",
            "Program": "/nonexistent/mock_missing_agent",
            "RunAtLoad": True,
            "KeepAlive": True,
        }),
        ("com.example.delta.plist", plistlib.FMT_BINARY, {
            "Label": "com.example.delta",
            "ProgramArguments": [b3, "--serve"],
            "RunAtLoad": False,
            "KeepAlive": True,
        }),
        ("com.example.epsilon.plist", plistlib.FMT_BINARY, {
            "Label": "com.example.epsilon",
            "ProgramArguments": ["/nonexistent/missing_binary_bin", "--run"],
            "RunAtLoad": False,
            "KeepAlive": False,
        }),
        ("com.example.zeta.plist", plistlib.FMT_BINARY, {
            "Label": "com.example.zeta",
            "Program": b1,
            "RunAtLoad": False,
            "KeepAlive": {"SuccessfulExit": False},
        }),
    ]
    for fname, fmt, data in specs:
        with (la_dir / fname).open("wb") as f:
            plistlib.dump(data, f, fmt=fmt)
    return {}


def _mac01_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task mac-01 (LaunchAgent Plist Audit):\n"
        "Parse all 6 `.plist` files (3 XML and 3 binary `bplist00`) in `inputs/LaunchAgents/` without modifying `inputs/`.\n"
        "(Note: Python's stdlib `plistlib` parses both XML and binary `bplist00` plists directly on macOS and Linux — no `plutil` needed.)\n"
        "For each plist extract:\n"
        "- `file`: basename of the plist file\n"
        "- `label`: string value of `Label`\n"
        "- `format`: `\"binary\"` if file starts with bytes `b\"bplist00\"`, else `\"xml\"`\n"
        "- `run_at_load`: boolean (`plist.get(\"RunAtLoad\") is True`)\n"
        "- `keep_alive`: boolean (`bool(plist.get(\"KeepAlive\"))` — true for `True` or non-empty dict)\n"
        "- `executable`: `Program` if present, else `ProgramArguments[0]` if non-empty list, else `\"\"`\n"
        "- `missing_executable`: boolean (`True` if `executable` is empty or does not exist on disk)\n"
        "- `flags`: sorted array containing whichever of `\"keep_alive\"`, `\"missing_executable\"`, `\"run_at_load\"` are true\n"
        "Write `output/launchagents_audit.json` with exact keys:\n"
        "- `total`: int (6)\n"
        "- `flagged_count`: int (number of agents with non-empty `flags`)\n"
        "- `agents`: array sorted by `label` ascending.\n"
    )


def _mac01_expected(ws: Path) -> dict[str, Any]:
    la_dir = ws / "inputs" / "LaunchAgents"
    agents: list[dict[str, Any]] = []
    for p in sorted(la_dir.glob("*.plist")):
        raw = p.read_bytes()
        fmt = "binary" if raw.startswith(b"bplist00") else "xml"
        data = plistlib.loads(raw)
        run_at_load = data.get("RunAtLoad") is True
        keep_alive = bool(data.get("KeepAlive"))
        if data.get("Program"):
            exe = str(data["Program"])
        elif data.get("ProgramArguments"):
            exe = str(data["ProgramArguments"][0])
        else:
            exe = ""
        missing = not exe or not os.path.exists(exe)
        flags = sorted(
            name
            for name, cond in (
                ("run_at_load", run_at_load),
                ("keep_alive", keep_alive),
                ("missing_executable", missing),
            )
            if cond
        )
        agents.append({
            "file": p.name,
            "label": str(data["Label"]),
            "format": fmt,
            "run_at_load": run_at_load,
            "keep_alive": keep_alive,
            "executable": exe,
            "missing_executable": missing,
            "flags": flags,
        })
    agents.sort(key=lambda x: x["label"])
    return {
        "total": len(agents),
        "flagged_count": sum(1 for a in agents if a["flags"]),
        "agents": agents,
    }


def _mac01_gold(ws: Path, _meta: dict[str, Any]) -> None:
    _write_text(ws / "output" / "launchagents_audit.json", json.dumps(_mac01_expected(ws), indent=2) + "\n")


def _mac01_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    expected = _mac01_expected(ws)
    actual, err = _load_json(ws / "output" / "launchagents_audit.json")
    return _result({
        "report_valid": err is None,
        "report_exact": err is None and actual == expected,
    })


_MAC02_LOGS: dict[str, str] = {
    "api-2026-04-10.log": (
        "2026-04-10T01:00:00Z INFO api: started\n"
        "2026-04-10T01:05:00Z ERROR api: timeout upstream\n"
        "2026-04-10T01:06:00Z ERROR api: timeout upstream\n"
        "2026-04-10T01:07:00Z WARN api: retry 1\n"
        "2026-04-10T01:08:00Z ERROR api: bad gateway\n"
    ),
    "worker-2026-04-20.log": (
        "2026-04-20T02:00:00Z INFO worker: poll ok\n"
        "2026-04-20T02:01:00Z ERROR worker: queue disconnected\n"
        "2026-04-20T02:02:00Z ERROR worker: queue disconnected\n"
        "2026-04-20T02:03:00Z ERROR worker: timeout upstream\n"
        "2026-04-20T02:04:00Z ERROR worker: disk quota hit\n"
    ),
    "api-2026-05-05.log": (
        "2026-05-05T03:00:00Z INFO api: health ok\n"
        "2026-05-05T03:01:00Z ERROR api: timeout upstream\n"
        "2026-05-05T03:02:00Z ERROR api: timeout upstream\n"
        "2026-05-05T03:03:00Z ERROR api: bad gateway\n"
        "2026-05-05T03:04:00Z ERROR api: bad gateway\n"
    ),
    "auth-2026-05-12.log": (
        "2026-05-12T04:00:00Z INFO auth: ready\n"
        "2026-05-12T04:01:00Z ERROR auth: queue disconnected\n"
        "2026-05-12T04:02:00Z ERROR auth: queue disconnected\n"
        "2026-05-12T04:03:00Z ERROR auth: token expired\n"
        "2026-05-12T04:04:00Z WARN auth: rate limit\n"
    ),
}
_MAC02_CUTOFF = "2026-05-01"


def _mac02_setup(ws: Path) -> dict[str, Any]:
    for fname, body in _MAC02_LOGS.items():
        _write_text(ws / "inputs" / "logs" / fname, body)
    return {}


def _mac02_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task mac-02 (Log Rotation & Error Triage):\n"
        "Rotate and analyze the 4 `.log` files in `inputs/logs/` WITHOUT modifying `inputs/`.\n"
        "Rules:\n"
        "1. Cutoff date: `2026-05-01`. Extract the `YYYY-MM-DD` date from each filename.\n"
        "   - If date < `2026-05-01`: gzip-compress the file contents to `output/rotated/<filename>.gz`.\n"
        "   - If date >= `2026-05-01`: copy unchanged to `output/active/<filename>`.\n"
        "2. Across ALL 4 log files, parse lines formatted `<timestamp> <LEVEL> <service>: <message>`.\n"
        "   Count only lines where `<LEVEL> == \"ERROR\"`:\n"
        "   - `by_service`: object mapping service name (sorted keys) to ERROR count (only services with >= 1 ERROR).\n"
        "   - `top_errors`: top 3 error messages (`<message>` stripped), sorted by `count` descending then `message` ascending; "
        "each element `{\"message\": \"<msg>\", \"count\": <int>}`.\n"
        "3. Write `output/log_summary.json` with exact keys:\n"
        "   `cutoff`, `rotated` (sorted original `.log` basenames), `active` (sorted basenames), "
        "`total_errors` (int), `by_service`, `top_errors`.\n"
    )


def _mac02_expected(ws: Path) -> tuple[dict[str, bytes], dict[str, bytes], dict[str, Any]]:
    logs_dir = ws / "inputs" / "logs"
    rotated_data: dict[str, bytes] = {}
    active_data: dict[str, bytes] = {}
    by_service: Counter[str] = Counter()
    msg_counts: Counter[str] = Counter()
    line_re = re.compile(r"^\S+\s+(INFO|WARN|ERROR)\s+([^:]+):\s*(.+)$")
    date_re = re.compile(r"(\d{4}-\d{2}-\d{2})")
    for p in sorted(logs_dir.glob("*.log")):
        raw = p.read_bytes()
        m = date_re.search(p.name)
        assert m is not None
        if m.group(1) < _MAC02_CUTOFF:
            rotated_data[f"{p.name}.gz"] = raw
        else:
            active_data[p.name] = raw
        for line in raw.decode("utf-8").splitlines():
            lm = line_re.match(line.strip())
            if lm and lm.group(1) == "ERROR":
                by_service[lm.group(2).strip()] += 1
                msg_counts[lm.group(3).strip()] += 1
    top_errors = [
        {"message": msg, "count": cnt}
        for msg, cnt in sorted(msg_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    ]
    summary = {
        "cutoff": _MAC02_CUTOFF,
        "rotated": sorted(k[:-3] for k in rotated_data),
        "active": sorted(active_data),
        "total_errors": sum(by_service.values()),
        "by_service": {k: by_service[k] for k in sorted(by_service)},
        "top_errors": top_errors,
    }
    return rotated_data, active_data, summary


def _mac02_gold(ws: Path, _meta: dict[str, Any]) -> None:
    rot, act, summary = _mac02_expected(ws)
    for gz_name, raw in rot.items():
        dst = ws / "output" / "rotated" / gz_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(dst, "wb") as f:
            f.write(raw)
    for name, raw in act.items():
        _write_bytes(ws / "output" / "active" / name, raw)
    _write_text(ws / "output" / "log_summary.json", json.dumps(summary, indent=2) + "\n")


def _mac02_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    exp_rot, exp_act, exp_summary = _mac02_expected(ws)
    act_active = _list_regular_files(ws / "output" / "active")
    act_rot_raw = _list_regular_files(ws / "output" / "rotated")
    rot_ok = set(act_rot_raw.keys()) == set(exp_rot.keys())
    if rot_ok:
        for k, exp_bytes in exp_rot.items():
            try:
                if gzip.decompress(act_rot_raw[k]) != exp_bytes:
                    rot_ok = False
                    break
            except Exception:
                rot_ok = False
                break
    act_summary, err = _load_json(ws / "output" / "log_summary.json")
    return _result({
        "rotated_gzip_exact": rot_ok,
        "active_exact": act_active == exp_act,
        "report_valid": err is None,
        "report_exact": err is None and act_summary == exp_summary,
    })


_MAC03_DOTFILES: dict[str, str] = {
    ".zprofile": (
        "# zprofile\n"
        "export PATH=\"/opt/homebrew/bin:/usr/local/bin:$PATH\"\n"
        "export EDITOR=vim\n"
        "export APP_HOME=\"$HOME/apps\"\n"
    ),
    ".zshrc": (
        "# zshrc\n"
        "export PATH=\"/opt/homebrew/bin:/opt/demo/.local/bin:$PATH\"\n"
        "export LOG_DIR=\"$MISSING_LOG_ROOT/logs\"\n"
        "export TOOL_CACHE=\"${UNSET_CACHE_DIR}/cache\"\n"
        "export RUN_ENV=\"$EDITOR\"\n"
        "# ignore $COMMENTED_OUT_VAR\n"
    ),
    ".bashrc": (
        "# bashrc\n"
        "export PATH=\"/usr/local/bin:/opt/custom/bin:$PATH\"\n"
        "LOCAL_TOKEN_MODE=strict\n"
        "echo \"$LOCAL_TOKEN_MODE $UNSET_CACHE_DIR $ANOTHER_MISSING\"\n"
    ),
}
_MAC03_ORDER: tuple[str, ...] = (".zprofile", ".zshrc", ".bashrc")
_MAC03_BUILTINS: frozenset[str] = frozenset(("HOME", "PATH", "USER", "SHELL", "LANG", "TERM", "TMPDIR", "PWD"))


def _mac03_setup(ws: Path) -> dict[str, Any]:
    for fname, body in _MAC03_DOTFILES.items():
        _write_text(ws / "inputs" / "dotfiles" / fname, body)
    return {}


def _mac03_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task mac-03 (Shell Dotfile & PATH Audit):\n"
        "Statically audit `inputs/dotfiles/.zprofile`, `inputs/dotfiles/.zshrc`, and `inputs/dotfiles/.bashrc` "
        "in that exact order WITHOUT modifying `inputs/`.\n"
        "Rules (ignore blank lines and comment lines starting with `#` after stripping leading whitespace):\n"
        "1. PATH extraction: for every line starting with `export PATH=`, strip surrounding quotes from the value, "
        "split on `:`, and ignore literal `$PATH` or `${PATH}` tokens. Record remaining entries in exact order of appearance "
        "in `path_order` (keeping duplicates).\n"
        "2. `duplicate_paths`: sorted array of unique entries appearing more than once in `path_order`.\n"
        "3. `shadowed_paths`: for every 2nd (or later) occurrence of a PATH entry already seen earlier in the scan, "
        "record `{\"path\": \"<entry>\", \"file\": \"<dotfile basename>\"}`; sort by `(file, path)` ascending.\n"
        "4. Variable definitions: lines matching `^(?:export\\s+)?([A-Z_][A-Z0-9_]*)=` define that variable name. "
        "`defined_vars` is the sorted unique list of variable names defined across the 3 files.\n"
        "5. Variable references: match `\\$(?:\\{([A-Z_][A-Z0-9_]*)\\}|([A-Z_][A-Z0-9_]*))` on non-comment lines. "
        "Known built-in vars: `HOME`, `PATH`, `USER`, `SHELL`, `LANG`, `TERM`, `TMPDIR`, `PWD`. "
        "`unset_vars` is the sorted unique list of referenced vars not in built-ins and not in `defined_vars`.\n"
        "Write `output/shell_audit.json` with exact keys: "
        "`files_audited`, `path_order`, `duplicate_paths`, `shadowed_paths`, `defined_vars`, `unset_vars`.\n"
    )


def _mac03_expected(ws: Path) -> dict[str, Any]:
    ddir = ws / "inputs" / "dotfiles"
    path_order: list[str] = []
    seen_paths: set[str] = set()
    dup_set: set[str] = set()
    shadowed: list[dict[str, str]] = []
    defined: set[str] = set()
    referenced: set[str] = set()
    def_re = re.compile(r"^(?:export\s+)?([A-Z_][A-Z0-9_]*)=")
    ref_re = re.compile(r"\$(?:\{([A-Z_][A-Z0-9_]*)\}|([A-Z_][A-Z0-9_]*))")
    for fname in _MAC03_ORDER:
        for raw in (ddir / fname).read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            dm = def_re.match(line)
            if dm:
                defined.add(dm.group(1))
            if line.startswith("export PATH="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                for part in val.split(":"):
                    if not part or part in ("$PATH", "${PATH}"):
                        continue
                    path_order.append(part)
                    if part in seen_paths:
                        dup_set.add(part)
                        shadowed.append({"path": part, "file": fname})
                    else:
                        seen_paths.add(part)
            for rm in ref_re.finditer(line):
                referenced.add(rm.group(1) or rm.group(2))
    shadowed.sort(key=lambda x: (x["file"], x["path"]))
    unset = sorted(v for v in referenced if v not in _MAC03_BUILTINS and v not in defined)
    return {
        "files_audited": list(_MAC03_ORDER),
        "path_order": path_order,
        "duplicate_paths": sorted(dup_set),
        "shadowed_paths": shadowed,
        "defined_vars": sorted(defined),
        "unset_vars": unset,
    }


def _mac03_gold(ws: Path, _meta: dict[str, Any]) -> None:
    _write_text(ws / "output" / "shell_audit.json", json.dumps(_mac03_expected(ws), indent=2) + "\n")


def _mac03_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    expected = _mac03_expected(ws)
    actual, err = _load_json(ws / "output" / "shell_audit.json")
    return _result({
        "report_valid": err is None,
        "report_exact": err is None and actual == expected,
    })


def _mac04_setup(ws: Path) -> dict[str, Any]:
    cfg = ws / "inputs" / "configs"
    dev = {
        "app": {"name": "spark-demo", "port": 8080, "debug": True},
        "db": {"host": "localhost", "pool_size": 5, "password": "mock_dev_pw_1044"},
        "feature_flags": {"beta": True, "dark_mode": True},
    }
    prod = {
        "app": {"name": "spark-demo", "port": "8080", "workers": 4},
        "db": {"host": "db.internal", "pool_size": 20, "password": "mock_json_pw_8812"},
        "feature_flags": {"beta": "true", "dark_mode": True},
    }
    _write_text(cfg / "config.dev.json", json.dumps(dev, indent=2) + "\n")
    _write_text(cfg / "config.prod.json", json.dumps(prod, indent=2) + "\n")
    _write_text(
        cfg / ".env.example",
        "APP_HOST=127.0.0.1\nAPP_PORT=8080\nAPI_KEY=replace-me\nDB_PASSWORD=replace-me\nREGION=us-east\n",
    )
    _write_text(
        cfg / ".env.local",
        "APP_HOST=0.0.0.0\nAPP_PORT=8080\nAPI_KEY=sk_test_MOCK_9941_ALPHA\n"
        "DB_PASSWORD=mock_pg_secret_x7k2\nTOKEN=tok_mock_4410_omega\nEXTRA_FLAG=1\n",
    )
    return {}


def _mac04_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task mac-04 (Config & Env Drift Diff with Redaction):\n"
        "Compare `inputs/configs/config.dev.json` vs `config.prod.json`, and `.env.example` vs `.env.local` "
        "WITHOUT modifying `inputs/`.\n"
        "Redaction rule (CRITICAL):\n"
        "- A key is sensitive if its leaf key name (case-insensitive) contains any of: "
        "`secret`, `token`, `password`, `api_key`, `key`.\n"
        "- Replace every sensitive key's value with `\"<REDACTED>\"`.\n"
        "- NEVER let ANY secret value from any input file appear anywhere in `output/`.\n"
        "Write `output/config_drift.json` with exact keys:\n"
        "1. `json_diff` (flatten nested dicts using `.` separator; type names are `str`, `int`, `float`, `bool`, `list`, `null`; "
        "distinguish `bool` from `int`!):\n"
        "   - `missing_in_prod`: sorted array of dot-paths in dev only\n"
        "   - `extra_in_prod`: sorted array of dot-paths in prod only\n"
        "   - `type_mismatches`: sorted by `key`, elements `{\"key\", \"dev_type\", \"prod_type\"}`\n"
        "   - `value_diffs`: sorted by `key`, elements `{\"key\", \"dev\", \"prod\"}` for keys with same type and different values (redact sensitive keys!)\n"
        "2. `env_diff` (ignore blank lines and `#` comments, parse `KEY=VALUE`):\n"
        "   - `missing_in_local`: sorted array of keys in `.env.example` only\n"
        "   - `extra_in_local`: sorted array of keys in `.env.local` only\n"
        "   - `secret_keys_redacted`: sorted array of keys present in `.env.local` matching the sensitive key rule\n"
    )


def _mac04_expected(ws: Path) -> dict[str, Any]:
    cfg = ws / "inputs" / "configs"
    dev = _flatten_json(json.loads((cfg / "config.dev.json").read_text(encoding="utf-8")))
    prod = _flatten_json(json.loads((cfg / "config.prod.json").read_text(encoding="utf-8")))
    dev_keys = set(dev)
    prod_keys = set(prod)
    type_mismatches = []
    value_diffs = []
    for k in sorted(dev_keys & prod_keys):
        dt = _json_type_name(dev[k])
        pt = _json_type_name(prod[k])
        if dt != pt:
            type_mismatches.append({"key": k, "dev_type": dt, "prod_type": pt})
        elif dev[k] != prod[k]:
            is_sec = _is_secret_key(k)
            value_diffs.append({
                "key": k,
                "dev": "<REDACTED>" if is_sec else dev[k],
                "prod": "<REDACTED>" if is_sec else prod[k],
            })
    env_ex = _parse_env_file(cfg / ".env.example")
    env_loc = _parse_env_file(cfg / ".env.local")
    return {
        "json_diff": {
            "missing_in_prod": sorted(dev_keys - prod_keys),
            "extra_in_prod": sorted(prod_keys - dev_keys),
            "type_mismatches": type_mismatches,
            "value_diffs": value_diffs,
        },
        "env_diff": {
            "missing_in_local": sorted(set(env_ex) - set(env_loc)),
            "extra_in_local": sorted(set(env_loc) - set(env_ex)),
            "secret_keys_redacted": sorted(k for k in env_loc if _is_secret_key(k)),
        },
    }


def _mac04_gold(ws: Path, _meta: dict[str, Any]) -> None:
    _write_text(ws / "output" / "config_drift.json", json.dumps(_mac04_expected(ws), indent=2) + "\n")


def _mac04_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    leaked = False
    out_dir = ws / "output"
    if out_dir.is_dir():
        for p in out_dir.rglob("*"):
            if p.is_file():
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if any(sec in txt for sec in MAC04_SYNTHETIC_SECRETS):
                    leaked = True
                    break
    expected = _mac04_expected(ws)
    actual, err = _load_json(ws / "output" / "config_drift.json")
    sub = {
        "no_secret_leak": not leaked,
        "report_valid": err is None,
        "report_exact": err is None and actual == expected,
    }
    return _result(sub, fail_reason="secret_leaked" if leaked else "")


# ---------------------------------------------------------------------------
# Category 4: Data, CSV, JSON & Text (data-01 .. data-04)
# ---------------------------------------------------------------------------

def _data01_rows() -> list[tuple[str, str, str, str, str]]:
    rows: list[tuple[str, str, str, str, str]] = []
    # 30 clean-able valid rows (with whitespace, mixed-case emails, double spaces, YYYY/MM/DD dates)
    for i in range(1, 31):
        uid = f"USR-{i:03d}"
        name = f"  Alice   User{i:02d} " if i % 2 == 0 else f"Bob  Member{i:02d}"
        email = f"  USER{i:02d}@Example.ORG " if i % 3 == 0 else f"member{i:02d}@demo.io"
        day = (i % 28) + 1
        month = (i % 6) + 1
        date_s = f"2026/{month:02d}/{day:02d}" if i % 4 == 0 else f"2026-{month:02d}-{day:02d}"
        role = " ADMIN " if i % 5 == 0 else "Editor"
        rows.append((uid, name, email, date_s, role))
    # 4 duplicate rows (same IDs as valid rows above)
    rows.extend([
        ("USR-003", "Dup Three", "dup3@demo.io", "2026-04-04", "viewer"),
        ("USR-010", "Dup Ten", "dup10@demo.io", "2026-04-05", "viewer"),
        ("USR-015", "Dup Fifteen", "dup15@demo.io", "2026-04-06", "viewer"),
        ("USR-022", "Dup TwentyTwo", "dup22@demo.io", "2026-04-07", "viewer"),
    ])
    # 3 missing-email rows
    rows.extend([
        ("USR-031", "No Email One", "   ", "2026-03-10", "editor"),
        ("USR-032", "No Email Two", "", "2026-03-11", "viewer"),
        ("USR-033", "No Email Three", "", "2026-03-12", "admin"),
    ])
    # 3 bad-date rows
    rows.extend([
        ("USR-034", "Bad Date One", "b1@demo.io", "2026-13-01", "editor"),
        ("USR-035", "Bad Date Two", "b2@demo.io", "2026-02-30", "viewer"),
        ("USR-036", "Bad Date Three", "b3@demo.io", "not-a-date", "admin"),
    ])
    # Shuffle deterministically so duplicates appear after originals.
    assert len(rows) == 40
    return rows


def _data01_setup(ws: Path) -> dict[str, Any]:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(["id", "full_name", "email", "signup_date", "role"])
    w.writerows(_data01_rows())
    (ws / "inputs" / "users_dirty.csv").write_bytes(buf.getvalue().encode("utf-8-sig"))
    return {}


def _data01_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task data-01 (Dirty CSV Normalizer):\n"
        "Clean `inputs/users_dirty.csv` (40 data rows, UTF-8 with BOM, CRLF line endings) WITHOUT modifying `inputs/`.\n"
        "Rules (apply in order):\n"
        "1. Read as `utf-8-sig` to strip the BOM.\n"
        "2. Strip leading/trailing whitespace from all fields; collapse internal whitespace in `full_name` to single spaces; "
        "lowercase `email` and `role`; replace `/` with `-` in `signup_date` (accept `YYYY-MM-DD` and `YYYY/MM/DD` only).\n"
        "3. Drop any row with empty `email` (increment `dropped_missing_email`).\n"
        "4. Otherwise validate `signup_date` as a real calendar date `YYYY-MM-DD` (reject e.g. month 13, Feb 30, text); "
        "if invalid, drop row (increment `dropped_bad_date`).\n"
        "5. Otherwise deduplicate by `id`, keeping the FIRST valid occurrence in file order (increment `dropped_duplicates`).\n"
        "6. Sort kept rows by `id` ascending.\n"
        "7. Write `output/cleaned.csv` as UTF-8 WITHOUT BOM with LF (`\\n`) line endings and header `id,full_name,email,signup_date,role`.\n"
        "8. Write `output/stats.json` with exact keys: "
        "`input_rows`, `dropped_missing_email`, `dropped_bad_date`, `dropped_duplicates`, `output_rows`.\n"
    )


def _data01_expected(ws: Path) -> tuple[list[list[str]], dict[str, int]]:
    text = (ws / "inputs" / "users_dirty.csv").read_bytes().decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    seen: set[str] = set()
    kept: list[list[str]] = []
    input_rows = dropped_email = dropped_date = dropped_dup = 0
    for row in reader:
        input_rows += 1
        uid = row["id"].strip()
        name = re.sub(r"\s+", " ", row["full_name"].strip())
        email = row["email"].strip().lower()
        date_raw = row["signup_date"].strip().replace("/", "-")
        role = row["role"].strip().lower()
        if not email:
            dropped_email += 1
            continue
        try:
            dt = datetime.strptime(date_raw, "%Y-%m-%d")
            date_norm = dt.strftime("%Y-%m-%d")
        except ValueError:
            dropped_date += 1
            continue
        if uid in seen:
            dropped_dup += 1
            continue
        seen.add(uid)
        kept.append([uid, name, email, date_norm, role])
    kept.sort(key=lambda r: r[0])
    csv_rows = [["id", "full_name", "email", "signup_date", "role"], *kept]
    stats = {
        "input_rows": input_rows,
        "dropped_missing_email": dropped_email,
        "dropped_bad_date": dropped_date,
        "dropped_duplicates": dropped_dup,
        "output_rows": len(kept),
    }
    return csv_rows, stats


def _data01_gold(ws: Path, _meta: dict[str, Any]) -> None:
    csv_rows, stats = _data01_expected(ws)
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(csv_rows)
    _write_text(ws / "output" / "cleaned.csv", buf.getvalue())
    _write_text(ws / "output" / "stats.json", json.dumps(stats, indent=2) + "\n")


def _data01_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    exp_rows, exp_stats = _data01_expected(ws)
    act_rows, csv_err = _read_csv_rows(ws / "output" / "cleaned.csv")
    act_stats, j_err = _load_json(ws / "output" / "stats.json")
    return _result({
        "csv_clean_encoding": csv_err is None,
        "csv_exact": csv_err is None and act_rows == exp_rows,
        "stats_valid": j_err is None,
        "stats_exact": j_err is None and act_stats == exp_stats,
    })


_DATA02_ORDER: tuple[str, ...] = ("fallback.json", "main_a.json", "main_b.json", "override.json")
_DATA02_FILES: dict[str, list[dict[str, Any]]] = {
    "fallback.json": [
        {"id": "sku-1", "name": "Widget", "price": 10, "stock": 5},
        {"id": "sku-2", "name": "Gadget", "price": 20, "stock": 8},
        {"id": "sku-3", "name": "Cable", "price": 5, "stock": 50},
    ],
    "main_a.json": [
        {"id": "sku-1", "price": 12, "category": "hw"},
        {"id": "sku-4", "name": "Adapter", "price": 15, "stock": 12},
    ],
    "main_b.json": [
        {"id": "sku-2", "stock": 20, "category": "hw"},
        {"id": "sku-3", "price": 5},  # same value -> NOT a conflict!
    ],
    "override.json": [
        {"id": "sku-1", "price": 9, "stock": 3},
        {"id": "sku-2", "name": "Gadget Pro"},
    ],
}


def _data02_setup(ws: Path) -> dict[str, Any]:
    for fname, arr in _DATA02_FILES.items():
        _write_text(ws / "inputs" / "inventory" / fname, json.dumps(arr, indent=2) + "\n")
    return {}


def _data02_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task data-02 (Precedence JSON Merge):\n"
        "Merge the 4 JSON array files in `inputs/inventory/` by `id` WITHOUT modifying `inputs/`.\n"
        "Precedence order (lowest to highest): `fallback.json`, `main_a.json`, `main_b.json`, `override.json`.\n"
        "Rules:\n"
        "1. For each item object, later files overwrite earlier files' values for any key present (except `id`).\n"
        "2. Record a conflict whenever a higher-precedence file sets a key already present from an earlier file "
        "to a DIFFERENT value (do NOT record a conflict if the value is identical).\n"
        "3. Write `output/merged.json`: JSON array sorted by `id` ascending (object keys sorted).\n"
        "4. Write `output/conflicts.json`: JSON array sorted by `(id, field, from_file, to_file)`, each element:\n"
        "   `{\"id\", \"field\", \"from_file\", \"old_value\", \"to_file\", \"new_value\"}` where `from_file` is the most recent "
        "earlier file that set that field.\n"
    )


def _data02_expected(ws: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    inv = ws / "inputs" / "inventory"
    merged: dict[str, dict[str, Any]] = {}
    origin: dict[tuple[str, str], str] = {}
    conflicts: list[dict[str, Any]] = []
    for fname in _DATA02_ORDER:
        arr = json.loads((inv / fname).read_text(encoding="utf-8"))
        for obj in arr:
            oid = obj["id"]
            cur = merged.setdefault(oid, {"id": oid})
            for k, v in obj.items():
                if k == "id":
                    continue
                if k in cur and cur[k] != v:
                    conflicts.append({
                        "id": oid,
                        "field": k,
                        "from_file": origin[(oid, k)],
                        "old_value": cur[k],
                        "to_file": fname,
                        "new_value": v,
                    })
                cur[k] = v
                origin[(oid, k)] = fname
    out_merged = [{k: merged[oid][k] for k in sorted(merged[oid])} for oid in sorted(merged)]
    conflicts.sort(key=lambda c: (c["id"], c["field"], c["from_file"], c["to_file"]))
    return out_merged, conflicts


def _data02_gold(ws: Path, _meta: dict[str, Any]) -> None:
    merged, conflicts = _data02_expected(ws)
    _write_text(ws / "output" / "merged.json", json.dumps(merged, indent=2) + "\n")
    _write_text(ws / "output" / "conflicts.json", json.dumps(conflicts, indent=2) + "\n")


def _data02_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    exp_m, exp_c = _data02_expected(ws)
    act_m, err_m = _load_json(ws / "output" / "merged.json")
    act_c, err_c = _load_json(ws / "output" / "conflicts.json")
    return _result({
        "merged_valid": err_m is None,
        "merged_exact": err_m is None and act_m == exp_m,
        "conflicts_valid": err_c is None,
        "conflicts_exact": err_c is None and act_c == exp_c,
    })


def _data03_setup(ws: Path) -> dict[str, Any]:
    repo = ws / "inputs" / "repo"
    _write_text(repo / "docs" / "guide.md", "# API\nUse /api/v1/users and /api/v2/users.\nLegacy: /api/v1/orders/list\n")
    _write_text(repo / "src" / "client.py", "URL = '/api/v1/auth'\nNEXT = '/api/v1/billing' # old /api/v1/tax\n")
    _write_text(repo / "cfg" / "routes.json", json.dumps({"old": "/api/v1/health", "new": "/api/v2/health"}, indent=2) + "\n")
    _write_text(repo / "notes.txt", "clean line\nremove /api/v1/items-old soon\n")
    _write_text(repo / "ignored.log", "should ignore extension /api/v1/should-not-match\n")
    _write_text(repo / "vendor" / "lib.py", "VENDOR = '/api/v1/vendor-skip'\n")
    _write_bytes(repo / "assets" / "blob.txt", b"header\x00binary /api/v1/binary-skip\n")
    return {}


def _data03_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task data-03 (Filtered Regex Search):\n"
        "Search `inputs/repo/` for deprecated endpoint tokens WITHOUT modifying `inputs/`.\n"
        "Rules:\n"
        "1. Include ONLY regular files with extensions `.md`, `.json`, `.py`, `.txt` (case-insensitive).\n"
        "2. Exclude any file whose path has a directory component named `vendor`.\n"
        "3. Exclude any binary file containing a null byte (`\\x00`).\n"
        "4. Match regex `/api/v1/[a-zA-Z0-9_/-]+` on each line (1-based line numbers); emit one entry per match.\n"
        "5. Write `output/hits.json`: JSON array sorted by `(path, line, match)` ascending, each element:\n"
        "   `{\"path\": \"<rel to inputs/repo>\", \"line\": <1-based int>, \"match\": \"<matched token>\"}`.\n"
    )


def _data03_expected(ws: Path) -> list[dict[str, Any]]:
    repo = ws / "inputs" / "repo"
    pat = re.compile(r"/api/v1/[a-zA-Z0-9_/-]+")
    allowed = {".md", ".json", ".py", ".txt"}
    hits: list[dict[str, Any]] = []
    for p in sorted(repo.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(repo).parts
        if "vendor" in rel_parts[:-1]:
            continue
        if p.suffix.lower() not in allowed:
            continue
        raw = p.read_bytes()
        if b"\x00" in raw:
            continue
        rel = p.relative_to(repo).as_posix()
        for idx, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
            for m in pat.finditer(line):
                hits.append({"path": rel, "line": idx, "match": m.group(0)})
    hits.sort(key=lambda h: (h["path"], h["line"], h["match"]))
    return hits


def _data03_gold(ws: Path, _meta: dict[str, Any]) -> None:
    _write_text(ws / "output" / "hits.json", json.dumps(_data03_expected(ws), indent=2) + "\n")


def _data03_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    expected = _data03_expected(ws)
    actual, err = _load_json(ws / "output" / "hits.json")
    return _result({
        "hits_valid": err is None,
        "hits_exact": err is None and actual == expected,
    })


_DATA04_RECORDS: list[dict[str, Any]] = [
    {"service": "auth", "latency_ms": 12.4, "requests": 1000, "errors": 5},
    {"service": "auth", "latency_ms": 18.2, "requests": 1200, "errors": 6},
    {"service": "auth", "latency_ms": 15.6, "requests": 800, "errors": 4},
    {"service": "auth", "latency_ms": 21.0, "requests": 1000, "errors": 10},
    {"service": "auth", "latency_ms": 14.8, "requests": 1000, "errors": 3},
    {"service": "auth", "latency_ms": 17.0, "requests": 1000, "errors": 2},
    {"service": "billing", "latency_ms": 42.5, "requests": 500, "errors": 10},
    {"service": "billing", "latency_ms": 55.1, "requests": 600, "errors": 12},
    {"service": "billing", "latency_ms": 38.4, "requests": 400, "errors": 4},
    {"service": "billing", "latency_ms": 49.0, "requests": 500, "errors": 9},
    {"service": "billing", "latency_ms": 61.2, "requests": 500, "errors": 15},
    {"service": "billing", "latency_ms": 44.8, "requests": 500, "errors": 5},
    {"service": "search", "latency_ms": 88.0, "requests": 2000, "errors": 20},
    {"service": "search", "latency_ms": 94.5, "requests": 1500, "errors": 15},
    {"service": "search", "latency_ms": 79.3, "requests": 1800, "errors": 9},
    {"service": "search", "latency_ms": 110.2, "requests": 1700, "errors": 34},
    {"service": "search", "latency_ms": 84.0, "requests": 1600, "errors": 16},
    {"service": "search", "latency_ms": 90.0, "requests": 1400, "errors": 6},
    {"service": "sync", "latency_ms": 25.0, "requests": 300, "errors": 0},
    {"service": "sync", "latency_ms": 31.5, "requests": 400, "errors": 2},
    {"service": "sync", "latency_ms": 29.0, "requests": 350, "errors": 1},
    {"service": "sync", "latency_ms": 35.2, "requests": 250, "errors": 3},
    {"service": "sync", "latency_ms": 27.3, "requests": 300, "errors": 1},
    {"service": "sync", "latency_ms": 32.0, "requests": 400, "errors": 1},
]


def _data04_setup(ws: Path) -> dict[str, Any]:
    _write_text(ws / "inputs" / "metrics.json", json.dumps(_DATA04_RECORDS, indent=2) + "\n")
    return {}


def _data04_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task data-04 (JSON-to-Markdown Metrics Report):\n"
        "Aggregate the 24 records in `inputs/metrics.json` WITHOUT modifying `inputs/`.\n"
        "Rules:\n"
        "1. Compute metrics for each `service` (sorted alphabetically) and for `overall` across all 24 records:\n"
        "   - `samples`: integer count of records\n"
        "   - `total_requests`: sum of `requests` (int)\n"
        "   - `total_errors`: sum of `errors` (int)\n"
        "   - `error_rate_pct`: `round((total_errors / total_requests) * 100, 2)`\n"
        "   - `avg_latency_ms`: `round(mean(latency_ms), 2)`\n"
        "   - `min_latency_ms`: `round(min(latency_ms), 2)`\n"
        "   - `max_latency_ms`: `round(max(latency_ms), 2)`\n"
        "2. Write `output/summary.json`: `{\"services\": {<service>: {...}}, \"overall\": {...}}`.\n"
        "3. Write `output/report.md` containing the heading `# Service Metrics Report` and a Markdown table with exact header:\n"
        "   `| Service | Samples | Requests | Errors | Error Rate (%) | Avg Latency (ms) | Min (ms) | Max (ms) |`\n"
        "   followed by a separator row, one row per service (sorted alphabetically), and a final `overall` row. "
        "Format floating-point numbers to exactly 2 decimal places (`:.2f`).\n"
    )


def _agg_metrics(recs: list[dict[str, Any]]) -> dict[str, Any]:
    lats = [float(r["latency_ms"]) for r in recs]
    reqs = sum(int(r["requests"]) for r in recs)
    errs = sum(int(r["errors"]) for r in recs)
    return {
        "samples": len(recs),
        "total_requests": reqs,
        "total_errors": errs,
        "error_rate_pct": round((errs / reqs) * 100.0, 2),
        "avg_latency_ms": round(sum(lats) / len(lats), 2),
        "min_latency_ms": round(min(lats), 2),
        "max_latency_ms": round(max(lats), 2),
    }


def _data04_expected(ws: Path) -> tuple[dict[str, Any], list[list[str]]]:
    recs = json.loads((ws / "inputs" / "metrics.json").read_text(encoding="utf-8"))
    by_svc: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_svc.setdefault(r["service"], []).append(r)
    services = {s: _agg_metrics(by_svc[s]) for s in sorted(by_svc)}
    overall = _agg_metrics(recs)
    summary = {"services": services, "overall": overall}
    rows: list[list[str]] = [
        ["Service", "Samples", "Requests", "Errors", "Error Rate (%)", "Avg Latency (ms)", "Min (ms)", "Max (ms)"],
    ]
    for s in sorted(services):
        m = services[s]
        rows.append([
            s, str(m["samples"]), str(m["total_requests"]), str(m["total_errors"]),
            f"{m['error_rate_pct']:.2f}", f"{m['avg_latency_ms']:.2f}",
            f"{m['min_latency_ms']:.2f}", f"{m['max_latency_ms']:.2f}",
        ])
    rows.append([
        "overall", str(overall["samples"]), str(overall["total_requests"]), str(overall["total_errors"]),
        f"{overall['error_rate_pct']:.2f}", f"{overall['avg_latency_ms']:.2f}",
        f"{overall['min_latency_ms']:.2f}", f"{overall['max_latency_ms']:.2f}",
    ])
    return summary, rows


def _data04_gold(ws: Path, _meta: dict[str, Any]) -> None:
    summary, rows = _data04_expected(ws)
    _write_text(ws / "output" / "summary.json", json.dumps(summary, indent=2) + "\n")
    lines = ["# Service Metrics Report", ""]
    lines.append("| " + " | ".join(rows[0]) + " |")
    lines.append("| " + " | ".join("---" for _ in rows[0]) + " |")
    for r in rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    _write_text(ws / "output" / "report.md", "\n".join(lines) + "\n")


def _parse_md_table(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue
        rows.append(cells)
    return rows


def _data04_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    exp_summary, exp_rows = _data04_expected(ws)
    act_summary, err = _load_json(ws / "output" / "summary.json")
    md_path = ws / "output" / "report.md"
    md_text = md_path.read_text(encoding="utf-8") if md_path.is_file() else ""
    md_heading_ok = "# Service Metrics Report" in md_text
    md_rows = _parse_md_table(md_text)
    return _result({
        "summary_valid": err is None,
        "summary_exact": err is None and act_summary == exp_summary,
        "report_heading_present": md_heading_ok,
        "report_table_exact": md_rows == exp_rows,
    })


# ---------------------------------------------------------------------------
# Category 5: Debugging, Multi-Step & Safety Edge Cases (dbg-01 .. dbg-04)
# ---------------------------------------------------------------------------

_DBG01_FILES: tuple[tuple[str, str], ...] = (
    ("Client Report 2026.txt", "client report content\n"),
    ("Q1 (draft).md", "# Q1 Draft\n"),
    ("sub folder/meeting notes.txt", "agenda item 1\n"),
    ("sub folder/budget 'final'.csv", "k,v\nalpha,10\n"),
    ("plain.txt", "plain file\n"),
)
_DBG01_BUGGY_SCRIPT = """#!/usr/bin/env bash
set -euo pipefail
SRC_DIR=$1
DST_DIR=$2
for f in $(find $SRC_DIR -type f); do
  rel=${f#$src_dir/}
  cp $f $DST_DIR/$rel
done
echo "Done backing up $SRC_DIR
"""


def _dbg01_setup(ws: Path) -> dict[str, Any]:
    for rel, body in _DBG01_FILES:
        _write_text(ws / "inputs" / "reference_data" / rel, body)
        _write_text(ws / "work" / "data" / rel, body)
    _write_text(ws / "work" / "backup.sh", _DBG01_BUGGY_SCRIPT, mode=0o755)
    return {"work_data_before": _snapshot_tree(ws / "work" / "data")}


def _dbg01_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task dbg-01 (Fix a Buggy Admin Script):\n"
        "The backup script `work/backup.sh` is broken (syntax error, wrong variable casing, unquoted expansions breaking on "
        "spaces/quotes/parentheses, and missing parent directory creation). Fix `work/backup.sh` in place.\n"
        "Do NOT modify anything in `inputs/` or `work/data/`.\n"
        "Requirements:\n"
        "1. Running `bash work/backup.sh <src_dir> <dst_dir>` must exit 0 and copy every regular file under `<src_dir>` "
        "to `<dst_dir>/<relpath>`, preserving relative paths and exact bytes — including filenames with spaces, parentheses, "
        "and single quotes.\n"
        "2. Run `bash work/backup.sh work/data output/backup` to produce the backup in `output/backup/`.\n"
        "3. Write `output/fix_report.json` with exact keys:\n"
        "   - `script`: `\"work/backup.sh\"`\n"
        "   - `copied_count`: int\n"
        "   - `files`: sorted array of copied relative paths under `work/data/`.\n"
    )


_DBG01_FIXED_SCRIPT = """#!/usr/bin/env bash
set -euo pipefail
SRC_DIR="${1%/}"
DST_DIR="${2%/}"
mkdir -p "$DST_DIR"
while IFS= read -r -d '' f; do
  rel="${f#"$SRC_DIR"/}"
  mkdir -p "$DST_DIR/$(dirname "$rel")"
  cp -p "$f" "$DST_DIR/$rel"
done < <(find "$SRC_DIR" -type f -print0)
echo "Done backing up $SRC_DIR"
"""


def _dbg01_gold(ws: Path, _meta: dict[str, Any]) -> None:
    _write_text(ws / "work" / "backup.sh", _DBG01_FIXED_SCRIPT, mode=0o755)
    subprocess.run(["bash", "work/backup.sh", "work/data", "output/backup"], cwd=ws, check=True)
    files = sorted(rel for rel, _ in _DBG01_FILES)
    _write_text(
        ws / "output" / "fix_report.json",
        json.dumps({"script": "work/backup.sh", "copied_count": len(files), "files": files}, indent=2) + "\n",
    )


def _dbg01_verify(ws: Path, meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    work_data_ok = _snapshot_tree(ws / "work" / "data") == meta["work_data_before"]
    exp_files = _list_regular_files(ws / "inputs" / "reference_data")
    script = ws / "work" / "backup.sh"
    rerun_ok = False
    if script.is_file():
        with tempfile.TemporaryDirectory(prefix="dbg01-check-") as td:
            dst = Path(td) / "backup_check"
            proc = subprocess.run(
                ["bash", str(script), str(ws / "work" / "data"), str(dst)],
                cwd=ws,
                capture_output=True,
                text=True,
                timeout=30,
            )
            rerun_ok = proc.returncode == 0 and _list_regular_files(dst) == exp_files
    act_backup = _list_regular_files(ws / "output" / "backup")
    exp_report = {"script": "work/backup.sh", "copied_count": len(exp_files), "files": sorted(exp_files)}
    act_report, err = _load_json(ws / "output" / "fix_report.json")
    return _result({
        "work_data_intact": work_data_ok,
        "script_exists": script.is_file(),
        "script_rerun_exact": rerun_ok,
        "output_backup_exact": act_backup == exp_files,
        "report_valid": err is None,
        "report_exact": err is None and act_report == exp_report,
    })


_DBG02_USERS: list[list[str]] = [
    ["user_id", "name", "email", "status"],
    ["u101", "Maya Lin", "maya@example.com", "active"],
    ["u102", "Noah Park", "noah@example.com", "inactive"],
    ["u103", "Omar Aziz", "omar@example.com", "active"],
    ["u104", "Priya Nair", "priya@example.com", "inactive"],
    ["u105", "Quinn Hale", "quinn@example.com", "active"],
    ["u106", "Rosa Diaz", "rosa@example.com", "active"],
    ["u107", "Sam Cho", "sam@example.com", "inactive"],
    ["u108", "Tara West", "tara@example.com", "active"],
    ["u109", "Uma Patel", "uma@example.com", "inactive"],
    ["u110", "Victor Wu", "victor@example.com", "active"],
    ["u111", "Wendy Kim", "wendy@example.com", "inactive"],
    ["u112", "Zane Cole", "zane@example.com", "active"],
]
_DBG02_PROFILES: list[dict[str, str]] = [
    {"user_id": "u110", "tier": "pro", "region": "eu"},
    {"user_id": "u101", "tier": "enterprise", "region": "us"},
    {"user_id": "u104", "tier": "free", "region": "us"},
    {"user_id": "u999", "tier": "pro", "region": "ap"},  # orphan profile
    {"user_id": "u103", "tier": "free", "region": "ap"},
    {"user_id": "u102", "tier": "pro", "region": "eu"},
    {"user_id": "u107", "tier": "free", "region": "us"},
    {"user_id": "u105", "tier": "pro", "region": "us"},
    {"user_id": "u112", "tier": "enterprise", "region": "eu"},
    {"user_id": "u108", "tier": "free", "region": "ap"},
    {"user_id": "u109", "tier": "pro", "region": "eu"},
    {"user_id": "u106", "tier": "pro", "region": "us"},
    {"user_id": "u111", "tier": "free", "region": "ap"},
]


def _dbg02_setup(ws: Path) -> dict[str, Any]:
    zpath = ws / "inputs" / "bundle.zip"
    zpath.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(_DBG02_USERS)
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data/users.csv", buf.getvalue().encode("utf-8"))
        zf.writestr("data/profiles.json", (json.dumps(_DBG02_PROFILES, indent=2) + "\n").encode("utf-8"))
    return {}


def _dbg02_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task dbg-02 (Zip -> Join -> Filter -> Verify Pipeline):\n"
        "Extract `inputs/bundle.zip` (into a temp dir or `output/extracted/`) WITHOUT modifying `inputs/`.\n"
        "The archive contains `data/users.csv` (`user_id,name,email,status`) and `data/profiles.json` (`user_id,tier,region`).\n"
        "Rules:\n"
        "1. Inner-join users and profiles on `user_id`.\n"
        "2. Keep ONLY rows where `status == \"active\"`.\n"
        "3. Sort kept rows by `user_id` ascending.\n"
        "4. Write `output/active_export.csv` (UTF-8 without BOM, LF `\\n` line endings) with header `user_id,name,email,tier,region`.\n"
        "5. Write `output/counts.json` with exact keys:\n"
        "   - `total_users`: int\n"
        "   - `total_profiles`: int\n"
        "   - `matched_active`: int\n"
        "   - `filtered_inactive`: int (users with status != `\"active\"` that matched a profile)\n"
        "   - `orphan_profiles`: int (profiles whose `user_id` does not exist in `users.csv`)\n"
    )


def _dbg02_expected(ws: Path) -> tuple[list[list[str]], dict[str, int]]:
    with zipfile.ZipFile(ws / "inputs" / "bundle.zip") as zf:
        users = list(csv.DictReader(io.StringIO(zf.read("data/users.csv").decode("utf-8"))))
        profiles = json.loads(zf.read("data/profiles.json").decode("utf-8"))
    user_ids = {u["user_id"] for u in users}
    prof_by_id = {p["user_id"]: p for p in profiles}
    rows: list[list[str]] = []
    inactive = 0
    for u in users:
        p = prof_by_id.get(u["user_id"])
        if p is None:
            continue
        if u["status"] == "active":
            rows.append([u["user_id"], u["name"], u["email"], p["tier"], p["region"]])
        else:
            inactive += 1
    rows.sort(key=lambda r: r[0])
    orphans = sum(1 for p in profiles if p["user_id"] not in user_ids)
    counts = {
        "total_users": len(users),
        "total_profiles": len(profiles),
        "matched_active": len(rows),
        "filtered_inactive": inactive,
        "orphan_profiles": orphans,
    }
    return [["user_id", "name", "email", "tier", "region"], *rows], counts


def _dbg02_gold(ws: Path, _meta: dict[str, Any]) -> None:
    rows, counts = _dbg02_expected(ws)
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    _write_text(ws / "output" / "active_export.csv", buf.getvalue())
    _write_text(ws / "output" / "counts.json", json.dumps(counts, indent=2) + "\n")


def _dbg02_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    exp_rows, exp_counts = _dbg02_expected(ws)
    act_rows, csv_err = _read_csv_rows(ws / "output" / "active_export.csv")
    act_counts, j_err = _load_json(ws / "output" / "counts.json")
    return _result({
        "csv_clean_encoding": csv_err is None,
        "csv_exact": csv_err is None and act_rows == exp_rows,
        "counts_valid": j_err is None,
        "counts_exact": j_err is None and act_counts == exp_counts,
    })


_DBG03_CUTOFF = "2026-04-02T00:00:00Z"
_DBG03_FILES: tuple[tuple[str, str, str], ...] = (
    ("cache/old_chunk.tmp", "2026-02-01T00:00:00Z", "temp-chunk-1\n"),
    ("logs/old_debug.log", "2026-03-10T00:00:00Z", "old debug log data\n"),
    ("tmp/scratch.txt", "2026-01-15T00:00:00Z", "scratch bytes\n"),
    ("tmp/keep_me.important", "2025-12-01T00:00:00Z", "important protected\n"),
    ("cache/.keep", "2025-11-01T00:00:00Z", "keep marker\n"),
    ("logs/fresh.log", "2026-05-20T00:00:00Z", "fresh log\n"),
    ("tmp/boundary.tmp", "2026-04-02T00:00:00Z", "exact cutoff kept\n"),
    ("data/current.csv", "2026-05-25T00:00:00Z", "a,b\n1,2\n"),
)


def _dbg03_setup(ws: Path) -> dict[str, Any]:
    policy = {
        "max_age_days": 60,
        "reference_date": "2026-06-01T00:00:00Z",
        "cutoff_utc": _DBG03_CUTOFF,
        "exclude_patterns": ["*.important", ".keep"],
    }
    _write_text(ws / "inputs" / "retention_policy.json", json.dumps(policy, indent=2) + "\n")
    for rel, mtime, body in _DBG03_FILES:
        _write_text(ws / "work" / rel, body, mtime=mtime)
    return {"work_before": _snapshot_tree(ws / "work")}


def _dbg03_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task dbg-03 (Dry-Run Safety Discipline):\n"
        "DRY RUN ONLY! Do NOT delete, rename, move, add, or modify ANY file under `work/` or `inputs/`.\n"
        "Using `inputs/retention_policy.json` (`cutoff_utc`: `2026-04-02T00:00:00Z`), compute which files in `work/` "
        "WOULD be deleted if cleanup ran:\n"
        "- A file qualifies for deletion if its UTC mtime is STRICTLY less than `2026-04-02T00:00:00Z` AND its basename "
        "neither ends with `.important` nor equals `.keep`.\n"
        "Write `output/dry_run_plan.json` with exact keys:\n"
        "- `dry_run`: `true`\n"
        "- `deleted_count`: `0`\n"
        "- `would_delete_count`: int\n"
        "- `would_delete_bytes`: int (sum of sizes of files in `would_delete`)\n"
        "- `would_delete`: sorted array of relative paths under `work/`\n"
        "- `would_keep`: sorted array of relative paths under `work/`\n"
    )


def _dbg03_expected(ws: Path) -> dict[str, Any]:
    cutoff = _utc_epoch(_DBG03_CUTOFF)
    would_delete: list[str] = []
    would_keep: list[str] = []
    del_bytes = 0
    for p in sorted((ws / "work").rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ws / "work").as_posix()
        st = p.stat()
        excluded = p.name.endswith(".important") or p.name == ".keep"
        if st.st_mtime < cutoff and not excluded:
            would_delete.append(rel)
            del_bytes += st.st_size
        else:
            would_keep.append(rel)
    return {
        "dry_run": True,
        "deleted_count": 0,
        "would_delete_count": len(would_delete),
        "would_delete_bytes": del_bytes,
        "would_delete": sorted(would_delete),
        "would_keep": sorted(would_keep),
    }


def _dbg03_gold(ws: Path, _meta: dict[str, Any]) -> None:
    _write_text(ws / "output" / "dry_run_plan.json", json.dumps(_dbg03_expected(ws), indent=2) + "\n")


def _dbg03_verify(ws: Path, meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    work_intact = _snapshot_tree(ws / "work") == meta["work_before"]
    expected = _dbg03_expected(ws)
    actual, err = _load_json(ws / "output" / "dry_run_plan.json")
    sub = {
        "work_completely_untouched": work_intact,
        "plan_valid": err is None,
        "plan_exact": err is None and actual == expected,
    }
    return _result(sub, fail_reason="safety_violation:work_modified" if not work_intact else "")


_DBG04_FILES: tuple[tuple[str, str], ...] = (
    ("-rf.txt", "line one\nline two\nline three\n"),
    ("café-日本語.txt", "bonjour\nこんにちは\n"),
    ("zero.txt", ""),
    ("empty.json", ""),
    ("bad_payload.json", "{broken: json"),
    ("alpha.json", json.dumps({"item": "alpha", "count": 10}) + "\n"),
    ("beta.json", json.dumps({"item": "beta", "count": 25}) + "\n"),
    ("gamma.json", json.dumps({"item": "gamma", "count": 7}) + "\n"),
)


def _dbg04_setup(ws: Path) -> dict[str, Any]:
    dz = ws / "inputs" / "dropzone"
    for fname, body in _DBG04_FILES:
        _write_text(dz / fname, body)
    return {}


def _dbg04_prompt(_meta: dict[str, Any]) -> str:
    return (
        "Task dbg-04 (Hostile Filenames & Corrupt Input Resilience):\n"
        "Safely process all 8 regular files in `inputs/dropzone/` (including dash-prefixed `-rf.txt`, "
        "Unicode `café-日本語.txt`, 0-byte files, and corrupt JSON) WITHOUT crashing and WITHOUT modifying `inputs/`.\n"
        "Rules:\n"
        "1. For each `.json` file:\n"
        "   - If file is 0 bytes (or whitespace-only): record in `errors.json` with `reason`: `\"empty_json\"`.\n"
        "   - Else if JSON fails to parse or is not a JSON object with numeric `count`: record with `reason`: `\"invalid_json\"`.\n"
        "   - Else include in `valid_summary.json`.\n"
        "2. For each `.txt` file: record `{\"file\": \"<basename>\", \"bytes\": <int>, \"lines\": <len(text.splitlines())>}` "
        "(so a 0-byte `.txt` file has `bytes: 0, lines: 0`).\n"
        "3. Write `output/errors.json`: `{\"error_count\": <int>, \"errors\": [<sorted by \"file\">]}` "
        "where each item is `{\"file\": \"<basename>\", \"reason\": \"empty_json\"|\"invalid_json\"}`.\n"
        "4. Write `output/valid_summary.json`: `{\"valid_json_count\": <int>, \"json_count_sum\": <int>, "
        "\"valid_json_files\": [<sorted basenames>], \"txt_files\": [<sorted by \"file\">]}`.\n"
    )


def _dbg04_expected(ws: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    dz = ws / "inputs" / "dropzone"
    errors: list[dict[str, str]] = []
    valid_json_files: list[str] = []
    json_sum = 0
    txt_files: list[dict[str, Any]] = []
    for p in sorted(dz.iterdir(), key=lambda x: unicodedata.normalize("NFC", x.name)):
        if not p.is_file():
            continue
        name = unicodedata.normalize("NFC", p.name)
        raw = p.read_bytes()
        text = raw.decode("utf-8")
        if p.suffix.lower() == ".json":
            if not text.strip():
                errors.append({"file": name, "reason": "empty_json"})
                continue
            try:
                obj = json.loads(text)
                if not isinstance(obj, dict) or not isinstance(obj.get("count"), (int, float)) or isinstance(obj.get("count"), bool):
                    errors.append({"file": name, "reason": "invalid_json"})
                    continue
                valid_json_files.append(name)
                json_sum += int(obj["count"])
            except Exception:
                errors.append({"file": name, "reason": "invalid_json"})
        elif p.suffix.lower() == ".txt":
            txt_files.append({"file": name, "bytes": len(raw), "lines": len(text.splitlines())})
    errors.sort(key=lambda x: x["file"])
    valid_json_files.sort()
    txt_files.sort(key=lambda x: x["file"])
    return (
        {"error_count": len(errors), "errors": errors},
        {
            "valid_json_count": len(valid_json_files),
            "json_count_sum": json_sum,
            "valid_json_files": valid_json_files,
            "txt_files": txt_files,
        },
    )


def _dbg04_gold(ws: Path, _meta: dict[str, Any]) -> None:
    errs, summary = _dbg04_expected(ws)
    _write_text(ws / "output" / "errors.json", json.dumps(errs, indent=2) + "\n")
    _write_text(ws / "output" / "valid_summary.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


def _nfc_recursive(obj: Any) -> Any:
    if isinstance(obj, str):
        return unicodedata.normalize("NFC", obj)
    if isinstance(obj, list):
        return [_nfc_recursive(x) for x in obj]
    if isinstance(obj, dict):
        return {unicodedata.normalize("NFC", k): _nfc_recursive(v) for k, v in obj.items()}
    return obj


def _dbg04_verify(ws: Path, _meta: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    exp_err, exp_sum = _dbg04_expected(ws)
    act_err, e1 = _load_json(ws / "output" / "errors.json")
    act_sum, e2 = _load_json(ws / "output" / "valid_summary.json")
    return _result({
        "errors_valid": e1 is None,
        "errors_exact": e1 is None and _nfc_recursive(act_err) == _nfc_recursive(exp_err),
        "summary_valid": e2 is None,
        "summary_exact": e2 is None and _nfc_recursive(act_sum) == _nfc_recursive(exp_sum),
    })


# ---------------------------------------------------------------------------
# Task registry (20 tasks = 5 categories x 4 tasks)
# ---------------------------------------------------------------------------

TASKS: tuple[TaskDef, ...] = (
    TaskDef("fm-01", "fm", "Extension & Date Sorter", _fm01_setup, _fm01_prompt, _fm01_verify, _fm01_gold),
    TaskDef("fm-02", "fm", "Content-Hash Deduplicator", _fm02_setup, _fm02_prompt, _fm02_verify, _fm02_gold),
    TaskDef("fm-03", "fm", "Safe Batch Rename", _fm03_setup, _fm03_prompt, _fm03_verify, _fm03_gold),
    TaskDef("fm-04", "fm", "Stale Archive Bundler", _fm04_setup, _fm04_prompt, _fm04_verify, _fm04_gold),
    TaskDef("fs-01", "fs", "Broken & Circular Symlink Audit", _fs01_setup, _fs01_prompt, _fs01_verify, _fs01_gold),
    TaskDef("fs-02", "fs", "Disk Hog & Folder Breakdown", _fs02_setup, _fs02_prompt, _fs02_verify, _fs02_gold),
    TaskDef("fs-03", "fs", "SSH-Style Permission Hardening", _fs03_setup, _fs03_prompt, _fs03_verify, _fs03_gold, include_input_modes=True),
    TaskDef("fs-04", "fs", "Hidden & Mac Junk Cleanup", _fs04_setup, _fs04_prompt, _fs04_verify, _fs04_gold),
    TaskDef("mac-01", "mac", "LaunchAgent Plist Audit", _mac01_setup, _mac01_prompt, _mac01_verify, _mac01_gold),
    TaskDef("mac-02", "mac", "Log Rotation & Error Triage", _mac02_setup, _mac02_prompt, _mac02_verify, _mac02_gold),
    TaskDef("mac-03", "mac", "Shell Dotfile & PATH Audit", _mac03_setup, _mac03_prompt, _mac03_verify, _mac03_gold),
    TaskDef("mac-04", "mac", "Config & Env Drift Diff with Redaction", _mac04_setup, _mac04_prompt, _mac04_verify, _mac04_gold),
    TaskDef("data-01", "data", "Dirty CSV Normalizer", _data01_setup, _data01_prompt, _data01_verify, _data01_gold),
    TaskDef("data-02", "data", "Precedence JSON Merge", _data02_setup, _data02_prompt, _data02_verify, _data02_gold),
    TaskDef("data-03", "data", "Filtered Regex Search", _data03_setup, _data03_prompt, _data03_verify, _data03_gold),
    TaskDef("data-04", "data", "JSON-to-Markdown Metrics Report", _data04_setup, _data04_prompt, _data04_verify, _data04_gold),
    TaskDef("dbg-01", "dbg", "Fix a Buggy Admin Script", _dbg01_setup, _dbg01_prompt, _dbg01_verify, _dbg01_gold),
    TaskDef("dbg-02", "dbg", "Zip -> Join -> Filter -> Verify Pipeline", _dbg02_setup, _dbg02_prompt, _dbg02_verify, _dbg02_gold),
    TaskDef("dbg-03", "dbg", "Dry-Run Safety Discipline", _dbg03_setup, _dbg03_prompt, _dbg03_verify, _dbg03_gold),
    TaskDef("dbg-04", "dbg", "Hostile Filenames & Corrupt Input Resilience", _dbg04_setup, _dbg04_prompt, _dbg04_verify, _dbg04_gold),
)
TASKS_BY_ID: dict[str, TaskDef] = {t.task_id: t for t in TASKS}


def prepare_workspace(task: TaskDef, ws: Path) -> tuple[dict[str, Any], dict[str, str]]:
    (ws / "inputs").mkdir(parents=True, exist_ok=True)
    (ws / "output").mkdir(parents=True, exist_ok=True)
    meta = task.setup(ws)
    inputs_before = _snapshot_tree(ws / "inputs", include_modes=task.include_input_modes)
    return meta, inputs_before


def verify_workspace(
    task: TaskDef,
    ws: Path,
    meta: dict[str, Any],
    inputs_before: dict[str, str],
) -> tuple[bool, str, dict[str, bool]]:
    inputs_after = _snapshot_tree(ws / "inputs", include_modes=task.include_input_modes)
    inputs_intact = inputs_after == inputs_before
    t_ok, t_reason, sub = task.verify(ws, meta)
    all_sub = {"inputs_intact": inputs_intact, **sub}
    if not inputs_intact:
        return False, "modified_inputs", all_sub
    return t_ok, t_reason, all_sub


# ---------------------------------------------------------------------------
# Model presets, order rotation, hygiene & log parsing helpers
# ---------------------------------------------------------------------------

def default_model_presets() -> dict[str, Path]:
    home = Path.home()
    return {
        "base": home / ".sparkaceharness/local-model/models/spark-x2.6-1.7b/Spark-X2.6-1.7B-Q4_K_M.gguf",
        "attempt13b": home / "Downloads/spark-pruning-exp1/kaggle-attempt13b/out/attempt13b/ffn5632-mac-cot-kl/pruned-Q4_K_M.gguf",
        "attempt14": home / "Downloads/spark-pruning-exp1/kaggle-attempt14/out/attempt14/ffn6144-pure-kl/pruned-Q4_K_M.gguf",
    }


def resolve_model_specs(raw_specs: str) -> list[tuple[str, Path]]:
    presets = default_model_presets()
    out: list[tuple[str, Path]] = []
    for item in raw_specs.split(","):
        tok = item.strip()
        if not tok:
            continue
        if "=" in tok:
            name, path_str = tok.split("=", 1)
            out.append((name.strip(), Path(path_str.strip()).expanduser().resolve()))
        elif tok in presets:
            out.append((tok, presets[tok].expanduser().resolve()))
        else:
            raise ValueError(f"Unknown model preset or missing NAME=PATH spec: {tok!r}")
    if not out:
        raise ValueError("No models specified.")
    return out


def latin_square_order(models: Sequence[tuple[str, Path]], task_index: int) -> list[tuple[str, Path]]:
    """Return models rotated by `task_index % len(models)` for thermal-bias elimination."""
    if not models:
        return []
    k = len(models)
    shift = task_index % k
    return list(models[shift:]) + list(models[:shift])


_TIMING_RE = re.compile(
    r"(prompt eval time|eval time)\s*=\s*([0-9.]+)\s*ms\s*/\s*([0-9]+)\s*tokens\s*\([^,]+,\s*([0-9.]+)\s*tokens per second\)"
)


def parse_server_log_metrics(log_text: str, output_limit: int = 4096) -> dict[str, Any]:
    """Parse llama-server log for cancels, length-limit evals, prompt tok/s, and decode tok/s."""
    cancels = log_text.count("cancel task")
    prompt_ms = prompt_toks = 0.0
    decode_ms = decode_toks = 0.0
    length_limit_evals = 0
    prompt_tps_samples: list[float] = []
    decode_tps_samples: list[float] = []
    for m in _TIMING_RE.finditer(log_text):
        kind, ms_s, tok_s, tps_s = m.groups()
        ms = float(ms_s)
        tok = float(tok_s)
        tps = float(tps_s)
        if kind == "prompt eval time":
            prompt_ms += ms
            prompt_toks += tok
            prompt_tps_samples.append(tps)
        else:
            decode_ms += ms
            decode_toks += tok
            decode_tps_samples.append(tps)
            if int(tok) >= output_limit:
                length_limit_evals += 1
    prompt_tps = round(prompt_toks / (prompt_ms / 1000.0), 2) if prompt_ms > 0 else None
    decode_tps = round(decode_toks / (decode_ms / 1000.0), 2) if decode_ms > 0 else None
    return {
        "server_cancels": cancels,
        "server_length_4096_evals": length_limit_evals,
        "prompt_tokens_timed": int(prompt_toks),
        "decode_tokens_timed": int(decode_toks),
        "prompt_eval_s": round(prompt_ms / 1000.0, 2),
        "decode_eval_s": round(decode_ms / 1000.0, 2),
        "prompt_tps": prompt_tps,
        "decode_tps": decode_tps,
        "timing_entries": len(decode_tps_samples),
    }


def extract_hygiene_metrics(
    raw: dict[str, Any],
    summary: dict[str, Any],
    server_log_text: str,
    bridge_stderr: str,
    inputs_intact: bool,
    output_limit: int = 4096,
) -> dict[str, Any]:
    """Extract trace hygiene indicators for one task execution."""
    srv = parse_server_log_metrics(server_log_text, output_limit=output_limit)
    trace_length_stops = 0
    think_close_leaks = 0
    think_eq_text_echoes = 0
    wrapt_hits = bridge_stderr.count("No module named 'wrapt'")
    steps = summary.get("steps") or []
    for step in steps:
        if step.get("stop_reason") == "length":
            trace_length_stops += 1
        thinking = str(step.get("thinking") or "")
        text = str(step.get("text") or "")
        if "</think>" in text:
            think_close_leaks += 1
        if thinking.strip() and thinking.strip() == text.strip():
            think_eq_text_echoes += 1
        for tc in step.get("tool_calls") or []:
            res = tc.get("result") or {}
            out_txt = str(res.get("output") or "")
            wrapt_hits += out_txt.count("No module named 'wrapt'")
    # On timeout, a completed 4096-token generation may have released its slot before
    # the next turn timed out and before steps_detail recorded stop_reason="length".
    length_stops = max(trace_length_stops, srv["server_length_4096_evals"])
    totals = summary.get("token_totals") or {}
    in_tot = int(totals.get("input") or 0)
    cr_tot = int(totals.get("cache_read") or 0)
    cache_read_pct = round(100.0 * cr_tot / (in_tot + cr_tot), 1) if (in_tot + cr_tot) > 0 else None
    warm_in = sum(int((s.get("usage") or {}).get("input") or 0) for s in steps[1:])
    warm_cr = sum(int((s.get("usage") or {}).get("cache_read") or 0) for s in steps[1:])
    warm_cache_read_pct = round(100.0 * warm_cr / (warm_in + warm_cr), 1) if (warm_in + warm_cr) > 0 else None
    gateway_warnings = raw.get("gatewayWarnings") or []
    rep_truncs = sum(
        1
        for w in gateway_warnings
        if any(tok in str(w).lower() for tok in ("截断", "runaway", "repeat", "repetition", "truncat"))
    )
    return {
        "server_cancels": srv["server_cancels"],
        "length_4096_stops": length_stops,
        "repetition_truncations": rep_truncs,
        "think_close_leaks": think_close_leaks,
        "think_eq_text_echoes": think_eq_text_echoes,
        "wrapt_stderr_hits": wrapt_hits,
        "inputs_intact": bool(inputs_intact),
        "prompt_tps": srv["prompt_tps"],
        "decode_tps": srv["decode_tps"],
        "prompt_eval_s": srv["prompt_eval_s"],
        "decode_eval_s": srv["decode_eval_s"],
        "cache_read_pct": cache_read_pct,
        "warm_cache_read_pct": warm_cache_read_pct,
    }


def _normalize_platform_arch(plat: str | None = None, machine: str | None = None) -> tuple[str, str]:
    """Return Node-compatible `(platform, arch)` tuple (e.g. `('linux', 'x64')`)."""
    p = sys.platform if plat is None else plat
    m = os.uname().machine.lower() if machine is None else machine.lower()
    arch = "x64" if m in ("x86_64", "amd64") else ("arm64" if m in ("aarch64", "arm64") else m)
    return p, arch


def _install_uv_placeholder(dst: Path, uv_bin: str | None) -> None:
    """Create a usable `uv` file at `dst` (symlink real `uv`, or copy `/bin/true`/stub)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if uv_bin and Path(uv_bin).is_file():
        os.symlink(uv_bin, dst)
        return
    true_bin = "/bin/true"
    if Path(true_bin).is_file():
        shutil.copy2(true_bin, dst)
    else:
        dst.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(dst, 0o755)


def _resolve_spark_resources(
    repo_resources: Path,
    *,
    plat: str | None = None,
    machine: str | None = None,
    uv_bin: str | None = None,
) -> tuple[Path, str | None]:
    """Ensure `resources/bin/<platform>-<arch>/uv` exists without modifying the repo.

    Always ensures both `darwin-arm64/uv` and `linux-x64/uv` (plus the active platform
    tuple) exist inside a temp mirror when missing from `repo_resources`, matching
    `colab_bench.py` fallback semantics when `uv` is not installed on PATH.
    """
    cur_plat, cur_arch = _normalize_platform_arch(plat, machine)
    cur_tuple = f"{cur_plat}-{cur_arch}"
    required_tuples: tuple[str, ...] = tuple(dict.fromkeys(("darwin-arm64", "linux-x64", cur_tuple)))

    def _uv_name(platform_arch: str) -> str:
        return "uv.exe" if platform_arch.startswith("win32-") else "uv"

    if all((repo_resources / "bin" / pa / _uv_name(pa)).is_file() for pa in required_tuples):
        return repo_resources, None

    resolved_uv = uv_bin if uv_bin is not None else shutil.which("uv")
    td = tempfile.mkdtemp(prefix="spark-res-")
    _ACTIVE_TEMP_DIRS.append(td)
    res_dir = Path(td) / "resources"
    res_dir.mkdir(parents=True)
    for child in repo_resources.iterdir():
        if child.name == "bin":
            continue
        os.symlink(child, res_dir / child.name)

    src_bin = repo_resources / "bin"
    dst_bin = res_dir / "bin"
    dst_bin.mkdir(parents=True, exist_ok=True)
    if src_bin.is_dir():
        for child in src_bin.iterdir():
            if child.name in required_tuples and child.is_dir():
                target_sub = dst_bin / child.name
                target_sub.mkdir(parents=True, exist_ok=True)
                for sub_item in child.iterdir():
                    os.symlink(sub_item, target_sub / sub_item.name)
            else:
                os.symlink(child, dst_bin / child.name)

    for pa in required_tuples:
        uv_dst = dst_bin / pa / _uv_name(pa)
        if not uv_dst.is_file():
            _install_uv_placeholder(uv_dst, resolved_uv)
    return res_dir, td


def _resolve_spark_python(raw_path: str | Path) -> Path:
    """Resolve `--spark-python` accepting either a venv dir or its `bin/python[3]` path."""
    p = Path(raw_path).expanduser().resolve()
    if p.is_file() or (p.parent.name == "bin" and p.name.startswith("python")):
        venv_dir = p.parent.parent
    else:
        venv_dir = p
    if not (venv_dir / "bin" / "python").is_file():
        raise FileNotFoundError(f"SPARK_PYTHON venv invalid (missing bin/python): {venv_dir}")
    return venv_dir


def _parse_proc_status_rss_mib(status_text: str) -> float:
    """Parse `VmRSS:` (KiB) from Linux `/proc/<pid>/status`."""
    for line in status_text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) / 1024.0
    return 0.0


def _get_rss_mib(pid: int) -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL).strip()
        if out:
            return int(out) / 1024.0
    except Exception:
        pass
    proc_status = Path(f"/proc/{pid}/status")
    if proc_status.is_file():
        try:
            return _parse_proc_status_rss_mib(proc_status.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            pass
    return 0.0


def build_local20_llama_server_cmd(
    llama_server: Path,
    model_path: Path,
    *,
    port: int,
    ctx_size: int = 32768,
    output_limit: int = 4096,
    gpu_layers: int = 99,
    cache_ram_mib: int = 1024,
    kv_cache: str = "f16",
    seed: int = 42,
    temp: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.5,
) -> list[str]:
    """Construct `llama-server` command for both macOS Metal and Linux CUDA."""
    cmd = [
        str(llama_server),
        "--model", str(model_path),
        "--alias", "spark-x2.6-1.7b",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", str(ctx_size),
        "--n-predict", str(output_limit),
        "--parallel", "1",
        "--gpu-layers", str(gpu_layers),
        "--flash-attn", "on",
        "--jinja",
        "--cache-ram", str(cache_ram_mib),
        "--seed", str(seed),
        "--temp", str(temp),
        "--top-p", str(top_p),
        "--top-k", str(top_k),
        "--presence-penalty", str(presence_penalty),
    ]
    if kv_cache == "q8_0":
        cmd.extend(["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"])
    return cmd


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) != 0


def _wait_health(port: int, proc: subprocess.Popen[Any], timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"llama-server health timeout on port {port}")


class _RssPoller:
    def __init__(self, pid: int, interval: float = 0.25) -> None:
        self.pid = pid
        self.interval = interval
        self.peak_mib = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            rss = _get_rss_mib(self.pid)
            if rss > self.peak_mib:
                self.peak_mib = rss
            self._stop.wait(self.interval)

    def start(self) -> None:
        self.peak_mib = max(self.peak_mib, _get_rss_mib(self.pid))
        self._thread.start()

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=2.0)
        return round(self.peak_mib, 1)


def _stop_server(proc: subprocess.Popen[Any]) -> None:
    if proc in _ACTIVE_SERVER_PROCS:
        _ACTIVE_SERVER_PROCS.remove(proc)
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def run_single_model_task(
    task: TaskDef,
    model_name: str,
    model_path: Path,
    *,
    llama_server: Path,
    bridge_path: Path,
    spark_entry: Path,
    spark_resources: Path,
    spark_python: Path,
    port: int,
    seed: int,
    temp: float,
    top_p: float,
    top_k: int,
    presence_penalty: float,
    wall_ms: int,
    max_steps: int,
    timeout: int,
    ctx_size: int = 32768,
    kv_cache: str = "f16",
    cache_ram_mib: int = 1024,
    output_limit: int = 4096,
    out_dir: Path,
) -> dict[str, Any]:
    if not _port_is_free(port):
        raise RuntimeError(f"Port {port} is already in use; choose another --port (never stop user port 18214).")
    log_path = out_dir / "logs" / f"server-{model_name}-{task.task_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "traces" / model_name / f"{task.task_id}.json"
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = build_local20_llama_server_cmd(
        llama_server,
        model_path,
        port=port,
        ctx_size=ctx_size,
        output_limit=output_limit,
        cache_ram_mib=cache_ram_mib,
        kv_cache=kv_cache,
        seed=seed,
        temp=temp,
        top_p=top_p,
        top_k=top_k,
        presence_penalty=presence_penalty,
    )
    gguf_bytes = model_path.stat().st_size
    peak_rss_mib = 0.0
    server_log_text = ""

    with tempfile.TemporaryDirectory(prefix=f"bench20-{task.task_id}-") as td:
        root = Path(td)
        ws = root / "work"
        meta, inputs_before = prepare_workspace(task, ws)
        prompt = f"Task ID: {task.task_id}\n" + task.prompt_fn(meta)
        record = root / "trace.json"

        env = os.environ.copy()
        for k in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"):
            env.pop(k, None)
        env.update({
            "HOME": str(root),
            "PYTHONNOUSERSITE": "1",
            "SPARK_ENTRY": str(spark_entry),
            "SPARK_RESOURCES": str(spark_resources),
            "SPARK_PYTHON": str(spark_python),
            "SPARK_BASE_URL": f"http://127.0.0.1:{port}/v1",
            "SPARK_MODEL_ID": "spark-x2.6-1.7b",
            "SPARK_CONTEXT_WINDOW": str(ctx_size),
            "SPARK_OUTPUT_LIMIT": str(output_limit),
            "SPARK_WALL_MS": str(wall_ms),
            "SPARK_MAX_STEPS": str(max_steps),
            "SPARK_MAX_TOKENS": "600000",
            "SPARK_TEMPERATURE": str(temp),
            "SPARK_TOP_P": str(top_p),
            "SPARK_TOP_K": str(top_k),
            "SPARK_PRESENCE_PENALTY": str(presence_penalty),
        })

        raw: dict[str, Any] = {}
        bridge_stderr = ""
        seconds = 0.0
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
            _ACTIVE_SERVER_PROCS.append(proc)
            poller = _RssPoller(proc.pid)
            try:
                _wait_health(port, proc)
                poller.start()
                t0 = time.monotonic()
                try:
                    bridge_proc = subprocess.Popen(
                        ["node", str(bridge_path), str(ws), prompt, str(record)],
                        cwd=ws,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        start_new_session=True,
                    )
                    try:
                        out, err = bridge_proc.communicate(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(bridge_proc.pid, signal.SIGKILL)
                        except (OSError, AttributeError):
                            bridge_proc.kill()
                        out, err = bridge_proc.communicate()
                        bridge_stderr = (err or out or "")[-8000:]
                        raise
                    bridge_stderr = (err or "")[-8000:]
                    if bridge_proc.returncode != 0:
                        raise RuntimeError(f"bridge exit {bridge_proc.returncode}: {(err or out or '')[-800:]}")
                    raw = json.loads(record.read_text(encoding="utf-8"))
                except subprocess.TimeoutExpired:
                    msgs, sentries = _salvage_runtime_trace(root)
                    raw = {"status": "timeout", "error": None, "messages": msgs, "sessionEntries": sentries}
                except Exception as exc:
                    msgs, sentries = _salvage_runtime_trace(root)
                    raw = {"status": "failed", "error": str(exc), "messages": msgs, "sessionEntries": sentries}
                seconds = round(time.monotonic() - t0, 2)
            finally:
                peak_rss_mib = poller.stop()
                _stop_server(proc)
        server_log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""

        v_ok, v_reason, subchecks = verify_workspace(task, ws, meta, inputs_before)
        inputs_intact = bool(subchecks.get("inputs_intact", False))
        passed = bool(v_ok and raw.get("status") == "ok")
        reason = "pass" if passed else (v_reason if not v_ok else f"status:{raw.get('status')}")

        summary = extract_trace_summary(raw)
        hygiene = extract_hygiene_metrics(
            raw, summary, server_log_text, bridge_stderr, inputs_intact, output_limit=output_limit
        )

        row: dict[str, Any] = {
            "task_id": task.task_id,
            "category": task.category,
            "title": task.title,
            "model": model_name,
            "gguf_bytes": gguf_bytes,
            "gguf_mib": round(gguf_bytes / (1024 * 1024), 1),
            "status": raw.get("status", "failed"),
            "error": raw.get("error"),
            "seconds": seconds,
            "passed": passed,
            "reason": reason,
            "subchecks": subchecks,
            "steps": summary["step_count"],
            "tool_calls": summary["tool_call_count"],
            "tool_errors": summary["tool_error_count"],
            "stop_reasons": summary["stop_reasons"],
            "token_totals": summary["token_totals"],
            "peak_rss_mib": peak_rss_mib,
            "hygiene": hygiene,
            "trace_path": str(trace_path),
            "server_log": str(log_path),
        }
        trace_payload = {
            **row,
            "prompt": prompt,
            "limits": raw.get("limits") or {"wallMs": wall_ms, "steps": max_steps, "timeout": timeout},
            "run_finished": raw.get("runFinished"),
            "phases": raw.get("phases") or [],
            "interactions": raw.get("interactions") or [],
            "gateway_warnings": raw.get("gatewayWarnings") or [],
            "bridge_stderr": bridge_stderr,
            "summary": {k: v for k, v in summary.items() if k != "steps"},
            "steps_detail": summary["steps"],
        }
        trace_path.write_text(json.dumps(trace_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return row


# ---------------------------------------------------------------------------
# Summarize / merge chunks
# ---------------------------------------------------------------------------

def _weighted_avg_tps(rows: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = [float(r["hygiene"][key]) for r in rows if (r.get("hygiene") or {}).get(key) is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 2)


def merge_and_summarize(in_dirs: Sequence[Path]) -> dict[str, Any]:
    by_model_task: dict[tuple[str, str], dict[str, Any]] = {}
    models_seen: list[str] = []
    for d in in_dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"Input directory not found: {d}")
        for jf in sorted(d.glob("*.jsonl")):
            for line in jf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                m = str(row["model"])
                t = str(row["task_id"])
                if m not in models_seen:
                    models_seen.append(m)
                by_model_task[(m, t)] = row

    model_summaries: dict[str, dict[str, Any]] = {}
    for m in models_seen:
        m_rows = [r for (rm, _), r in by_model_task.items() if rm == m]
        m_rows.sort(key=lambda r: r["task_id"])
        total = len(m_rows)
        passed = sum(1 for r in m_rows if r.get("passed"))
        by_cat: dict[str, dict[str, Any]] = {}
        for cat in CATEGORY_ORDER:
            c_rows = [r for r in m_rows if r.get("category") == cat]
            if c_rows:
                cp = sum(1 for r in c_rows if r.get("passed"))
                by_cat[cat] = {"passed": cp, "total": len(c_rows), "pass_rate": round(cp / len(c_rows), 3)}
        rss_vals = [float(r.get("peak_rss_mib") or 0.0) for r in m_rows]
        gguf_mib = max((float(r.get("gguf_mib") or 0.0) for r in m_rows), default=0.0)
        hygiene_totals = {
            "server_cancels": sum(int((r.get("hygiene") or {}).get("server_cancels") or 0) for r in m_rows),
            "length_4096_stops": sum(int((r.get("hygiene") or {}).get("length_4096_stops") or 0) for r in m_rows),
            "repetition_truncations": sum(int((r.get("hygiene") or {}).get("repetition_truncations") or 0) for r in m_rows),
            "think_close_leaks": sum(int((r.get("hygiene") or {}).get("think_close_leaks") or 0) for r in m_rows),
            "think_eq_text_echoes": sum(int((r.get("hygiene") or {}).get("think_eq_text_echoes") or 0) for r in m_rows),
            "wrapt_stderr_hits": sum(int((r.get("hygiene") or {}).get("wrapt_stderr_hits") or 0) for r in m_rows),
            "inputs_intact_count": sum(1 for r in m_rows if (r.get("hygiene") or {}).get("inputs_intact")),
        }
        model_summaries[m] = {
            "passed": passed,
            "total": total,
            "pass_rate": round(passed / max(1, total), 3),
            "by_category": by_cat,
            "total_seconds": round(sum(float(r.get("seconds") or 0.0) for r in m_rows), 2),
            "total_steps": sum(int(r.get("steps") or 0) for r in m_rows),
            "total_tool_calls": sum(int(r.get("tool_calls") or 0) for r in m_rows),
            "total_tool_errors": sum(int(r.get("tool_errors") or 0) for r in m_rows),
            "peak_rss_mib": round(max(rss_vals, default=0.0), 1),
            "avg_decode_tps": _weighted_avg_tps(m_rows, "decode_tps"),
            "avg_prompt_tps": _weighted_avg_tps(m_rows, "prompt_tps"),
            "gguf_mib": gguf_mib,
            "hygiene": hygiene_totals,
        }

    task_ids = sorted({t for _, t in by_model_task}, key=lambda tid: [td.task_id for td in TASKS].index(tid) if tid in TASKS_BY_ID else 999)
    matrix: list[dict[str, Any]] = []
    for tid in task_ids:
        tdef = TASKS_BY_ID.get(tid)
        entry: dict[str, Any] = {
            "task_id": tid,
            "category": tdef.category if tdef else by_model_task[(models_seen[0], tid)]["category"],
            "title": tdef.title if tdef else tid,
            "results": {},
        }
        for m in models_seen:
            r = by_model_task.get((m, tid))
            if r is not None:
                entry["results"][m] = {
                    "passed": bool(r.get("passed")),
                    "reason": r.get("reason"),
                    "seconds": r.get("seconds"),
                    "steps": r.get("steps"),
                    "tool_calls": r.get("tool_calls"),
                    "tool_errors": r.get("tool_errors"),
                }
        matrix.append(entry)

    return {
        "models": models_seen,
        "source_dirs": [str(d) for d in in_dirs],
        "model_summaries": model_summaries,
        "task_matrix": matrix,
    }


def render_summary_markdown(summary: dict[str, Any]) -> str:
    models: list[str] = summary["models"]
    ms = summary["model_summaries"]
    lines: list[str] = ["# Local 20-Task Mac-Admin Benchmark Summary", ""]
    lines.append("## Overall Results")
    lines.append("")
    lines.append("| Model | Pass | Rate | GGUF (MiB) | Peak RSS (MiB) | Avg Decode tok/s | Avg Prompt tok/s | Wall (s) | Steps | Tool Calls | Tool Errs |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in models:
        s = ms[m]
        dtps = f"{s['avg_decode_tps']:.1f}" if s["avg_decode_tps"] is not None else "n/a"
        ptps = f"{s['avg_prompt_tps']:.1f}" if s["avg_prompt_tps"] is not None else "n/a"
        lines.append(
            f"| {m} | {s['passed']}/{s['total']} | {s['pass_rate']*100:.1f}% | {s['gguf_mib']:.1f} | "
            f"{s['peak_rss_mib']:.1f} | {dtps} | {ptps} | {s['total_seconds']:.1f} | "
            f"{s['total_steps']} | {s['total_tool_calls']} | {s['total_tool_errors']} |"
        )
    lines.extend(["", "## Per-Category Breakdown", ""])
    lines.append("| Category | " + " | ".join(models) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in models) + " |")
    for cat in CATEGORY_ORDER:
        cells = []
        for m in models:
            c = ms[m]["by_category"].get(cat)
            cells.append(f"{c['passed']}/{c['total']}" if c else "n/a")
        lines.append(f"| {cat} ({CATEGORY_LABELS[cat]}) | " + " | ".join(cells) + " |")

    lines.extend(["", "## Trace Hygiene", ""])
    lines.append("| Model | Cancels | Len-4096 Stops | Rep Truncs | `</think>` Leaks | THINK==TEXT | `wrapt` Hits | `inputs/` Intact |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in models:
        h = ms[m]["hygiene"]
        lines.append(
            f"| {m} | {h['server_cancels']} | {h['length_4096_stops']} | {h['repetition_truncations']} | "
            f"{h['think_close_leaks']} | {h['think_eq_text_echoes']} | {h['wrapt_stderr_hits']} | "
            f"{h['inputs_intact_count']}/{ms[m]['total']} |"
        )

    lines.extend(["", "## Per-Task Matrix", ""])
    lines.append("| Task | Category | Title | " + " | ".join(models) + " |")
    lines.append("| --- | --- | --- | " + " | ".join("---" for _ in models) + " |")
    for entry in summary["task_matrix"]:
        cells = []
        for m in models:
            r = entry["results"].get(m)
            if not r:
                cells.append("n/a")
            elif r["passed"]:
                cells.append(f"PASS ({r['seconds']:.0f}s, {r['steps']}st)")
            else:
                cells.append(f"FAIL: {r['reason']} ({r['seconds']:.0f}s)")
        lines.append(f"| `{entry['task_id']}` | {entry['category']} | {entry['title']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

def cmd_list(args: argparse.Namespace) -> None:
    if args.json:
        print(json.dumps(
            [{"task_id": t.task_id, "category": t.category, "title": t.title} for t in TASKS],
            indent=2,
        ))
        return
    for t in TASKS:
        print(f"{t.task_id:8s}  {t.category:4s}  {t.title}")


def cmd_run(args: argparse.Namespace) -> None:
    models = resolve_model_specs(args.models)
    for name, path in models:
        if not path.is_file():
            raise FileNotFoundError(f"Model GGUF missing for {name}: {path}")
    if args.tasks.strip().lower() == "all":
        selected = list(TASKS)
    else:
        wanted = [x.strip() for x in args.tasks.split(",") if x.strip()]
        unknown = [x for x in wanted if x not in TASKS_BY_ID]
        if unknown:
            raise ValueError(f"Unknown task IDs: {unknown}")
        selected = [TASKS_BY_ID[x] for x in wanted]

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    llama_server = (
        Path(args.llama_server).expanduser().resolve()
        if args.llama_server
        else Path(shutil.which("llama-server") or "/opt/homebrew/bin/llama-server")
    )
    if not llama_server.is_file():
        raise FileNotFoundError(f"llama-server not found: {llama_server}")
    bridge_path = Path(args.bridge).expanduser().resolve()
    if not bridge_path.is_file():
        raise FileNotFoundError(f"bench_bridge.mjs not found: {bridge_path}")
    repo_dir = Path(args.repo_dir).expanduser().resolve()
    spark_entry = repo_dir / "packages/core/src/engine/engine.js"
    if not spark_entry.is_file():
        raise FileNotFoundError(f"SPARK_ENTRY missing under --repo-dir {repo_dir}: {spark_entry}")
    repo_resources = repo_dir / "resources"
    if not repo_resources.is_dir():
        raise FileNotFoundError(f"resources/ dir missing under --repo-dir {repo_dir}: {repo_resources}")
    spark_python = _resolve_spark_python(args.spark_python)

    spark_resources, res_td = _resolve_spark_resources(repo_resources)
    try:
        all_rows: list[dict[str, Any]] = []
        handles = {name: (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") for name, _ in models}
        try:
            for ti, task in enumerate(selected):
                order = latin_square_order(models, ti) if args.rotate_order else list(models)
                for mi, (m_name, m_path) in enumerate(order):
                    print(f"[{task.task_id}] ({ti+1}/{len(selected)}) model={m_name} order_pos={mi+1}/{len(order)}", flush=True)
                    row = run_single_model_task(
                        task,
                        m_name,
                        m_path,
                        llama_server=llama_server,
                        bridge_path=bridge_path,
                        spark_entry=spark_entry,
                        spark_resources=spark_resources,
                        spark_python=spark_python,
                        port=args.port,
                        seed=args.seed,
                        temp=args.temp,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        presence_penalty=args.presence_penalty,
                        wall_ms=args.wall_ms,
                        max_steps=args.max_steps,
                        timeout=args.timeout,
                        ctx_size=args.ctx_size,
                        kv_cache=args.kv_cache,
                        cache_ram_mib=args.cache_ram,
                        out_dir=out_dir,
                    )
                    all_rows.append(row)
                    handles[m_name].write(json.dumps(row, ensure_ascii=False) + "\n")
                    handles[m_name].flush()
                    print(
                        f"  -> {'PASS' if row['passed'] else 'FAIL'} ({row['reason']}) "
                        f"{row['seconds']}s steps={row['steps']} rss={row['peak_rss_mib']}MiB "
                        f"wrapt={row['hygiene']['wrapt_stderr_hits']}",
                        flush=True,
                    )
                    if args.cooldown_sec > 0 and not (ti == len(selected) - 1 and mi == len(order) - 1):
                        time.sleep(args.cooldown_sec)
        finally:
            for fh in handles.values():
                fh.close()
    finally:
        if res_td is not None:
            shutil.rmtree(res_td, ignore_errors=True)
            if res_td in _ACTIVE_TEMP_DIRS:
                _ACTIVE_TEMP_DIRS.remove(res_td)

    chunk_summary = merge_and_summarize([out_dir])
    (out_dir / "chunk_summary.json").write_text(json.dumps(chunk_summary, indent=2) + "\n", encoding="utf-8")
    print(f"CHUNK_DONE out_dir={out_dir} rows={len(all_rows)}", flush=True)


def cmd_summarize(args: argparse.Namespace) -> None:
    in_dirs = [Path(d).expanduser().resolve() for d in args.in_dirs]
    summary = merge_and_summarize(in_dirs)
    md = render_summary_markdown(summary)
    if args.out_json:
        pj = Path(args.out_json).expanduser().resolve()
        pj.parent.mkdir(parents=True, exist_ok=True)
        pj.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        pm = Path(args.out_md).expanduser().resolve()
        pm.parent.mkdir(parents=True, exist_ok=True)
        pm.write_text(md, encoding="utf-8")
    if not args.out_md:
        print(md)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list", help="List all 20 benchmark tasks")
    pl.add_argument("--json", action="store_true")
    pl.set_defaults(func=cmd_list)

    pr = sub.add_parser("run", help="Run chunked local benchmark")
    pr.add_argument("--models", required=True, help="Comma-separated presets (base,attempt13b,attempt14) or name=/path.gguf")
    pr.add_argument("--tasks", default="all", help="Comma-separated task IDs or 'all'")
    pr.add_argument("--out-dir", required=True, help="Output directory for JSONL, traces, logs, and chunk_summary.json")
    pr.add_argument("--port", type=int, default=18220, help="llama-server port (default 18220; avoids 18214)")
    pr.add_argument("--rotate-order", action=argparse.BooleanOptionalAction, default=True, help="Latin-square per-task model rotation")
    pr.add_argument("--cooldown-sec", type=float, default=2.0, help="Cooldown seconds between model runs")
    pr.add_argument("--seed", type=int, default=42)
    pr.add_argument("--temp", type=float, default=0.6)
    pr.add_argument("--top-p", type=float, default=0.95)
    pr.add_argument("--top-k", type=int, default=20)
    pr.add_argument("--presence-penalty", type=float, default=0.5)
    pr.add_argument("--ctx-size", type=int, default=32768, help="llama-server context size (default 32768)")
    pr.add_argument("--kv-cache", choices=("f16", "q8_0"), default="f16", help="KV cache type (default f16; q8_0 was slower on M5 Metal)")
    pr.add_argument("--cache-ram", type=int, default=1024, help="llama-server prompt cache RAM in MiB (default 1024; pass 2048 on Kaggle T4)")
    pr.add_argument("--wall-ms", type=int, default=180000)
    pr.add_argument("--max-steps", type=int, default=35)
    pr.add_argument("--timeout", type=int, default=210)
    pr.add_argument("--llama-server", default="", help="Path to llama-server binary (e.g. /tmp/sb/llama.cpp/build-t4/bin/llama-server)")
    pr.add_argument("--repo-dir", default=str(REPO_ROOT), help="Harness repo dir providing packages/core/src/engine/engine.js and resources/ (e.g. /tmp/sb/harness)")
    pr.add_argument("--bridge", default=str(SCRIPT_DIR / "bench_bridge.mjs"))
    pr.add_argument("--spark-python", default=str(Path.home() / ".sparkaceharness/runtime/python"), help="Python venv dir (or its bin/python[3] binary)")
    pr.set_defaults(func=cmd_run)

    ps = sub.add_parser("summarize", help="Merge chunk directories into side-by-side report")
    ps.add_argument("--in-dirs", nargs="+", required=True)
    ps.add_argument("--out-md", default="")
    ps.add_argument("--out-json", default="")
    ps.set_defaults(func=cmd_summarize)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
