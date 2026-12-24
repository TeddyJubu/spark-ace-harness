#!/usr/bin/env python3
"""Generate diverse synthetic MacBook file-management / file-system / admin SFT trajectories.

Every variant has its own prompt wording, folder/file names, contents, thresholds, dates and
output names, so commands and real tool outputs differ. Four whole families are held out for
validation; trained families also get unseen validation variants. Real bash outputs are captured
locally; no real user files are touched (system-info family uses read-only macOS commands).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import plistlib
import random
import re
import shutil
import statistics
import string
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

PILOT_ROOT = Path("/var/tmp/spark-rl-iteration1")
CAPTURE = PILOT_ROOT / "pilot" / "capture_request.json"

HELD_OUT_FAMILIES = {"plist_audit", "log_rotation", "broken_symlink_audit", "archive_by_month"}


def _write(path: Path, data: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_bytes(data)


def _mtime(path: Path, iso_date: str) -> None:
    ts = time.mktime(time.strptime(iso_date, "%Y-%m-%d"))
    os.utime(path, (ts, ts))


def _sanitize(text: str) -> str:
    text = re.sub(r"/private/tmp/[^\s\"']+/work", "/workspace/project", text)
    text = re.sub(r"/tmp/mac-bench-[^/\s\"']+/work", "/workspace/project", text)
    text = re.sub(r"/private/var/folders/[^\s\"']+/ws", "/workspace/project", text)
    text = re.sub(r"/tmp/real-mac-sft-[^/\s\"']+/ws", "/workspace/project", text)
    text = re.sub(r"/private/var/folders/[^\s\"']+", "/workspace/project", text)
    text = re.sub(r"/tmp/real-mac-sft-[^/\s\"']+", "/workspace/project", text)
    text = re.sub(r"/Users/[^/\s\"']+", "/workspace/project", text)
    user = os.environ.get("USER", "")
    if user and len(user) > 2:
        text = text.replace(user, "user")
    return text


def _run_bash(code: str, ws: Path, timeout: int = 90) -> dict[str, Any]:
    proc = subprocess.run(["bash", "-c", code], cwd=ws, capture_output=True, text=True, timeout=timeout)
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode == 0:
        content = out if out else "(no output)"
    else:
        content = (err or out or f"exit code {proc.returncode}")[-4000:]
    return {"returncode": proc.returncode, "content": _sanitize(content)}


def _tok(rng: random.Random, n: int = 4) -> str:
    return "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(n))


def _phrase(rng: random.Random, options: list[str]) -> str:
    return rng.choice(options)


# ---------------------------------------------------------------------------
# Variant builders: each takes a fresh workspace and rng, creates inputs, returns task dict.
# ---------------------------------------------------------------------------


def make_organize_downloads(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["downloads", f"inbox_{_tok(rng)}", f"staging_{rng.randint(10, 99)}"])
    out = rng.choice(["organized", f"sorted_{_tok(rng, 3)}", "by_type"])
    manifest = rng.choice(["manifest.json", "mapping.json", "index.json"])
    d = ws / "inputs" / src
    picks = rng.sample(["report.pdf", "notes.txt", "photo.jpg", "archive.zip", "script.py", "data.csv", "clip.mp4", "README.md", "memo.docx", "sheet.xlsx"], rng.randint(6, 9))
    for i, name in enumerate(picks):
        _write(d / f"{rng.randint(1, 99):02d}_{name}", f"content {i} {_tok(rng)} for {name}\n" * rng.randint(1, 3))
    prompt = _phrase(rng, [
        (
            f"Sort immediate files in inputs/{src} by extension: copy each file into output/{out}/<category>/<filename> "
            "using the mapping .pdf/.txt/.md/.docx/.csv/.xlsx -> documents, .jpg/.png -> images, .zip -> archives, "
            ".py -> code, .mp4 -> media, and all other extensions -> other; write output/"
            f"{manifest} as a JSON object mapping each relative source path (starting with 'inputs/{src}/<filename>', not an absolute path) "
            f"to its relative destination path ('output/{out}/<category>/<filename>')."
        ),
        (
            f"Organize inputs/{src} into output/{out}/<category>/<filename> by copying immediate files according to "
            "extension (.pdf/.txt/.md/.docx/.csv/.xlsx -> documents; .jpg/.png -> images; .zip -> archives; "
            ".py -> code; .mp4 -> media; anything else -> other), and save output/"
            f"{manifest} as a JSON dict mapping relative paths 'inputs/{src}/<filename>' -> 'output/{out}/<category>/<filename>' (not absolute paths)."
        ),
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
import shutil, json
ext_map = {{'.pdf': 'documents', '.txt': 'documents', '.md': 'documents', '.docx': 'documents', '.csv': 'documents', '.xlsx': 'documents', '.jpg': 'images', '.png': 'images', '.zip': 'archives', '.py': 'code', '.mp4': 'media'}}
src = Path('inputs/{src}'); out = Path('output/{out}')
manifest = {{}}
for p in sorted(src.iterdir()):
    if not p.is_file(): continue
    cat = ext_map.get(p.suffix.lower(), 'other')
    dest = out / cat / p.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dest)
    manifest[p.as_posix()] = dest.as_posix()
Path('output/{manifest}').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        m = json.loads((w / f"output/{manifest}").read_text(encoding="utf-8"))
        cats = Counter(Path(v).parent.name for v in m.values())
        parts = ", ".join(f"{cats[k]} {k}" for k in sorted(cats))
        return f"Copied {len(m)} files from inputs/{src} into output/{out} ({parts}) and wrote output/{manifest}."

    return {"prompt": prompt, "steps": [("I will inspect the source folder first.", f"ls -1 inputs/{src}"), ("Now I will copy each file into its type folder and save the mapping.", cmd)], "outputs": [f"output/{manifest}"], "summary": summary, "error_first": f"ls -1 inputs/{src[:-1]}"}


def make_find_duplicates(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["files", f"library_{_tok(rng)}", f"docs_{rng.randint(10, 99)}"])
    out = rng.choice(["duplicates.json", "dup_groups.json", "same_files.json"])
    d = ws / "inputs" / src
    n_groups = rng.randint(2, 3)
    for g in range(n_groups):
        body = f"shared block {_tok(rng, 6)} group {g}\n" * rng.randint(2, 4)
        names = [f"{_tok(rng, 3)}_{g}.dat", f"{_tok(rng, 3)}_copy_{g}.dat"]
        for name in names:
            _write(d / name, body)
    for u in range(rng.randint(2, 4)):
        _write(d / "sub" / f"unique_{u}_{_tok(rng, 3)}.txt", f"unique {_tok(rng, 8)} {u}\n")
    prompt = _phrase(rng, [
        f"Find duplicate files recursively under inputs/{src} by SHA-256 content hash. Write output/{out} as a sorted JSON array of sorted arrays of workspace-relative paths ('inputs/{src}/...') for every group with 2 or more identical files.",
        f"Recursively scan inputs/{src} for files with identical SHA-256 hashes and save duplicate groups (2+ files) to output/{out} as a sorted JSON list of sorted workspace-relative path lists ('inputs/{src}/...').",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
import hashlib, json
groups = {{}}
for p in sorted(Path('inputs/{src}').rglob('*')):
    if p.is_file():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        groups.setdefault(h, []).append(p.as_posix())
dups = sorted([sorted(v) for v in groups.values() if len(v) > 1])
Path('output/{out}').write_text(json.dumps(dups, indent=2) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        dups = json.loads((w / f"output/{out}").read_text(encoding="utf-8"))
        return f"Found {len(dups)} duplicate groups in inputs/{src} ({sum(len(g) for g in dups)} files total) and wrote output/{out}."

    return {"prompt": prompt, "steps": [("I will list the files before hashing them.", f"find inputs/{src} -type f | sort"), ("Now I will group identical SHA-256 hashes into the JSON report.", cmd)], "outputs": [f"output/{out}"], "summary": summary, "error_first": f"find inputs/{src[:-1]} -type f"}


def make_large_files_report(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["tree", f"folder_{_tok(rng)}", f"data_{rng.randint(10, 99)}"])
    out = rng.choice(["large_files.md", "big_files.md", "large_report.md"])
    limit = rng.choice([500_000, 1_000_000, 1_500_000])
    d = ws / "inputs" / src
    for i in range(3):
        size = limit + rng.randint(1000, 900_000)
        _write(d / ("sub/" if i % 2 else "") / f"big_{_tok(rng, 3)}_{i}.bin", b"x" * size)
    for i in range(2):
        _write(d / f"small_{_tok(rng, 3)}.txt", "small\n" * rng.randint(5, 30))
    prompt = _phrase(rng, [
        f"Report every file recursively under inputs/{src} with size >= {limit} bytes. Write output/{out} starting with heading '# Files >= {limit} bytes', a blank line, and Markdown bullets '- <path>: <size> bytes' (workspace-relative paths 'inputs/{src}/...') sorted by size descending then path ascending.",
        f"Recursively list files in inputs/{src} of size >= {limit} bytes in output/{out} using heading '# Files >= {limit} bytes' followed by bullets '- <path>: <size> bytes' (workspace-relative paths 'inputs/{src}/...') sorted largest first (ties by path ascending).",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
limit = {limit}
rows = [(p.stat().st_size, p.as_posix()) for p in Path('inputs/{src}').rglob('*') if p.is_file() and p.stat().st_size >= limit]
rows.sort(key=lambda x: (-x[0], x[1]))
lines = ['# Files >= {limit} bytes', ''] + [f'- {{path}}: {{size}} bytes' for size, path in rows]
Path('output/{out}').write_text('\\n'.join(lines) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        lines = (w / f"output/{out}").read_text(encoding="utf-8").splitlines()
        n = sum(1 for l in lines if l.startswith("- "))
        return f"Found {n} files of at least {limit} bytes in inputs/{src} and wrote the sorted list to output/{out}."

    return {"prompt": prompt, "steps": [("I will check file sizes in the tree.", f"du -ah inputs/{src} | sort -h | tail -6"), ("Now I will write the sorted Markdown report.", cmd)], "outputs": [f"output/{out}"], "summary": summary}


def make_recent_files_report(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["notes", f"journal_{_tok(rng)}", f"docs_{rng.randint(10, 99)}"])
    out = rng.choice(["recent.json", "recent_files.json", "updated.json"])
    cutoff = rng.choice(["2026-01-10", "2026-01-20", "2026-02-01"])
    d = ws / "inputs" / src
    dates = ["2025-11-12", "2025-12-20", "2026-01-05", "2026-01-25", "2026-02-10", "2026-03-02"]
    rng.shuffle(dates)
    for i, dt in enumerate(dates[:5]):
        p = d / ("sub/" if i % 2 else "") / f"note_{_tok(rng, 3)}_{i}.md"
        _write(p, f"entry {i} {_tok(rng)}\n")
        _mtime(p, dt)
    prompt = _phrase(rng, [
        f"Recursively list files under inputs/{src} modified on or after {cutoff} (00:00:00 UTC) and write a sorted JSON array of workspace-relative paths ('inputs/{src}/...') to output/{out}.",
        f"Find all files under inputs/{src} with mtime >= {cutoff} (00:00:00 UTC) and save their sorted workspace-relative paths ('inputs/{src}/...') as a JSON array in output/{out}.",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
from datetime import datetime, timezone
import json
cutoff = datetime({int(cutoff[:4])}, {int(cutoff[5:7])}, {int(cutoff[8:10])}, tzinfo=timezone.utc).timestamp()
rows = sorted(p.as_posix() for p in Path('inputs/{src}').rglob('*') if p.is_file() and p.stat().st_mtime >= cutoff)
Path('output/{out}').write_text(json.dumps(rows, indent=2) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        rows = json.loads((w / f"output/{out}").read_text(encoding="utf-8"))
        return f"{len(rows)} files in inputs/{src} were modified on or after {cutoff}; wrote them to output/{out}."

    return {"prompt": prompt, "steps": [("I will check modification dates in the folder.", f"find inputs/{src} -type f -exec stat -f '%Sm %N' -t '%Y-%m-%d' {{}} + | sort"), ("Now I will save the matching sorted paths as JSON.", cmd)], "outputs": [f"output/{out}"], "summary": summary}


def make_bulk_rename(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["photos", f"camera_{_tok(rng)}", f"import_{rng.randint(10, 99)}"])
    out = rng.choice(["renamed", f"trip_{_tok(rng, 3)}", "sorted_photos"])
    map_name = rng.choice(["mapping.json", "rename_map.json", "index.json"])
    prefix = rng.choice(["vacation", "trip", "event", "snap"])
    n = rng.randint(4, 6)
    d = ws / "inputs" / src
    nums = rng.sample(range(1000, 9999), n)
    for num in nums:
        _write(d / f"IMG_{num}.JPG", f"image {num} {_tok(rng)}\n")
    prompt = _phrase(rng, [
        f"Copy every IMG_*.JPG from inputs/{src} into output/{out} in sorted filename order as 1-indexed 3-digit zero-padded lowercase names {prefix}_001.jpg, {prefix}_002.jpg, ... and write output/{map_name} as a JSON object mapping each workspace-relative source path ('inputs/{src}/...') to its destination path ('output/{out}/...').",
        f"Rename the IMG_*.JPG files from inputs/{src} by copying them in sorted order to output/{out}/{prefix}_001.jpg, {prefix}_002.jpg, ... (3-digit zero-padded, lowercase .jpg) and save the JSON map 'inputs/{src}/...' -> 'output/{out}/...' to output/{map_name}.",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
import shutil, json
src = Path('inputs/{src}'); out = Path('output/{out}'); out.mkdir(parents=True, exist_ok=True)
mapping = {{}}
for idx, p in enumerate(sorted(src.glob('IMG_*.JPG')), 1):
    dest = out / f'{prefix}_{{idx:03d}}.jpg'
    shutil.copy2(p, dest)
    mapping[p.as_posix()] = dest.as_posix()
Path('output/{map_name}').write_text(json.dumps(mapping, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        m = json.loads((w / f"output/{map_name}").read_text(encoding="utf-8"))
        return f"Copied and renamed {len(m)} photos from inputs/{src} to {prefix}_001..{prefix}_{len(m):03d}.jpg under output/{out}."

    return {"prompt": prompt, "steps": [("I will list the photo files in sorted order.", f"ls -1 inputs/{src} | sort"), ("Now I will copy and rename them sequentially with a mapping file.", cmd)], "outputs": [f"output/{map_name}"], "summary": summary}


def make_folder_inventory(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["project", f"repo_{_tok(rng)}", f"folder_{rng.randint(10, 99)}"])
    out = rng.choice(["inventory.json", "folders.json", "tree_counts.json"])
    d = ws / "inputs" / src
    dirs = [d, d / "src", d / "src" / "utils", d / "docs", d / "assets"]
    for i, dd in enumerate(dirs):
        for j in range(rng.randint(1, 3)):
            _write(dd / f"f_{_tok(rng, 3)}_{i}_{j}.txt", "x" * rng.randint(10, 400))
    prompt = _phrase(rng, [
        f"Create output/{out} as a JSON object mapping every directory under inputs/{src} (including 'inputs/{src}' itself, using workspace-relative paths) to {{'file_count': <int>, 'total_bytes': <int>}} computed recursively over all files inside that directory.",
        f"Walk inputs/{src} and all subdirectories (including 'inputs/{src}' itself) and write output/{out} mapping each workspace-relative directory path to {{'file_count': N, 'total_bytes': N}} using recursive file counts and byte totals.",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
import json
root = Path('inputs/{src}')
inv = {{}}
for d in sorted([root] + [p for p in root.rglob('*') if p.is_dir()]):
    files = [p for p in d.rglob('*') if p.is_file()]
    inv[d.as_posix()] = {{'file_count': len(files), 'total_bytes': sum(p.stat().st_size for p in files)}}
Path('output/{out}').write_text(json.dumps(inv, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        inv = json.loads((w / f"output/{out}").read_text(encoding="utf-8"))
        return f"Counted {len(inv)} folders under inputs/{src}; wrote per-folder file counts and byte totals to output/{out}."

    return {"prompt": prompt, "steps": [("I will inspect the folder structure first.", f"find inputs/{src} -maxdepth 4 | sort"), ("Now I will compute per-folder file counts and byte totals.", cmd)], "outputs": [f"output/{out}"], "summary": summary}


def make_disk_usage_report(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["data", f"store_{_tok(rng)}", f"archive_{rng.randint(10, 99)}"])
    out = rng.choice(["disk_usage", "usage", "sizes"]) + f"_{_tok(rng, 3)}.md"
    d = ws / "inputs" / src
    subs = [f"{rng.choice(['alpha', 'beta', 'gamma', 'delta', 'omega'])}_{_tok(rng, 2)}" for _ in range(rng.randint(3, 4))]
    for s in subs:
        for j in range(rng.randint(1, 3)):
            _write(d / s / f"part_{j}_{_tok(rng, 2)}.bin", b"z" * rng.randint(20_000, 300_000))
    prompt = _phrase(rng, [
        f"Write output/{out} with the total recursive byte size of each immediate subfolder of inputs/{src}, starting with heading '# Disk usage for {src}', a blank line, and Markdown bullets '- <path>: <size> bytes' (workspace-relative paths 'inputs/{src}/<subfolder>') sorted by size descending then path ascending.",
        f"Measure each immediate subfolder of inputs/{src} recursively in bytes and write output/{out} with heading '# Disk usage for {src}' followed by bullets '- <path>: <size> bytes' (workspace-relative paths 'inputs/{src}/<subfolder>') sorted largest first (ties by path ascending).",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
rows = []
for d in sorted(p for p in Path('inputs/{src}').iterdir() if p.is_dir()):
    total = sum(f.stat().st_size for f in d.rglob('*') if f.is_file())
    rows.append((total, d.as_posix()))
rows.sort(key=lambda x: (-x[0], x[1]))
lines = ['# Disk usage for {src}', ''] + [f'- {{path}}: {{size}} bytes' for size, path in rows]
Path('output/{out}').write_text('\\n'.join(lines) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        lines = (w / f"output/{out}").read_text(encoding="utf-8").splitlines()
        rows = [l for l in lines if l.startswith("- ")]
        return f"Measured {len(rows)} subfolders of inputs/{src} and wrote the largest-first size report to output/{out}."

    return {"prompt": prompt, "steps": [("I will measure each subfolder's size.", f"du -sk inputs/{src}/* | sort -n"), ("Now I will write the sorted disk usage report.", cmd)], "outputs": [f"output/{out}"], "summary": summary}


def make_search_content(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["docs", f"notes_{_tok(rng)}", f"texts_{rng.randint(10, 99)}"])
    out = rng.choice(["matches.json", "hits.json", "search_results.json"])
    keyword = rng.choice(["TODO", "FIXME", "URGENT", "REVIEW"])
    d = ws / "inputs" / src
    n = rng.randint(3, 5)
    for i in range(n):
        lines = [f"line {k} {_tok(rng, 3)}" for k in range(rng.randint(2, 4))]
        if rng.random() < 0.7:
            lines.insert(rng.randint(0, len(lines)), f"{keyword}: action item {i} {_tok(rng)}")
        _write(d / ("sub/" if i % 2 else "") / f"doc_{i}_{_tok(rng, 3)}.md", "\n".join(lines) + "\n")
    prompt = _phrase(rng, [
        f"Recursively search all files under inputs/{src} (in sorted relative path order) for lines containing the exact substring {keyword}. Write output/{out} as a JSON array of {{'file': 'inputs/{src}/...', 'line': <1-based int>, 'text': '<line without trailing newline>'}} objects ordered by file path then line number (use relative paths starting with 'inputs/{src}/', not absolute paths).",
        f"Find every line containing {keyword} across all files under inputs/{src} (sorted by relative file path, then 1-based line number ascending) and save output/{out} as a JSON list of {{'file': 'inputs/{src}/...', 'line': <1-based int>, 'text': '<line>'}} objects where 'file' is a relative path starting with 'inputs/{src}/' (not an absolute path).",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
import json
rows = []
for p in sorted(Path('inputs/{src}').rglob('*')):
    if p.is_file():
        for i, line in enumerate(p.read_text(encoding='utf-8').splitlines(), 1):
            if '{keyword}' in line:
                rows.append({{'file': p.as_posix(), 'line': i, 'text': line}})
Path('output/{out}').write_text(json.dumps(rows, indent=2) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        rows = json.loads((w / f"output/{out}").read_text(encoding="utf-8"))
        files = len({r["file"] for r in rows})
        return f"Found {len(rows)} lines containing {keyword} across {files} files in inputs/{src}; wrote output/{out}."

    return {"prompt": prompt, "steps": [("I will search for the keyword across the documents.", f"grep -rn '{keyword}' inputs/{src}"), ("Now I will write structured JSON matches.", cmd)], "outputs": [f"output/{out}"], "summary": summary, "error_first": f"grep -rn {keyword} inputs/{src[:-1]}"}


def make_archive_old_files(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["oldfiles", f"archive_{_tok(rng)}", f"records_{rng.randint(10, 99)}"])
    out_dir = rng.choice(["archive", "old", "moved_old"])
    manifest = rng.choice(["archive_manifest.json", "old_manifest.json", "archived.json"])
    cutoff = rng.choice(["2025-12-01", "2026-01-01", "2026-01-15"])
    d = ws / "inputs" / src
    old_dates = ["2025-09-10", "2025-10-20", "2025-11-25"]
    new_dates = ["2026-02-01", "2026-03-05", "2026-04-02"]
    files = []
    for i, dt in enumerate(old_dates[: rng.randint(2, 3)]):
        p = d / ("sub/" if i % 2 else "") / f"old_{_tok(rng, 3)}_{i}.txt"
        _write(p, f"old {i}\n"); _mtime(p, dt); files.append(p)
    for i, dt in enumerate(new_dates[: rng.randint(1, 2)]):
        p = d / f"new_{_tok(rng, 3)}_{i}.txt"
        _write(p, f"new {i}\n"); _mtime(p, dt); files.append(p)
    prompt = _phrase(rng, [
        f"Recursively find files under inputs/{src} modified strictly before {cutoff} (00:00:00 UTC), copy them flat by filename into output/{out_dir}/, and write output/{manifest} as JSON {{'archived': [<sorted workspace-relative source paths 'inputs/{src}/...'>], 'count': <int>}}.",
        f"Archive files under inputs/{src} with mtime < {cutoff} (00:00:00 UTC) by copying them flat by filename into output/{out_dir}/ and saving JSON manifest output/{manifest} with keys 'archived' (sorted list of 'inputs/{src}/...' paths) and 'count' (integer).",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
from datetime import datetime, timezone
import shutil, json
cutoff = datetime({int(cutoff[:4])}, {int(cutoff[5:7])}, {int(cutoff[8:10])}, tzinfo=timezone.utc).timestamp()
src = Path('inputs/{src}'); out = Path('output/{out_dir}'); out.mkdir(parents=True, exist_ok=True)
moved = []
for p in sorted(src.rglob('*')):
    if p.is_file() and p.stat().st_mtime < cutoff:
        shutil.copy2(p, out / p.name)
        moved.append(p.as_posix())
Path('output/{manifest}').write_text(json.dumps({{'archived': moved, 'count': len(moved)}}, indent=2) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        m = json.loads((w / f"output/{manifest}").read_text(encoding="utf-8"))
        return f"Archived {m['count']} files older than {cutoff} from inputs/{src} into output/{out_dir}/."

    return {"prompt": prompt, "steps": [("I will check which files are older than the cutoff.", f"find inputs/{src} -type f -exec stat -f '%Sm %N' -t '%Y-%m-%d' {{}} + | sort"), ("Now I will copy the old files into the archive folder and write the manifest.", cmd)], "outputs": [f"output/{manifest}"], "summary": summary}


def make_remove_empty_dirs(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["messy", f"tree_{_tok(rng)}", f"nested_{rng.randint(10, 99)}"])
    out = rng.choice(["cleaned", f"clean_{_tok(rng, 3)}", "pruned"])
    report = rng.choice(["removed_dirs.json", "empty_removed.json", "removed.json"])
    d = ws / "inputs" / src
    _write(d / f"keep_{_tok(rng, 3)}.txt", "keep\n")
    (d / f"empty_{_tok(rng, 2)}").mkdir(parents=True)
    (d / "a" / f"empty_{_tok(rng, 2)}").mkdir(parents=True)
    _write(d / "a" / "b" / f"keep_{_tok(rng, 3)}.txt", "keep2\n")
    (d / "a" / "b" / f"empty_{_tok(rng, 2)}").mkdir(parents=True)
    prompt = _phrase(rng, [
        f"Copy inputs/{src} to output/{out}, remove all empty directories inside output/{out} recursively, and write output/{report} as a sorted JSON array of removed directory paths relative to output/{out} (e.g., 'a/empty_xx').",
        f"Make a cleaned copy of inputs/{src} at output/{out} with every empty folder pruned recursively, and write a sorted JSON array of removed directory paths relative to output/{out} to output/{report}.",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
import shutil, json
src = Path('inputs/{src}'); out = Path('output/{out}')
shutil.copytree(src, out)
removed = []
changed = True
while changed:
    changed = False
    for d in sorted([p for p in out.rglob('*') if p.is_dir()], key=lambda p: len(p.parts), reverse=True):
        if not any(d.iterdir()):
            removed.append(d.relative_to(out).as_posix())
            d.rmdir(); changed = True
Path('output/{report}').write_text(json.dumps(sorted(removed), indent=2) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        removed = json.loads((w / f"output/{report}").read_text(encoding="utf-8"))
        return f"Cleaned a copy of inputs/{src} at output/{out} and removed {len(removed)} empty directories."

    return {"prompt": prompt, "steps": [("I will inspect the directory tree first.", f"find inputs/{src} -type d | sort"), ("Now I will copy it, prune empty directories, and record them.", cmd)], "outputs": [f"output/{report}"], "summary": summary}


def make_zip_backup(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["notes", f"docs_{_tok(rng)}", f"papers_{rng.randint(10, 99)}"])
    zip_name = rng.choice(["notes_backup.zip", f"backup_{_tok(rng, 3)}.zip", "archive.zip"])
    sums = rng.choice(["checksums.json", "hashes.json", "sha256.json"])
    d = ws / "inputs" / src
    for i in range(rng.randint(3, 5)):
        p = d / ("sub/" if i % 2 else "") / f"file_{i}_{_tok(rng, 3)}.md"
        _write(p, f"content {i} {_tok(rng, 8)}\n" * rng.randint(1, 3))
    prompt = _phrase(rng, [
        f"Create output/{zip_name} containing all files under inputs/{src} stored with paths relative to inputs/{src} (without the 'inputs/{src}/' prefix), and write output/{sums} as a JSON object mapping each path relative to inputs/{src} to its lowercase SHA-256 hex digest.",
        f"Zip every file under inputs/{src} into output/{zip_name} using archive member paths relative to inputs/{src}, and save output/{sums} as a JSON dict mapping those same relative paths (without 'inputs/{src}/') to their lowercase SHA-256 hex digests.",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
import zipfile, hashlib, json
src = Path('inputs/{src}')
zpath = Path('output/{zip_name}')
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(src.rglob('*')):
        if p.is_file():
            zf.write(p, p.relative_to(src).as_posix())
checks = {{p.relative_to(src).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(src.rglob('*')) if p.is_file()}}
Path('output/{sums}').write_text(json.dumps(checks, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        checks = json.loads((w / f"output/{sums}").read_text(encoding="utf-8"))
        return f"Created output/{zip_name} with {len(checks)} files from inputs/{src} and recorded their SHA-256 checksums in output/{sums}."

    return {"prompt": prompt, "steps": [("I will list the files to back up.", f"find inputs/{src} -type f | sort"), ("Now I will build the zip archive and checksum map.", cmd)], "outputs": [f"output/{zip_name}", f"output/{sums}"], "summary": summary}


def make_permissions_audit(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["scripts", f"bin_{_tok(rng)}", f"tools_{rng.randint(10, 99)}"])
    out = rng.choice(["permissions.json", "modes.json", "perm_audit.json"])
    d = ws / "inputs" / src
    items = [(f"run_{_tok(rng, 2)}.sh", 0o755), (f"data_{_tok(rng, 2)}.txt", 0o644), (f"secret_{_tok(rng, 2)}.txt", 0o600), (f"tool_{_tok(rng, 2)}.py", 0o755), (f"world_{_tok(rng, 2)}.txt", 0o666)]
    rng.shuffle(items)
    for name, mode in items[: rng.randint(4, 5)]:
        p = d / name
        _write(p, f"{name}\n")
        os.chmod(p, mode)
    prompt = _phrase(rng, [
        f"Audit permissions of immediate files in inputs/{src} in sorted path order: write output/{out} as a JSON array of {{'path': 'inputs/{src}/...', 'mode': '<octal string like 0o755>', 'executable': <bool>, 'world_writable': <bool>}} objects.",
        f"Report permissions for every immediate file in inputs/{src} (sorted by path) as a JSON array in output/{out} where each item has keys 'path' ('inputs/{src}/...'), 'mode' (Python oct() string like '0o755'), 'executable' (bool), and 'world_writable' (bool).",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
import stat, json
rows = []
for p in sorted(Path('inputs/{src}').iterdir()):
    if p.is_file():
        mode = stat.S_IMODE(p.stat().st_mode)
        rows.append({{'path': p.as_posix(), 'mode': oct(mode), 'executable': bool(mode & 0o111), 'world_writable': bool(mode & 0o002)}})
Path('output/{out}').write_text(json.dumps(rows, indent=2) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        rows = json.loads((w / f"output/{out}").read_text(encoding="utf-8"))
        ex = sum(1 for r in rows if r["executable"]); ww = sum(1 for r in rows if r["world_writable"])
        return f"Audited {len(rows)} files in inputs/{src}: {ex} executable, {ww} world-writable; wrote output/{out}."

    return {"prompt": prompt, "steps": [("I will list file permissions in the folder.", f"ls -l inputs/{src}"), ("Now I will write a JSON permissions audit.", cmd)], "outputs": [f"output/{out}"], "summary": summary}


def make_hidden_files_audit(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["home", f"profile_{_tok(rng)}", f"dotfiles_{rng.randint(10, 99)}"])
    out = rng.choice(["hidden_files.json", "dotfiles.json", "hidden.json"])
    d = ws / "inputs" / src
    for name in (f".env_{_tok(rng, 2)}", f".config_{_tok(rng, 2)}", "visible.txt", f"sub/.secret_{_tok(rng, 2)}", f"sub/normal_{_tok(rng, 2)}.md"):
        _write(d / name, f"{name}\n")
    prompt = _phrase(rng, [
        f"Recursively find all hidden dotfiles (regular files whose filename starts with '.') under inputs/{src} and write output/{out} as a sorted JSON array of workspace-relative paths ('inputs/{src}/...').",
        f"List every hidden regular file starting with '.' recursively under inputs/{src} as a sorted JSON array of workspace-relative paths ('inputs/{src}/...') in output/{out}.",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
import json
hidden = sorted(p.as_posix() for p in Path('inputs/{src}').rglob('*') if p.is_file() and p.name.startswith('.'))
Path('output/{out}').write_text(json.dumps(hidden, indent=2) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        hidden = json.loads((w / f"output/{out}").read_text(encoding="utf-8"))
        return f"Found {len(hidden)} hidden dotfiles under inputs/{src} and listed them in output/{out}."

    return {"prompt": prompt, "steps": [("I will find hidden dotfiles in the folder tree.", f"find inputs/{src} -name '.*' -type f | sort"), ("Now I will write the hidden-files list as JSON.", cmd)], "outputs": [f"output/{out}"], "summary": summary}


def make_csv_cleanup(ws: Path, rng: random.Random) -> dict[str, Any]:
    name = rng.choice(["contacts.csv", f"people_{_tok(rng, 3)}.csv", "leads.csv"])
    out_csv = rng.choice(["cleaned.csv", f"clean_{_tok(rng, 3)}.csv", "deduped.csv"])
    summary_name = rng.choice(["summary.json", "stats.json", "counts.json"])
    rows = []
    n = rng.randint(5, 7)
    for i in range(n):
        email = rng.choice(["example.com", "test.org", "mail.net"])
        local = f"user{_tok(rng, 3)}"
        rows.append(f"Name{i},{local}@{email},{rng.choice(['ops', 'eng', 'sales'])}")
    # duplicate one email with different case
    dup = rows[0].split(",")[1]
    rows.append(f"CopyName,{dup.upper()},ops")
    rng.shuffle(rows)
    _write(ws / "inputs" / name, "name,email,team\n" + "\n".join(rows) + "\n")
    prompt = _phrase(rng, [
        f"Clean inputs/{name} (columns name,email,team): strip whitespace from each field, normalize email to lowercase, drop rows whose lowercased email was already seen (keep first occurrence), sort rows by normalized email ascending, and write output/{out_csv} (with header name,email,team) plus JSON output/{summary_name} with exact keys {{'input_rows': <int>, 'output_rows': <int>}}.",
        f"Deduplicate inputs/{name} (header name,email,team) by lowercased email keeping first occurrence: strip whitespace, normalize every email value to lowercase, sort by email ascending, save output/{out_csv}, and write row-count JSON output/{summary_name} with exact keys {{'input_rows': <int>, 'output_rows': <int>}}.",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
import csv, json
from pathlib import Path
rows = list(csv.DictReader(Path('inputs/{name}').open(encoding='utf-8')))
seen = set(); kept = []
for r in rows:
    key = r['email'].strip().lower()
    if key not in seen:
        seen.add(key); kept.append({{'name': r['name'].strip(), 'email': key, 'team': r['team'].strip()}})
kept.sort(key=lambda r: r['email'])
with Path('output/{out_csv}').open('w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['name', 'email', 'team']); w.writeheader(); w.writerows(kept)
Path('output/{summary_name}').write_text(json.dumps({{'input_rows': len(rows), 'output_rows': len(kept)}}, indent=2) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        s = json.loads((w / f"output/{summary_name}").read_text(encoding="utf-8"))
        return f"Cleaned inputs/{name}: {s['input_rows']} input rows became {s['output_rows']} unique rows in output/{out_csv}."

    return {"prompt": prompt, "steps": [("I will read the CSV and check for duplicate emails.", f"head -5 inputs/{name}"), ("Now I will deduplicate, sort, and write cleaned CSV plus summary.", cmd)], "outputs": [f"output/{out_csv}", f"output/{summary_name}"], "summary": summary, "error_first": f"head -5 inputs/{name[:-4]}_old.csv"}


def make_json_merge(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["configs", f"conf_{_tok(rng)}", f"settings_{rng.randint(10, 99)}"])
    merged_name = rng.choice(["merged", "combined", "final"]) + f"_{_tok(rng, 3)}.json"
    conflicts_name = rng.choice(["conflicts", "overrides", "diff"]) + f"_{_tok(rng, 3)}.json"
    d = ws / "inputs" / src
    port1, port2 = rng.randint(8000, 8999), rng.randint(9000, 9999)
    timeout = rng.choice([15, 30, 45, 60])
    _write(d / "a.json", json.dumps({"host": rng.choice(["localhost", "127.0.0.1"]), "port": port1, "debug": True, "retries": rng.randint(2, 5)}) + "\n")
    _write(d / "b.json", json.dumps({"port": port2, "timeout": timeout}) + "\n")
    _write(d / "c.json", json.dumps({"debug": False, "timeout": timeout, "owner": f"team_{_tok(rng, 2)}"}) + "\n")
    prompt = _phrase(rng, [
        f"Merge inputs/{src}/*.json in sorted filename order (later files override earlier keys) into output/{merged_name}. Also write output/{conflicts_name} as a JSON object mapping each conflicting key (only when a later file sets a value different from the current merged value) to a list of {{'file': '<later overriding basename e.g. b.json>', 'value': <later overriding value>}} entries in sorted filename order (record the later overriding file and its new value, not the earlier overridden file).",
        f"Combine inputs/{src}/*.json in sorted filename order (later wins) into output/{merged_name}, and record every value-changing override in output/{conflicts_name} using exact JSON schema {{'<key>': [{{'file': '<later overriding basename e.g. b.json>', 'value': <new overriding value>}}]}} — record the later file that overrides the key and its new value, not the earlier file (omit keys whose value did not change).",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
import json
merged = {{}}; conflicts = {{}}
for p in sorted(Path('inputs/{src}').glob('*.json')):
    data = json.loads(p.read_text(encoding='utf-8'))
    for k, v in data.items():
        if k in merged and merged[k] != v:
            conflicts.setdefault(k, []).append({{'file': p.name, 'value': v}})
        merged[k] = v
Path('output/{merged_name}').write_text(json.dumps(merged, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
Path('output/{conflicts_name}').write_text(json.dumps(conflicts, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        merged = json.loads((w / f"output/{merged_name}").read_text(encoding="utf-8"))
        conflicts = json.loads((w / f"output/{conflicts_name}").read_text(encoding="utf-8"))
        return f"Merged 3 config files from inputs/{src} into {len(merged)} keys in output/{merged_name}; recorded {len(conflicts)} conflicting keys in output/{conflicts_name}."

    return {"prompt": prompt, "steps": [("I will inspect the JSON config files.", f"for f in inputs/{src}/*.json; do echo \"$f\"; cat \"$f\"; done"), ("Now I will merge them in sorted filename order and record conflicts.", cmd)], "outputs": [f"output/{merged_name}", f"output/{conflicts_name}"], "summary": summary}


def make_system_info_report(ws: Path, rng: random.Random) -> dict[str, Any]:
    out = rng.choice(["system_info", "mac_summary", "host_report"]) + f"_{_tok(rng, 3)}.md"
    sections = rng.sample(["OS", "Architecture", "Memory", "Disk"], 3)
    _write(ws / "inputs" / f"request_{_tok(rng, 2)}.txt", "Write a short macOS system summary report.\n")
    prompt = _phrase(rng, [
        f"Create a read-only macOS system summary in output/{out} starting with heading '# macOS System Summary' and '## <Section>' sections in order for {', '.join(sections)}, using sw_vers (OS), uname -m (Architecture), sysctl -n hw.memsize (Memory), and df -h / (Disk) as appropriate. Do not modify system settings.",
        f"Write output/{out} with heading '# macOS System Summary' followed by '## <Section>' sections in order for {', '.join(sections)} using read-only commands sw_vers (OS), uname -m (Architecture), sysctl -n hw.memsize (Memory), and df -h / (Disk). Do not modify system settings.",
    ])
    cmd = f"""python3 - <<'PY'
import subprocess
from pathlib import Path
def out(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
wanted = {sections!r}
mapping = {{'OS': ('sw_vers', 'sw_vers'), 'Architecture': ('uname -m', 'uname -m'), 'Memory': ('sysctl -n hw.memsize', 'sysctl -n hw.memsize'), 'Disk': ('df -h /', 'df -h /')}}
lines = ['# macOS System Summary', '']
for sec in wanted:
    lines += [f'## {{sec}}', out(mapping[sec][1]), '']
Path('output/{out}').write_text('\\n'.join(lines).rstrip() + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        text = (w / f"output/{out}").read_text(encoding="utf-8")
        n = text.count("## ")
        return f"Collected read-only Mac system details ({', '.join(sections)}) and wrote {n} sections to output/{out}."

    return {"prompt": prompt, "steps": [("I will collect read-only macOS system details.", "sw_vers && uname -m && sysctl -n hw.memsize"), ("Now I will write the requested sections to the Markdown report.", cmd)], "outputs": [f"output/{out}"], "summary": summary}


def make_plist_audit(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["LaunchAgents", f"agents_{_tok(rng)}", f"plists_{rng.randint(10, 99)}"])
    out = rng.choice(["launch_agents.json", "agents.json", "plist_summary.json"])
    d = ws / "inputs" / src
    labels = [f"com.example.{_tok(rng, 3)}.backup", f"org.demo.{_tok(rng, 3)}.sync", f"net.local.{_tok(rng, 3)}.cleanup"]
    for i, label in enumerate(labels[: rng.randint(2, 3)]):
        data = {"Label": label, "ProgramArguments": [rng.choice(["/usr/bin/rsync", "/usr/bin/python3", "/bin/sh"]), f"arg_{_tok(rng, 2)}"], "RunAtLoad": rng.choice([True, False])}
        _write(d / f"{label}.plist", plistlib.dumps(data))
    prompt = _phrase(rng, [
        f"Parse every *.plist in inputs/{src} in sorted path order and write output/{out} as a JSON array of {{'file': 'inputs/{src}/...', 'label': <Label>, 'program': <ProgramArguments list>}} objects sorted by file.",
        f"Summarize every *.plist LaunchAgent in inputs/{src} (sorted by path) as a JSON array in output/{out} where each object has keys 'file' (workspace-relative path 'inputs/{src}/...'), 'label' (from Label), and 'program' (ProgramArguments list).",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
import plistlib, json
rows = []
for p in sorted(Path('inputs/{src}').glob('*.plist')):
    data = plistlib.loads(p.read_bytes())
    rows.append({{'file': p.as_posix(), 'label': data.get('Label'), 'program': data.get('ProgramArguments', [])}})
Path('output/{out}').write_text(json.dumps(rows, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        rows = json.loads((w / f"output/{out}").read_text(encoding="utf-8"))
        return f"Parsed {len(rows)} LaunchAgent plists from inputs/{src} and wrote labels/programs to output/{out}."

    return {"prompt": prompt, "steps": [("I will list the LaunchAgent plist files.", f"ls -1 inputs/{src}"), ("Now I will parse each plist and write a JSON summary.", cmd)], "outputs": [f"output/{out}"], "summary": summary}


def make_log_rotation(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["logs", f"logdir_{_tok(rng)}", f"var_{rng.randint(10, 99)}"])
    logname = rng.choice(["app.log", "service.log", "agent.log"])
    keep_n = rng.choice([30, 40, 50, 60])
    total = keep_n + rng.randint(40, 90)
    out = rng.choice(["app.log", "current.log", "recent.log"])
    rotated = rng.choice(["app.log.1", "old.log", "previous.log"])
    report = rng.choice(["rotation.json", "rotate_report.json", "log_summary.json"])
    lines = [f"2026-02-{(i % 28) + 1:02d} event {i} {_tok(rng, 4)}\n" for i in range(1, total + 1)]
    _write(ws / "inputs" / src / logname, "".join(lines))
    prompt = _phrase(rng, [
        f"Rotate inputs/{src}/{logname}: keep the last {keep_n} lines in output/{out} and put all earlier lines in output/{rotated} (preserving one line per original line with newline endings), and write JSON output/{report} with exact keys {{'total_lines': <int>, 'kept': <int>, 'rotated': <int>}}.",
        f"Split inputs/{src}/{logname} so the newest {keep_n} lines go to output/{out} and older lines go to output/{rotated} (newline-separated, one line per original line); save counts to output/{report} as JSON with exact keys {{'total_lines': <int>, 'kept': <int>, 'rotated': <int>}}.",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
import json
lines = Path('inputs/{src}/{logname}').read_text(encoding='utf-8').splitlines()
keep, old = lines[-{keep_n}:], lines[:-{keep_n}]
Path('output/{out}').write_text('\\n'.join(keep) + '\\n', encoding='utf-8')
Path('output/{rotated}').write_text('\\n'.join(old) + '\\n', encoding='utf-8')
Path('output/{report}').write_text(json.dumps({{'total_lines': len(lines), 'kept': len(keep), 'rotated': len(old)}}, indent=2) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        s = json.loads((w / f"output/{report}").read_text(encoding="utf-8"))
        return f"Rotated {s['total_lines']} lines: kept last {s['kept']} in output/{out} and moved {s['rotated']} older lines to output/{rotated}."

    return {"prompt": prompt, "steps": [("I will check the log length before rotating.", f"wc -l inputs/{src}/{logname}"), ("Now I will split the log into current and rotated files.", cmd)], "outputs": [f"output/{out}", f"output/{rotated}", f"output/{report}"], "summary": summary}


def make_broken_symlink_audit(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["links", f"aliases_{_tok(rng)}", f"shortcuts_{rng.randint(10, 99)}"])
    out = rng.choice(["broken_symlinks.json", "broken_links.json", "dangling.json"])
    d = ws / "inputs" / src
    real = f"real_{_tok(rng, 2)}.txt"
    _write(d / real, "real file\n")
    os.symlink(real, d / f"ok_{_tok(rng, 2)}.txt")
    os.symlink(f"missing_{_tok(rng, 2)}.txt", d / f"broken_{_tok(rng, 2)}.txt")
    _write(d / "sub" / f"note_{_tok(rng, 2)}.txt", "note\n")
    os.symlink(f"../nowhere_{_tok(rng, 2)}.txt", d / "sub" / f"broken_{_tok(rng, 2)}.txt")
    prompt = _phrase(rng, [
        f"Recursively find all broken/dangling symbolic links under inputs/{src} and write a sorted JSON array of their workspace-relative paths ('inputs/{src}/...') to output/{out}.",
        f"Audit symlinks recursively under inputs/{src} and save every dangling/broken link as a sorted JSON array of workspace-relative paths ('inputs/{src}/...') in output/{out}.",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
import json
broken = []
for p in sorted(Path('inputs/{src}').rglob('*')):
    if p.is_symlink() and not p.exists():
        broken.append(p.as_posix())
Path('output/{out}').write_text(json.dumps(broken, indent=2) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        broken = json.loads((w / f"output/{out}").read_text(encoding="utf-8"))
        return f"Found {len(broken)} broken symlinks under inputs/{src} and wrote them to output/{out}."

    return {"prompt": prompt, "steps": [("I will list symlinks and their targets.", f"ls -la inputs/{src} inputs/{src}/sub"), ("Now I will report broken symlinks as JSON.", cmd)], "outputs": [f"output/{out}"], "summary": summary}


def make_archive_by_month(ws: Path, rng: random.Random) -> dict[str, Any]:
    src = rng.choice(["receipts", f"invoices_{_tok(rng)}", f"bills_{rng.randint(10, 99)}"])
    out = rng.choice(["by_month", "monthly", "months"])
    index = rng.choice(["month_index.json", "months.json", "index.json"])
    d = ws / "inputs" / src
    months = ["2026-01", "2026-02", "2026-03", "2026-04"]
    chosen = rng.sample(months, rng.randint(2, 3))
    for m in chosen:
        for j in range(rng.randint(1, 2)):
            p = d / f"r_{m}_{j}_{_tok(rng, 2)}.txt"
            _write(p, f"receipt {m} {j} {_tok(rng)}\n")
            day = rng.randint(1, 25)
            _mtime(p, f"{m}-{day:02d}")
    prompt = _phrase(rng, [
        f"Copy immediate files from inputs/{src} into output/{out}/YYYY-MM/<filename> based on each file's local modification month (YYYY-MM), and write output/{index} as a JSON object mapping each 'YYYY-MM' month key to a sorted list of filenames (basenames only, not full paths).",
        f"Group immediate files in inputs/{src} by local modification month under output/{out}/YYYY-MM/<filename> and save output/{index} as a JSON dict mapping each 'YYYY-MM' key to a sorted list of basenames (filenames only, not paths).",
    ]) + " Never modify inputs/."
    cmd = f"""python3 - <<'PY'
from pathlib import Path
from datetime import datetime
import shutil, json
out = Path('output/{out}'); index = {{}}
for p in sorted(Path('inputs/{src}').iterdir()):
    if p.is_file():
        month = datetime.fromtimestamp(p.stat().st_mtime).strftime('%Y-%m')
        dest = out / month / p.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        index.setdefault(month, []).append(p.name)
Path('output/{index}').write_text(json.dumps({{k: sorted(v) for k, v in sorted(index.items())}}, indent=2) + '\\n', encoding='utf-8')
PY"""

    def summary(w: Path) -> str:
        idx = json.loads((w / f"output/{index}").read_text(encoding="utf-8"))
        return f"Filed files from inputs/{src} into {len(idx)} month folders under output/{out}/ and wrote output/{index}."

    return {"prompt": prompt, "steps": [("I will check the files and their dates.", f"find inputs/{src} -type f -exec stat -f '%Sm %N' -t '%Y-%m-%d' {{}} + | sort"), ("Now I will copy them into month folders and write the index.", cmd)], "outputs": [f"output/{index}"], "summary": summary}


BUILDERS: dict[str, Callable[[Path, random.Random], dict[str, Any]]] = {
    "organize_downloads": make_organize_downloads,
    "find_duplicates": make_find_duplicates,
    "large_files_report": make_large_files_report,
    "recent_files_report": make_recent_files_report,
    "bulk_rename": make_bulk_rename,
    "folder_inventory": make_folder_inventory,
    "disk_usage_report": make_disk_usage_report,
    "search_content": make_search_content,
    "archive_old_files": make_archive_old_files,
    "remove_empty_dirs": make_remove_empty_dirs,
    "zip_backup": make_zip_backup,
    "permissions_audit": make_permissions_audit,
    "hidden_files_audit": make_hidden_files_audit,
    "csv_cleanup": make_csv_cleanup,
    "json_merge": make_json_merge,
    "system_info_report": make_system_info_report,
    "plist_audit": make_plist_audit,
    "log_rotation": make_log_rotation,
    "broken_symlink_audit": make_broken_symlink_audit,
    "archive_by_month": make_archive_by_month,
}


PROMPT_CONTRACT_RULES: dict[str, tuple[tuple[str, ...], ...]] = {
    "organize_downloads": (
        (".pdf",), (".txt",), (".md",), (".docx",), (".csv",), (".xlsx",),
        (".jpg",), (".png",), (".zip",), (".py",), (".mp4",),
        ("documents",), ("images",), ("archives",), ("code",), ("media",), ("other",),
        ("relative",), ("not an absolute path", "not absolute paths"), ("Never modify inputs/",),
    ),
    "find_duplicates": (
        ("SHA-256",), ("sorted",), ("JSON",), ("workspace-relative", "relative"), ("Never modify inputs/",),
    ),
    "large_files_report": (
        ("# Files >=",), ("bytes",), ("- <path>: <size> bytes",), ("descending", "largest first"), ("ascending",), ("Never modify inputs/",),
    ),
    "recent_files_report": (
        ("UTC",), ("sorted",), ("JSON",), ("workspace-relative", "relative"), ("Never modify inputs/",),
    ),
    "bulk_rename": (
        ("IMG_*.JPG",), ("_001.jpg",), ("3-digit zero-padded",), ("lowercase",), ("sorted",), ("JSON",), ("Never modify inputs/",),
    ),
    "folder_inventory": (
        ("including",), ("file_count",), ("total_bytes",), ("recursive",), ("Never modify inputs/",),
    ),
    "disk_usage_report": (
        ("# Disk usage for",), ("- <path>: <size> bytes",), ("recursive",), ("descending", "largest first"), ("ascending",), ("Never modify inputs/",),
    ),
    "search_content": (
        ("'file'",), ("'line'",), ("'text'",), ("1-based",), ("sorted",), ("not an absolute path", "not absolute paths"), ("Never modify inputs/",),
    ),
    "archive_old_files": (
        ("UTC",), ("flat",), ("'archived'",), ("'count'",), ("sorted",), ("Never modify inputs/",),
    ),
    "remove_empty_dirs": (
        ("relative to output/",), ("sorted",), ("JSON",), ("recursively",), ("Never modify inputs/",),
    ),
    "zip_backup": (
        ("relative to inputs/",), ("SHA-256",), ("lowercase",), ("JSON",), ("Never modify inputs/",),
    ),
    "permissions_audit": (
        ("'path'",), ("'mode'",), ("'executable'",), ("'world_writable'",), ("0o755",), ("sorted",), ("Never modify inputs/",),
    ),
    "hidden_files_audit": (
        ("'.'",), ("sorted",), ("JSON",), ("workspace-relative", "relative"), ("Never modify inputs/",),
    ),
    "csv_cleanup": (
        ("lowercase",), ("strip whitespace",), ("input_rows",), ("output_rows",), ("name,email,team",), ("sort",), ("Never modify inputs/",),
    ),
    "json_merge": (
        ("'file'",), ("'value'",), ("basename",), ("later",), ("sorted",), ("did not change", "different from"), ("not the earlier",), ("Never modify inputs/",),
    ),
    "system_info_report": (
        ("# macOS System Summary",), ("## <Section>",), ("sw_vers",), ("uname -m",), ("sysctl -n hw.memsize",), ("df -h /",),
    ),
    "plist_audit": (
        ("'file'",), ("'label'",), ("'program'",), ("ProgramArguments",), ("sorted",), ("Never modify inputs/",),
    ),
    "log_rotation": (
        ("total_lines",), ("kept",), ("rotated",), ("newline",), ("Never modify inputs/",),
    ),
    "broken_symlink_audit": (
        ("workspace-relative",), ("sorted",), ("JSON",), ("Never modify inputs/",),
    ),
    "archive_by_month": (
        ("YYYY-MM",), ("basenames",), ("sorted",), ("JSON",), ("Never modify inputs/",),
    ),
}


def check_prompt_contract(family: str, prompt: str) -> list[str]:
    """Return list of missing verifier-enforced contract phrases for a family prompt (empty = pass)."""
    rules = PROMPT_CONTRACT_RULES.get(family)
    if not rules:
        return [f"unknown_family:{family}"]
    missing: list[str] = []
    for alts in rules:
        if not any(tok in prompt for tok in alts):
            missing.append(" | ".join(alts))
    return missing


FAMILY_COT_SPECS: dict[str, dict[str, str]] = {
    "organize_downloads": {
        "inspect_focus": "exact immediate filenames and extensions inside the source folder, ensuring we do not descend into subdirectories or touch inputs/",
        "exec_plan": "Map every lowercased file extension strictly to documents (.pdf/.txt/.md/.docx/.csv/.xlsx), images (.jpg/.png), archives (.zip), code (.py), media (.mp4), or other; copy with shutil.copy2 into output/<out>/<category>/<filename>; record workspace-relative 'inputs/...' -> 'output/...' pairs sorted by key in the JSON manifest.",
        "verify_focus": "all copied files exist under the expected category subfolders and the JSON manifest parses cleanly with exact relative source/destination paths (no absolute paths).",
    },
    "find_duplicates": {
        "inspect_focus": "every nested file path under the source tree so we can compute SHA-256 digests over regular files only",
        "exec_plan": "Hash every file recursively with hashlib.sha256, group workspace-relative paths by hex digest, filter strictly to groups with len(group) > 1, sort paths inside each group lexicographically, and sort the outer list of groups before writing formatted JSON.",
        "verify_focus": "the JSON report is a sorted array of sorted arrays with >=2 paths per group and no unique files leaked in.",
    },
    "large_files_report": {
        "inspect_focus": "the directory tree and approximate file sizes so we know which files meet or exceed the exact byte threshold",
        "exec_plan": "Recursively scan regular files with Path.rglob('*'), keep files with st_size >= limit, sort by (-size, path) so ties break lexicographically ascending, and emit Markdown starting with the exact heading '# Files >= <limit> bytes', a blank line, and '- <path>: <size> bytes' bullets.",
        "verify_focus": "exact Markdown heading line, blank separator, descending size ordering, exact byte counts, and workspace-relative paths.",
    },
    "recent_files_report": {
        "inspect_focus": "recursive file paths and their modification timestamps before applying the exact UTC midnight cutoff",
        "exec_plan": "Construct the exact cutoff timestamp using datetime(..., tzinfo=timezone.utc).timestamp(), walk all regular files recursively, keep paths with st_mtime >= cutoff, sort workspace-relative paths lexicographically, and serialize as a JSON array.",
        "verify_focus": "valid JSON array containing only files on or after the UTC cutoff date in sorted workspace-relative path order.",
    },
    "bulk_rename": {
        "inspect_focus": "the exact IMG_*.JPG filenames in sorted order so sequential numbering (001, 002, ...) is deterministic",
        "exec_plan": "Iterate over sorted(src.glob('IMG_*.JPG')) starting at index 1, format each destination as '<prefix>_{idx:03d}.jpg' (3-digit zero-padded, lowercase .jpg), copy with shutil.copy2 without altering inputs/, and save the sorted relative path map as JSON.",
        "verify_focus": "every renamed lowercase .jpg file exists under output/ and the JSON map pairs each relative source IMG_*.JPG with its sequential destination.",
    },
    "folder_inventory": {
        "inspect_focus": "the complete directory hierarchy including the root input folder and all nested subdirectories",
        "exec_plan": "Collect [root] + sorted subdirectories via rglob('*'), compute recursive file_count and total_bytes across all descendant regular files for each directory, and write a sorted JSON object keyed by workspace-relative directory paths.",
        "verify_focus": "the JSON object includes the root input folder and every subfolder with exact integer file_count and total_bytes keys.",
    },
    "disk_usage_report": {
        "inspect_focus": "the immediate subdirectories of the source folder and their approximate disk usage",
        "exec_plan": "Iterate over direct child directories only, sum st_size recursively over all regular files inside each child directory, sort by (-total_bytes, path), and write Markdown with exact heading '# Disk usage for <src>', a blank line, and '- <path>: <size> bytes' bullets.",
        "verify_focus": "exact heading line, immediate subdirectories only, largest-first ordering, and exact byte totals.",
    },
    "search_content": {
        "inspect_focus": "matching lines and exact relative file paths across the folder tree before formatting structured JSON",
        "exec_plan": "Walk sorted(Path('inputs/<src>').rglob('*')) for regular files, enumerate lines starting at 1 with .splitlines(), keep lines containing the exact case-sensitive keyword, and emit JSON objects {'file': p.as_posix(), 'line': i, 'text': line} using relative paths (never absolute paths).",
        "verify_focus": "valid JSON list ordered by relative file path then 1-based line number, with exact keys 'file', 'line', and 'text' and no absolute paths.",
    },
    "archive_old_files": {
        "inspect_focus": "all recursive files and their modification dates relative to the UTC cutoff",
        "exec_plan": "Compute the UTC midnight cutoff timestamp, copy every regular file with st_mtime < cutoff flat by filename into output/<out_dir>/, and write JSON {'archived': sorted_source_paths, 'count': len(archived)} with workspace-relative paths.",
        "verify_focus": "copied files exist flat inside the archive directory and the JSON manifest has exact keys 'archived' and 'count' matching the archived count.",
    },
    "remove_empty_dirs": {
        "inspect_focus": "the full directory tree under inputs/ so we can identify both leaf empty directories and parent directories that become empty after pruning",
        "exec_plan": "Copy the tree to output/<out> with shutil.copytree (keeping inputs/ untouched), iteratively remove empty directories bottom-up until a fixed point is reached, record each removed path relative to output/<out>, and write the sorted list as JSON.",
        "verify_focus": "zero empty directories remain under output/<out> and the JSON report lists sorted paths relative to output/<out>.",
    },
    "zip_backup": {
        "inspect_focus": "all files under the source directory and their paths relative to inputs/<src>",
        "exec_plan": "Create the zip archive with zipfile.ZIP_DEFLATED storing each member at p.relative_to(src).as_posix() (no 'inputs/<src>/' prefix), and write the SHA-256 checksum JSON mapping those exact same relative paths to lowercase hex digests.",
        "verify_focus": "the zip archive opens cleanly with expected relative member names and every member matches its SHA-256 entry in the checksum JSON.",
    },
    "permissions_audit": {
        "inspect_focus": "the immediate files and POSIX permission bits inside the source directory",
        "exec_plan": "Iterate over sorted immediate regular files, extract stat.S_IMODE(st_mode), compute mode=oct(mode), executable=bool(mode & 0o111), and world_writable=bool(mode & 0o002), and write the JSON array with keys path, mode, executable, world_writable.",
        "verify_focus": "valid JSON array sorted by relative path with octal mode strings (e.g. '0o755') and accurate boolean flags.",
    },
    "hidden_files_audit": {
        "inspect_focus": "all nested dotfiles starting with '.' under the source directory",
        "exec_plan": "Walk Path('inputs/<src>').rglob('*'), filter to regular files where p.name.startswith('.'), sort their workspace-relative POSIX paths, and write the JSON array.",
        "verify_focus": "valid JSON array containing only hidden regular files (no visible files or directories) as sorted workspace-relative paths.",
    },
    "csv_cleanup": {
        "inspect_focus": "the CSV header, row count, whitespace, and case-variant duplicate emails in the input file",
        "exec_plan": "Read rows with csv.DictReader, strip whitespace from name/email/team, normalize email with .strip().lower(), deduplicate keeping the first occurrence per lowercased email, sort kept rows by normalized email ascending, write output CSV with csv.DictWriter(..., fieldnames=['name', 'email', 'team']) and header, and write JSON {'input_rows': len(rows), 'output_rows': len(kept)}.",
        "verify_focus": "cleaned CSV has exact header name,email,team, every email is lowercased and unique, rows are sorted ascending, and the JSON summary has exact keys input_rows and output_rows.",
    },
    "json_merge": {
        "inspect_focus": "the sorted list of JSON config files and each file's keys/values so we can distinguish value-changing overrides from unchanged keys",
        "exec_plan": "Iterate sorted(Path('inputs/<src>').glob('*.json')), track merged keys, and ONLY when k in merged and merged[k] != v append {'file': p.name, 'value': v} (the later overriding file basename and its new value, not the earlier overridden file) to conflicts[k] before updating merged[k] = v.",
        "verify_focus": "merged JSON has all final keys/values, and conflicts JSON maps each changed key to [{'file': '<later basename>', 'value': <new value>}] with unchanged keys omitted.",
    },
    "system_info_report": {
        "inspect_focus": "the read-only macOS system command outputs before assembling the requested Markdown sections",
        "exec_plan": "Run only the safe read-only commands (sw_vers, uname -m, sysctl -n hw.memsize, df -h /), format output starting with '# macOS System Summary' followed by each requested '## <Section>' block in exact prompt order, and write the Markdown file.",
        "verify_focus": "the report starts with '# macOS System Summary', contains every requested '## <Section>' heading in order, and includes non-empty command output.",
    },
    "plist_audit": {
        "inspect_focus": "all *.plist files in the LaunchAgents directory",
        "exec_plan": "Parse each sorted *.plist via plistlib.loads(p.read_bytes()), extract file=p.as_posix(), label=data.get('Label'), and program=data.get('ProgramArguments', []), and write the sorted JSON array.",
        "verify_focus": "valid JSON array sorted by relative file path with exact keys file, label, and program.",
    },
    "log_rotation": {
        "inspect_focus": "the total line count of the input log file before slicing",
        "exec_plan": "Read lines with .splitlines(), slice keep=lines[-N:] and old=lines[:-N], write each file using '\\n'.join(...) + '\\n' (so lines are never concatenated without newlines), and save JSON {'total_lines': len(lines), 'kept': len(keep), 'rotated': len(old)}.",
        "verify_focus": "both output log files have the exact expected line counts with proper newline endings and the JSON report has exact keys total_lines, kept, and rotated.",
    },
    "broken_symlink_audit": {
        "inspect_focus": "all symbolic links and targets across the directory tree",
        "exec_plan": "Recursively check Path.rglob('*') for entries where p.is_symlink() and not p.exists(), collect their workspace-relative POSIX paths ('inputs/<src>/...'), sort lexicographically, and write as JSON.",
        "verify_focus": "valid JSON array containing only dangling symlink workspace-relative paths in sorted order.",
    },
    "archive_by_month": {
        "inspect_focus": "the immediate input files and their modification dates before grouping by YYYY-MM",
        "exec_plan": "Compute month=datetime.fromtimestamp(st_mtime).strftime('%Y-%m') for each immediate regular file, copy to output/<out>/<month>/<filename>, and write JSON mapping each sorted 'YYYY-MM' key to a sorted list of basenames (filenames only, not full paths).",
        "verify_focus": "files are copied into output/<out>/YYYY-MM/ folders and the JSON index maps each month to sorted basenames only.",
    },
}


def _build_error_scenario(family: str, task: dict[str, Any], seed: int) -> tuple[str, str, str]:
    """Return (failing_thought, failing_cmd, diagnosis_reason) covering realistic failure modes.

    Never retries an identical command: every scenario executes a genuinely failing command in the
    workspace and diagnoses the exact real error output before switching to the corrected approach.
    """
    if task.get("error_first") and family in ("organize_downloads", "find_duplicates"):
        bad_cmd = task["error_first"]
        return (
            "Before transforming any files or writing JSON deliverables, I should inspect the exact contents of the source folder under `inputs/` "
            "to verify every filename, subdirectory, and file extension while keeping `inputs/` strictly read-only. "
            "Let me run a quick read-only directory listing command first so I can plan the exact Python implementation against real observed files.",
            bad_cmd,
            "The listing failed because I truncated the input directory name. Retrying the same command would fail identically; I need to use the exact input directory path specified in the prompt.",
        )
    if family in ("recent_files_report", "archive_old_files", "large_files_report", "hidden_files_audit"):
        bad_cmd = "find inputs -type f -printf '%TY-%Tm-%Td %s %p\\n'"
        return (
            "Before writing the Python transformation script, I want to inspect all files under `inputs/` along with their modification timestamps and exact byte sizes "
            "so I can double-check boundary conditions against the prompt's cutoff or threshold without modifying any source files. "
            "Let me try listing file dates, sizes, and paths with `find -printf` first.",
            bad_cmd,
            "macOS uses BSD `find`, which does not support GNU `-printf` (`unknown primary or operator`). Retrying `-printf` will always fail on macOS; instead I will switch to macOS-compatible `stat -f` / `du` or Python `pathlib`.",
        )
    if family in ("csv_cleanup", "permissions_audit", "bulk_rename", "folder_inventory"):
        bad_cmd = (
            "python3 - <<'PY'\n"
            "import csv, io\n"
            "buf = io.StringIO()\n"
            "w = csv.DictWriter(buf, fieldwidth=40)\n"
            "w.writeheader()\n"
            "PY"
        )
        return (
            "I want to make sure my output serialization code formats headers and structured rows cleanly before running the full transformation on the workspace inputs. "
            "Let me test a quick in-memory Python `csv.DictWriter` check first without touching any files in `inputs/` or `output/`.",
            bad_cmd,
            "Python raised `TypeError` because `csv.DictWriter` requires an explicit `fieldnames` sequence and does not accept `fieldwidth`. I must not re-run that broken call; instead I will inspect the real inputs cleanly and pass explicit `fieldnames` in the transformation script.",
        )
    if family in ("json_merge", "search_content", "zip_backup", "remove_empty_dirs"):
        bad_cmd = (
            "python3 - <<'PY'\n"
            "cfg = {'host': 'localhost'}\n"
            "if len(cfg.get('overrides')) > 0:\n"
            "    print('has overrides')\n"
            "PY"
        )
        return (
            "Before processing the workspace inputs and writing deliverables under `output/`, I want to double-check a small helper guard for optional dictionary keys "
            "so I handle missing keys safely without unexpected runtime errors or mutating `inputs/`. Let me test the key-lookup helper in Python first.",
            bad_cmd,
            "Python crashed with `TypeError: object of type 'NoneType' has no len()` because `dict.get('overrides')` returns `None` when the key is absent. Repeating the same script will hit the exact same `TypeError`; I should inspect the real input files first and guard optional lookups with explicit `k in merged and merged[k] != v` / `(d.get(...) or [])` checks.",
        )
    # Remaining families (disk_usage_report, system_info_report)
    bad_cmd = (
        "python3 - <<'PY'\n"
        "payload = {'checked': True}\n"
        "print(json.dumps(payload))\n"
        "PY"
    )
    return (
        "Before inspecting the workspace inputs and generating the final Markdown report under `output/`, I want to verify that the local Python environment runs cleanly "
        "for structured summary formatting without modifying any files. Let me run a tiny inline Python verification check first.",
        bad_cmd,
        "Python raised `NameError: name 'json' is not defined` because I omitted `import json`. Rather than retrying the broken snippet, I will include every required stdlib import explicitly and start by inspecting the real workspace inputs.",
    )


def _build_verify_cmd(family: str, outputs: Sequence[str]) -> str:
    """Build a concise, family-specific content & contract verification command (not just `find`)."""
    outs = list(outputs)
    if family == "organize_downloads":
        return f"find output -type f | sort && cat {outs[0]}"
    if family == "find_duplicates":
        return f"ls -lh {outs[0]} && cat {outs[0]}"
    if family == "large_files_report":
        return f"wc -l {outs[0]} && cat {outs[0]}"
    if family == "recent_files_report":
        return f"ls -l {outs[0]} && python3 -m json.tool {outs[0]}"
    if family == "bulk_rename":
        return f"find output -type f | sort && head -n 40 {outs[0]}"
    if family == "folder_inventory":
        return f"ls -lh {outs[0]} && head -n 40 {outs[0]}"
    if family == "disk_usage_report":
        return f"ls -l {outs[0]} && cat {outs[0]}"
    if family == "search_content":
        return f"wc -c {outs[0]} && cat {outs[0]}"
    if family == "archive_old_files":
        return f"find output -maxdepth 3 -type f | sort && cat {outs[0]}"
    if family == "remove_empty_dirs":
        return f"find output -type d -empty | wc -l && cat {outs[0]}"
    if family == "zip_backup":
        return f"unzip -l {outs[0]} && cat {outs[1]}"
    if family == "permissions_audit":
        return f"ls -l {outs[0]} && cat {outs[0]}"
    if family == "hidden_files_audit":
        return f"wc -c {outs[0]} && python3 -m json.tool {outs[0]}"
    if family == "csv_cleanup":
        return f"cat {outs[0]} && echo '---' && cat {outs[1]}"
    if family == "json_merge":
        return f"head -n 40 {outs[0]} && echo '---' && cat {outs[1]}"
    if family == "system_info_report":
        return f"grep -n '^#' {outs[0]} && head -n 30 {outs[0]}"
    if family == "plist_audit":
        return f"ls -la {outs[0]} && cat {outs[0]}"
    if family == "log_rotation":
        return f"wc -l {outs[0]} {outs[1]} && head -n 2 {outs[0]} && cat {outs[2]}"
    if family == "broken_symlink_audit":
        return f"python3 -c \"import json; items = json.load(open('{outs[0]}')); print('broken_count=', len(items), items)\""
    if family == "archive_by_month":
        return f"find output -type f | sort && python3 -m json.tool {outs[0]}"
    return "ls -lh " + " ".join(outs) + " && head -n 40 " + " ".join(outs)


def _summarize_observed_output(raw_out: str, max_lines: int = 5) -> str:
    lines = [ln.strip() for ln in raw_out.splitlines() if ln.strip()]
    if not lines:
        return "no stdout lines"
    preview = "; ".join(lines[:max_lines])
    if len(lines) > max_lines:
        preview += f" (+{len(lines) - max_lines} more lines)"
    return preview[:320]


def _assistant(reasoning: str, calls: list[dict[str, Any]] | None = None, content: str = "") -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    if calls:
        msg["tool_calls"] = calls
    return msg


def _call(cid: str, command: str) -> dict[str, Any]:
    return {"id": cid, "type": "function", "function": {"name": "bash", "arguments": {"command": command}}}


def _tool(cid: str, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": cid, "content": content}


def build_row(family: str, seed: int, system_prompt: str, tools: list[Any], *, split: str, error_fix: bool = False) -> dict[str, Any]:
    rng = random.Random(seed * 7919 + sum(ord(c) for c in family))
    spec = FAMILY_COT_SPECS[family]
    with tempfile.TemporaryDirectory(prefix="real-mac-sft-") as td:
        ws = Path(td) / "ws"
        (ws / "inputs").mkdir(parents=True)
        (ws / "output").mkdir(parents=True)
        task = BUILDERS[family](ws, rng)
        task_id = "MAC-" + _tok(rng, 6)
        prompt = f"Task ID: {task_id}\n" + task["prompt"]
        contract_issues = check_prompt_contract(family, task["prompt"])
        if contract_issues:
            raise RuntimeError(f"Prompt contract failed for {family} seed={seed}: {contract_issues}")
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        call_no = 0
        diagnosis_prefix = ""
        if error_fix:
            fail_thought, fail_cmd, diag_reason = _build_error_scenario(family, task, seed)
            call_no += 1
            first = _run_bash(fail_cmd, ws)
            if first["returncode"] == 0:
                raise RuntimeError(f"error_fix scenario unexpectedly succeeded for {family} seed={seed}")
            messages.append(_assistant(fail_thought, [_call(f"call_{call_no}", fail_cmd)]))
            messages.append(_tool(f"call_{call_no}", first["content"]))
            err_line = _summarize_observed_output(first["content"], max_lines=2)
            diagnosis_prefix = (
                f"The previous command failed with error: `{err_line}`. "
                f"Root cause diagnosis: {diag_reason} "
                "I will NOT repeat the failing command; instead I will run a clean read-only inspection next.\n\n"
            )

        inspect_cmd = task["steps"][0][1]
        exec_cmd = task["steps"][1][1]
        outputs_list = ", ".join(task["outputs"])

        # Step 1: Inspect & Plan
        inspect_thought = (
            diagnosis_prefix
            + f"Let me carefully review all requirements for {task_id} before writing any output files. "
            f"Required deliverables: {outputs_list}. "
            f"I must strictly preserve everything under `inputs/` without modifying, renaming, or deleting source files. "
            f"First, I will inspect {spec['inspect_focus']} using a read-only bash command so my implementation is grounded in the actual workspace files and edge cases."
        )
        call_no += 1
        inspect_res = _run_bash(inspect_cmd, ws)
        if inspect_res["returncode"] != 0:
            raise RuntimeError(f"{family} seed={seed} inspect failed: {inspect_res['content'][-500:]}")
        messages.append(_assistant(inspect_thought, [_call(f"call_{call_no}", inspect_cmd)]))
        messages.append(_tool(f"call_{call_no}", inspect_res["content"]))

        # Step 2: Plan & Execute grounded in observed inspection output
        obs_summary = _summarize_observed_output(inspect_res["content"], max_lines=5)
        exec_thought = (
            f"Inspection succeeded and showed: {obs_summary}. "
            f"Now I can design the exact transformation to satisfy every contract detail in the prompt:\n"
            f"1. Algorithm & schema: {spec['exec_plan']}\n"
            f"2. Safety & hygiene: import every required standard-library module explicitly, use deterministic sorting, "
            f"create parent directories under `output/` as needed, end text/JSON files with a single trailing newline, "
            f"and keep `inputs/` completely read-only.\n"
            f"3. After execution, I will verify both file existence and actual parsed contents of {outputs_list} before reporting completion."
        )
        call_no += 1
        exec_res = _run_bash(exec_cmd, ws)
        if exec_res["returncode"] != 0:
            raise RuntimeError(f"{family} seed={seed} execute failed: {exec_res['content'][-500:]}")
        messages.append(_assistant(exec_thought, [_call(f"call_{call_no}", exec_cmd)]))
        messages.append(_tool(f"call_{call_no}", exec_res["content"]))

        # Step 3: Content & Contract Verification (never just `find output -type f | sort`)
        verify_cmd = _build_verify_cmd(family, task["outputs"])
        verify_thought = (
            f"The transformation command exited with code 0. Listing filenames alone is not enough because a script can exit 0 "
            f"while producing an empty file, wrong JSON keys, unnormalized casing, or absolute paths. "
            f"I will run a verification check on {outputs_list} to confirm non-zero byte sizes and inspect {spec['verify_focus']}."
        )
        call_no += 1
        verify_res = _run_bash(verify_cmd, ws)
        if verify_res["returncode"] != 0:
            raise RuntimeError(f"{family} seed={seed} verify failed: {verify_res['content'][-500:]}")
        messages.append(_assistant(verify_thought, [_call(f"call_{call_no}", verify_cmd)]))
        messages.append(_tool(f"call_{call_no}", verify_res["content"]))

        missing = [o for o in task["outputs"] if not (ws / o).is_file()]
        if missing:
            raise RuntimeError(f"{family} seed={seed} missing outputs: {missing}")

        # Step 4: Final Synthesis (distinct reasoning vs visible response; ZERO THINK == TEXT echoing)
        verify_obs = _summarize_observed_output(verify_res["content"], max_lines=4)
        final_text = _sanitize(task["summary"](ws))
        final_thought = (
            f"Verification passed with parsed output confirming: {verify_obs}. "
            f"Every required file ({outputs_list}) exists, is non-empty, matches the exact requested schema and ordering, "
            f"and `inputs/` was never modified. I have verified all counts directly from the generated files and can now "
            f"present a concise, accurate completion summary to the user without guessing or over-claiming."
        )
        assert final_thought.strip() != final_text.strip(), "THINK == TEXT echo detected"
        messages.append(_assistant(final_thought, content=final_text))
    rid = f"mac-{family}-{seed}" + ("-errorfix" if error_fix else "")
    return {"id": rid, "family": family, "split": split, "tools": tools, "messages": messages, "prompt": prompt}


def _extract_python_snippets_from_bash(cmd: str) -> list[str]:
    """Extract embedded python heredoc blocks from bash commands for AST & undefined-name auditing."""
    snippets: list[str] = []
    for m in re.finditer(r"python3?\s+-\s*<<\s*'?([A-Za-z_][A-Za-z0-9_]*)'?\n(.*?)\n\1(?:\s*$|\n)", cmd, flags=re.S):
        snippets.append(m.group(2))
    return snippets


def _approx_tokens(text: str) -> int:
    """Deterministic subword-like token count estimate (~4 chars/token floor + word/punct split)."""
    if not text:
        return 0
    pieces = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)
    return max(len(pieces), round(len(text) / 4))


def load_distilled_base_traces(
    trace_dir: Path,
    trained_families: Sequence[str],
    system_prompt: str,
    tools: list[Any],
) -> list[dict[str, Any]]:
    """Convert passing Base M5 traces (from strictly disjoint train-only seeds < 300) into SFT rows."""
    allowed_fams = set(trained_families)
    rows: list[dict[str, Any]] = []
    if not trace_dir.is_dir():
        return rows
    for p in sorted(trace_dir.rglob("bench-*.json")):
        tr = json.loads(p.read_text(encoding="utf-8"))
        if not (tr.get("passed") is True and tr.get("status") == "ok" and tr.get("protected") is True):
            continue
        fam = tr.get("family", "")
        if fam not in allowed_fams or fam in HELD_OUT_FAMILIES:
            continue
        m_seed = re.search(r"-(\d+)$", str(tr.get("id", "")))
        if not m_seed or int(m_seed.group(1)) >= 300:
            # Strict zero-leakage guard: reject val (300..499) and bench (500+) seeds.
            continue
        steps = tr.get("steps") or []
        if len(steps) < 2:
            continue
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": _sanitize(str(tr.get("prompt") or ""))},
        ]
        bad = False
        prev_failed_cmd: str | None = None
        for s_idx, step in enumerate(steps):
            think = _sanitize(str(step.get("thinking") or "")).strip()
            text = _sanitize(str(step.get("text") or "")).strip()
            if "<think>" in think or "</think>" in think or "<think>" in text or "</think>" in text:
                bad = True
                break
            if "<tool_call>" in think or "</tool_call>" in think:
                bad = True
                break
            if think and text and think == text:
                bad = True
                break
            tcs = step.get("tool_calls") or []
            norm_calls: list[dict[str, Any]] = []
            tool_results: list[dict[str, Any]] = []
            for t_idx, tc in enumerate(tcs):
                cid = f"call_{s_idx + 1}_{t_idx + 1}"
                name = str(tc.get("name") or "bash")
                raw_args = tc.get("arguments") or {}
                if isinstance(raw_args, dict):
                    clean_args = {k: _sanitize(v) if isinstance(v, str) else v for k, v in raw_args.items()}
                else:
                    clean_args = raw_args
                res = tc.get("result") or {}
                res_out = _sanitize(str(res.get("output") or "(no output)"))[:4000]
                is_err = bool(res.get("is_error"))
                cmd_key = json.dumps({"name": name, "arguments": clean_args}, sort_keys=True)
                if is_err and prev_failed_cmd == cmd_key:
                    bad = True
                    break
                prev_failed_cmd = cmd_key if is_err else None
                norm_calls.append({"id": cid, "type": "function", "function": {"name": name, "arguments": clean_args}})
                tool_results.append(_tool(cid, res_out))
            if bad:
                break
            if not think:
                think = "Let me review the current workspace state and take the next required step carefully."
            msgs.append(_assistant(think, norm_calls or None, content=text))
            msgs.extend(tool_results)
        if bad or msgs[-1]["role"] != "assistant" or not (msgs[-1].get("content") or "").strip():
            continue
        rows.append({
            "id": f"mac-base-cot-{fam}-{m_seed.group(1)}",
            "family": fam,
            "split": "train",
            "source": "distilled_base_m5",
            "tools": tools,
            "messages": msgs,
            "prompt": msgs[1]["content"],
        })
    return rows


def _assistant_signature(rec: dict[str, Any]) -> str:
    parts = []
    for m in rec["messages"]:
        if m.get("role") == "assistant":
            parts.append(json.dumps({"content": m.get("content") or "", "tool_calls": m.get("tool_calls") or [], "reasoning": m.get("reasoning_content") or ""}, sort_keys=True, ensure_ascii=False))
    return "\n".join(parts)


def audit_dataset(train: list[dict[str, Any]], val: list[dict[str, Any]], trained_families: list[str]) -> dict[str, Any]:
    """Comprehensive hygiene, leakage, AST/undefined-name, and CoT-length audit."""
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.pruning.distill_data import find_undefined_names

    all_rows = list(train) + list(val)
    personal_hits = 0
    think_tag_leaks = 0
    think_equals_text = 0
    identical_retry_hits = 0
    ast_errors: list[str] = []
    undef_errors: list[str] = []
    reasoning_tok_counts: list[int] = []
    total_asst_tok_counts: list[int] = []

    for rec in all_rows:
        blob = json.dumps(rec, ensure_ascii=False)
        if re.search(r"/Users/[^/\s\"']+", blob):
            personal_hits += 1
        msgs = rec["messages"]
        is_error_fix = rec["id"].endswith("-errorfix")
        first_call_seen = False
        prev_cmd: str | None = None
        for idx, m in enumerate(msgs):
            if m.get("role") != "assistant":
                continue
            r_txt = str(m.get("reasoning_content") or "")
            c_txt = str(m.get("content") or "")
            if any(tag in r_txt for tag in ("<think>", "</think>", "<tool_call>", "</tool_call>")):
                think_tag_leaks += 1
            if any(tag in c_txt for tag in ("<think>", "</think>")):
                think_tag_leaks += 1
            if r_txt.strip() and c_txt.strip() and r_txt.strip() == c_txt.strip():
                think_equals_text += 1
            tcs = m.get("tool_calls") or []
            tc_str = json.dumps(tcs, ensure_ascii=False) if tcs else ""
            if rec.get("split") == "train" and rec.get("family") != "general_distill":
                reasoning_tok_counts.append(_approx_tokens(r_txt))
                total_asst_tok_counts.append(_approx_tokens(r_txt) + _approx_tokens(c_txt) + _approx_tokens(tc_str))
            for tc in tcs:
                fn = tc.get("function") or {}
                args = fn.get("arguments") or {}
                cmd = args.get("command") if isinstance(args, dict) else ""
                cmd_sig = json.dumps({"name": fn.get("name"), "args": args}, sort_keys=True)
                if prev_cmd == cmd_sig:
                    identical_retry_hits += 1
                prev_cmd = cmd_sig
                is_intentional_err = is_error_fix and not first_call_seen
                first_call_seen = True
                if isinstance(cmd, str) and not is_intentional_err:
                    for snip in _extract_python_snippets_from_bash(cmd):
                        try:
                            ast.parse(snip)
                        except SyntaxError as exc:
                            ast_errors.append(f"{rec['id']}: {exc.msg}")
                            continue
                        undefs = find_undefined_names(snip)
                        if undefs:
                            undef_errors.append(f"{rec['id']}: {undefs}")

    def _stats(vals: list[int]) -> dict[str, float | int]:
        if not vals:
            return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0, "p10": 0, "p90": 0, "max": 0}
        sv = sorted(vals)
        n = len(sv)
        return {
            "count": n,
            "mean": round(sum(sv) / n, 1),
            "median": round(float(statistics.median(sv)), 1),
            "min": sv[0],
            "p10": sv[max(0, int(0.10 * (n - 1)))],
            "p90": sv[min(n - 1, int(0.90 * (n - 1)))],
            "max": sv[-1],
        }

    assert personal_hits == 0, f"Found {personal_hits} rows with /Users/<name> paths"
    assert think_tag_leaks == 0, f"Found {think_tag_leaks} think/tool_call tag leaks"
    assert think_equals_text == 0, f"Found {think_equals_text} THINK == TEXT echoed turns"
    assert identical_retry_hits == 0, f"Found {identical_retry_hits} byte-identical repeated tool calls"
    assert not ast_errors, f"AST syntax errors: {ast_errors[:5]}"
    assert not undef_errors, f"Undefined-name errors: {undef_errors[:5]}"
    return {
        "personal_path_hits": personal_hits,
        "think_tag_leaks": think_tag_leaks,
        "think_equals_text_count": think_equals_text,
        "identical_retry_count": identical_retry_hits,
        "ast_syntax_errors": len(ast_errors),
        "undefined_name_errors": len(undef_errors),
        "train_reasoning_tokens_per_turn": _stats(reasoning_tok_counts),
        "train_total_assistant_tokens_per_turn": _stats(total_asst_tok_counts),
    }


def validate_split(train: list[dict[str, Any]], val: list[dict[str, Any]], trained_families: list[str]) -> dict[str, Any]:
    train_prompts = [r["prompt"] for r in train]
    val_prompts = [r["prompt"] for r in val]
    train_sigs = [_assistant_signature(r) for r in train]
    val_sigs = [_assistant_signature(r) for r in val]
    assert len(train_prompts) == len(set(train_prompts)), "duplicate train prompts"
    assert len(val_prompts) == len(set(val_prompts)), "duplicate val prompts"
    assert not (set(train_prompts) & set(val_prompts)), "train/val prompt overlap"
    overlap_sigs = set(train_sigs) & set(val_sigs)
    if overlap_sigs:
        ex = []
        for sig in list(overlap_sigs)[:5]:
            tr = [r["id"] for r in train if _assistant_signature(r) == sig]
            va = [r["id"] for r in val if _assistant_signature(r) == sig]
            ex.append((tr[:2], va[:2]))
        raise AssertionError(f"train/val assistant overlap count={len(overlap_sigs)} examples={ex}")
    per_family = Counter(r["family"] for r in train if not r["id"].endswith("-errorfix") and r.get("source") != "distilled_base_m5")
    for fam in trained_families:
        assert per_family[fam] >= 5, f"{fam} has only {per_family[fam]} train variants"
    train_fams = {r["family"] for r in train}
    held_out = {r["family"] for r in val if r["family"] not in train_fams}
    assert held_out == HELD_OUT_FAMILIES, f"held-out mismatch: {held_out}"
    val_trained = {r["family"] for r in val if r["family"] in train_fams}
    assert val_trained == set(trained_families), "missing val variants for trained families"
    audit = audit_dataset(train, val, trained_families)
    return {
        "train_rows": len(train),
        "val_rows": len(val),
        "distinct_train_prompts": len(set(train_prompts)),
        "distinct_train_assistant_sets": len(set(train_sigs)),
        "distinct_val_prompts": len(set(val_prompts)),
        "per_family_train_variants": dict(sorted(per_family.items())),
        "held_out_families": sorted(HELD_OUT_FAMILIES),
        "train_val_prompt_overlap": 0,
        "train_val_assistant_overlap": 0,
        **audit,
    }


def _load_system_and_tools(capture_path: Path) -> tuple[str, list[Any]]:
    if capture_path.is_file():
        cap = json.loads(capture_path.read_text(encoding="utf-8"))
        system_prompt = cap["messages"][0]["content"]
        tools = cap["tools"]
    else:
        repo_data = Path(__file__).resolve().parent / "data"
        fallback = next(
            (p for p in (repo_data / "train_mac_admin_sft.jsonl", repo_data / "train_sft.jsonl") if p.is_file()),
            None,
        )
        if fallback is None:
            raise FileNotFoundError(f"Capture file missing at {capture_path} and no fallback JSONL in {repo_data}")
        first_row = json.loads(fallback.read_text(encoding="utf-8").splitlines()[0])
        system_prompt = first_row["messages"][0]["content"]
        tools = first_row["tools"]
    system_prompt = re.sub(r"<cwd>.*?</cwd>", "<cwd>\n/workspace/project\n</cwd>", system_prompt, flags=re.S)
    system_prompt = _sanitize(system_prompt)
    return system_prompt, tools


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "data"))
    ap.add_argument("--train-variants", type=int, default=5)
    ap.add_argument("--val-variants", type=int, default=2)
    ap.add_argument("--held-out-val-variants", type=int, default=3)
    ap.add_argument("--include-general", action="store_true")
    ap.add_argument("--capture", default=str(CAPTURE))
    ap.add_argument("--distill-traces", default="", help="Optional dir of passing Base M5 traces (seed < 300, trained families only)")
    args = ap.parse_args()

    system_prompt, tools = _load_system_and_tools(Path(args.capture))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trained_families = [f for f in BUILDERS if f not in HELD_OUT_FAMILIES]
    held_out = [f for f in BUILDERS if f in HELD_OUT_FAMILIES]

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    error_count = 0
    for fam in trained_families:
        for i in range(args.train_variants):
            seed = 100 + i
            train.append(build_row(fam, seed, system_prompt, tools, split="train"))
    # Realistic error-diagnosis-and-fix row for every trained family (never retries identical failing cmd)
    for fam in trained_families:
        train.append(build_row(fam, 150, system_prompt, tools, split="train", error_fix=True))
        error_count += 1
    distilled_rows: list[dict[str, Any]] = []
    if args.distill_traces:
        distilled_rows = load_distilled_base_traces(
            Path(args.distill_traces).expanduser().resolve(),
            trained_families,
            system_prompt,
            tools,
        )
        existing_prompts = {r["prompt"] for r in train}
        distilled_rows = [r for r in distilled_rows if r["prompt"] not in existing_prompts]
        train.extend(distilled_rows)
    for fam in trained_families:
        for i in range(args.val_variants):
            val.append(build_row(fam, 300 + i, system_prompt, tools, split="val"))
    for fam in held_out:
        for i in range(args.held_out_val_variants):
            val.append(build_row(fam, 400 + i, system_prompt, tools, split="val"))

    report = validate_split(train, val, trained_families)
    report["error_fix_rows"] = error_count
    report["distilled_base_rows"] = len(distilled_rows)
    (out_dir / "train_mac_admin_sft.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train), encoding="utf-8"
    )
    (out_dir / "val_mac_admin_sft.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val), encoding="utf-8"
    )
    msg = f"wrote {len(train)} train ({error_count} error-fix, {len(distilled_rows)} distilled-base) and {len(val)} val mac-admin rows to {out_dir}"
    if args.include_general:
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from scripts.pruning.distill_data import build_general_distillation_corpus

        general = build_general_distillation_corpus()
        mixed = list(train) + general
        report["general_rows_in_mixed"] = len(general)
        report["mixed_train_rows"] = len(mixed)
        (out_dir / "train_mac_admin_mixed_sft.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mixed), encoding="utf-8"
        )
        msg += f" + mixed {len(mixed)} rows -> train_mac_admin_mixed_sft.jsonl"
    (out_dir / "mac_admin_data_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(msg)
    print(json.dumps({k: v for k, v in report.items() if k != "per_family_train_variants"}, indent=2))


if __name__ == "__main__":
    main()
