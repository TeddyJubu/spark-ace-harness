#!/usr/bin/env python3
"""Generate diverse synthetic MacBook file-management / file-system / admin SFT trajectories.

Every variant has its own prompt wording, folder/file names, contents, thresholds, dates and
output names, so commands and real tool outputs differ. Four whole families are held out for
validation; trained families also get unseen validation variants. Real bash outputs are captured
locally; no real user files are touched (system-info family uses read-only macOS commands).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import plistlib
import random
import re
import shutil
import string
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable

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
    text = re.sub(r"/Users/[^/\s\"']+", "/home/user", text)
    text = re.sub(r"/private/var/folders/[^\s\"']+", "/tmp/workspace", text)
    text = re.sub(r"/tmp/real-mac-sft-[^/\s\"']+", "/tmp/workspace", text)
    user = os.environ.get("USER", "")
    if user and len(user) > 2:
        text = text.replace(user, "user")
    text = text.replace("teddyburtonburger", "user")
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
        f"Sort the files in inputs/{src} by type: copy them into output/{out}/documents, images, archives, code, media, or other, and write output/{manifest} mapping each source path to its destination.",
        f"Organize inputs/{src} into type folders under output/{out}/ (documents, images, archives, code, media, other) by copying files and save the old-to-new map as output/{manifest}.",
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
        f"Find duplicate files in inputs/{src} by content hash. Write output/{out} as a sorted list of groups of identical files (SHA-256).",
        f"Scan inputs/{src} for files with the same contents and save sorted duplicate groups as JSON in output/{out}.",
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
        f"Report every file under inputs/{src} that is at least {limit:,} bytes. Write output/{out} with a heading and bullets '- path: N bytes' sorted by size descending.",
        f"List files in inputs/{src} of size >= {limit} bytes in output/{out} as Markdown bullets sorted largest first.",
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
        f"List files under inputs/{src} modified on or after {cutoff} (UTC) and write a sorted JSON array of paths to output/{out}.",
        f"Find files in inputs/{src} with mtime >= {cutoff} and save their sorted paths as JSON in output/{out}.",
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
        f"Copy every IMG_*.JPG from inputs/{src} into output/{out} in sorted order as {prefix}_001.jpg, {prefix}_002.jpg, ... and write output/{map_name} mapping each source path to its destination.",
        f"Rename the IMG_*.JPG files from inputs/{src} sequentially as {prefix}_001.jpg... under output/{out} (sorted) and save the old-to-new map to output/{map_name}.",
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
        f"Create output/{out} mapping every folder under inputs/{src} (including inputs/{src}) to its recursive file_count and total_bytes.",
        f"Walk inputs/{src} and write output/{out} with each directory path mapped to {{'file_count': N, 'total_bytes': N}}.",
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
        f"Write output/{out} with the total recursive byte size of each immediate subfolder of inputs/{src}, sorted largest first as '- path: N bytes' under a heading.",
        f"Measure each direct subfolder of inputs/{src} recursively and list them largest-first in output/{out} as Markdown bullets.",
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
        f"Search all files under inputs/{src} for lines containing {keyword}. Write output/{out} as a list of {{'file','line','text'}} objects.",
        f"Find every line with {keyword} under inputs/{src} and save structured JSON matches to output/{out}.",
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
        f"Copy files under inputs/{src} modified before {cutoff} (UTC) into output/{out_dir}/ (flat by filename) and write output/{manifest} with 'archived' (sorted source paths) and 'count'.",
        f"Archive old files from inputs/{src} older than {cutoff}: copy them to output/{out_dir}/ and save a JSON manifest to output/{manifest}.",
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
        f"Copy inputs/{src} to output/{out}, remove all empty directories inside output/{out} recursively, and write output/{report} as a sorted list of removed relative folder paths.",
        f"Make a cleaned copy of inputs/{src} at output/{out} with every empty folder pruned; record removed relative directories in output/{report}.",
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
        f"Create output/{zip_name} containing all files from inputs/{src} (relative paths inside the archive) and write output/{sums} mapping each relative path to its SHA-256 hex digest.",
        f"Zip inputs/{src} into output/{zip_name} and save a SHA-256 checksum map as output/{sums}.",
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
        f"Audit permissions of files in inputs/{src}: write output/{out} as a list of {{'path','mode','executable','world_writable'}} with mode as an octal string like '0o755'.",
        f"Report executable and world-writable flags for every file in inputs/{src} as JSON in output/{out}.",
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
        f"Find all hidden dotfiles (names starting with '.') under inputs/{src} and write output/{out} as a sorted list of their paths.",
        f"List hidden files beginning with a dot under inputs/{src} as sorted JSON paths in output/{out}.",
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
        f"Clean inputs/{name}: drop rows whose lowercased email was already seen (keep first), normalize email to lowercase, sort by email, and write output/{out_csv} plus output/{summary_name} with input_rows and output_rows.",
        f"Deduplicate inputs/{name} by lowercased email keeping first occurrence, sort by email, and save output/{out_csv} and row-count JSON output/{summary_name}.",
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
        f"Merge inputs/{src}/*.json in sorted filename order (later files override earlier keys). Write output/{merged_name} and output/{conflicts_name} (for each conflicting key, a list of {{'file','value'}} entries from files after the first).",
        f"Combine the JSON files in inputs/{src} (sorted, later wins) into output/{merged_name}, and record conflicting overrides in output/{conflicts_name}.",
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
        f"Create a read-only macOS system summary in output/{out} with sections for " + ", ".join(sections) + ". Use sw_vers, uname -m, sysctl -n hw.memsize, and df -h / as appropriate. Do not modify system settings.",
        f"Write output/{out} containing a short Mac system report covering {', '.join(sections)} using safe read-only commands.",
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
        f"Parse every *.plist in inputs/{src} and write output/{out} as a sorted list of {{'file','label','program'}} objects (program from ProgramArguments).",
        f"Summarize the LaunchAgent plists in inputs/{src} as JSON in output/{out} with file, label and program keys.",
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
        f"Rotate inputs/{src}/{logname}: keep the last {keep_n} lines in output/{out}, put earlier lines in output/{rotated}, and write output/{report} with total_lines, kept, rotated.",
        f"Split inputs/{src}/{logname} so the newest {keep_n} lines go to output/{out} and older lines to output/{rotated}; save counts as JSON in output/{report}.",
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
        f"Find all broken symbolic links under inputs/{src} and write a sorted JSON list of their paths to output/{out}.",
        f"Audit symlinks under inputs/{src} and save every dangling/broken link path as sorted JSON in output/{out}.",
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
        f"Copy files from inputs/{src} into output/{out}/YYYY-MM/ based on each file's modification month, and write output/{index} mapping each month to its sorted filenames.",
        f"Group the files in inputs/{src} by modification month under output/{out}/YYYY-MM/ and save a month-to-filenames JSON index at output/{index}.",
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
    with tempfile.TemporaryDirectory(prefix="real-mac-sft-") as td:
        ws = Path(td) / "ws"
        (ws / "inputs").mkdir(parents=True)
        (ws / "output").mkdir(parents=True)
        task = BUILDERS[family](ws, rng)
        task_id = "MAC-" + _tok(rng, 6)
        prompt = f"Task ID: {task_id}\n" + task["prompt"]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        call_no = 0
        if error_fix:
            if not task.get("error_first"):
                raise ValueError(f"{family} has no error_first")
            call_no += 1
            first = _run_bash(task["error_first"], ws)
            if first["returncode"] == 0:
                raise RuntimeError(f"error_first unexpectedly succeeded for {family} seed={seed}")
            messages.append(_assistant("Let me inspect the inputs with bash first.", [_call(f"call_{call_no}", task["error_first"])]))
            messages.append(_tool(f"call_{call_no}", first["content"]))
        for idx, (reasoning, cmd) in enumerate(task["steps"]):
            if error_fix and idx == 0:
                reasoning = "That path failed. I will use the correct path and continue. " + reasoning
            call_no += 1
            res = _run_bash(cmd, ws)
            if res["returncode"] != 0:
                raise RuntimeError(f"{family} seed={seed} command failed: {res['content'][-500:]}")
            messages.append(_assistant(reasoning, [_call(f"call_{call_no}", cmd)]))
            messages.append(_tool(f"call_{call_no}", res["content"]))
        call_no += 1
        verify = _run_bash("find output -type f | sort", ws)
        messages.append(_assistant("Let me verify the output files exist.", [_call(f"call_{call_no}", "find output -type f | sort")]))
        messages.append(_tool(f"call_{call_no}", verify["content"]))
        missing = [o for o in task["outputs"] if not (ws / o).is_file()]
        if missing:
            raise RuntimeError(f"{family} seed={seed} missing outputs: {missing}")
        final_text = _sanitize(task["summary"](ws))
        messages.append(_assistant(final_text, content=final_text))
    rid = f"mac-{family}-{seed}" + ("-errorfix" if error_fix else "")
    return {"id": rid, "family": family, "split": split, "tools": tools, "messages": messages, "prompt": prompt}


def _assistant_signature(rec: dict[str, Any]) -> str:
    parts = []
    for m in rec["messages"]:
        if m.get("role") == "assistant":
            parts.append(json.dumps({"content": m.get("content") or "", "tool_calls": m.get("tool_calls") or [], "reasoning": m.get("reasoning_content") or ""}, sort_keys=True, ensure_ascii=False))
    return "\n".join(parts)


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
    per_family = Counter(r["family"] for r in train if not r["id"].endswith("-errorfix"))
    for fam in trained_families:
        assert per_family[fam] >= 5, f"{fam} has only {per_family[fam]} train variants"
    train_fams = {r["family"] for r in train}
    held_out = {r["family"] for r in val if r["family"] not in train_fams}
    assert held_out == HELD_OUT_FAMILIES, f"held-out mismatch: {held_out}"
    val_trained = {r["family"] for r in val if r["family"] in train_fams}
    assert val_trained == set(trained_families), "missing val variants for trained families"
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
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(PILOT_ROOT / "pilot" / "expert"))
    ap.add_argument("--train-variants", type=int, default=5)
    ap.add_argument("--val-variants", type=int, default=2)
    ap.add_argument("--held-out-val-variants", type=int, default=3)
    ap.add_argument("--include-general", action="store_true")
    ap.add_argument("--capture", default=str(CAPTURE))
    args = ap.parse_args()

    cap = json.loads(Path(args.capture).read_text(encoding="utf-8"))
    system_prompt = cap["messages"][0]["content"]
    system_prompt = re.sub(r"<cwd>.*?</cwd>", "<cwd>\n/workspace/project\n</cwd>", system_prompt, flags=re.S)
    tools = cap["tools"]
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
    # Error-fix rows for families known to support it (see make_* error_first)
    error_families = ["organize_downloads", "find_duplicates", "search_content", "csv_cleanup"]
    for fam in error_families:
        train.append(build_row(fam, 150, system_prompt, tools, split="train", error_fix=True))
        error_count += 1
    for fam in trained_families:
        for i in range(args.val_variants):
            val.append(build_row(fam, 300 + i, system_prompt, tools, split="val"))
    for fam in held_out:
        for i in range(args.held_out_val_variants):
            val.append(build_row(fam, 400 + i, system_prompt, tools, split="val"))

    report = validate_split(train, val, trained_families)
    report["error_fix_rows"] = error_count
    (out_dir / "train_mac_admin_sft.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train), encoding="utf-8"
    )
    (out_dir / "val_mac_admin_sft.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val), encoding="utf-8"
    )
    (out_dir / "mac_admin_data_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    msg = f"wrote {len(train)} train ({error_count} error-fix) and {len(val)} val mac-admin rows to {out_dir}"
    if args.include_general:
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from scripts.pruning.distill_data import build_general_distillation_corpus

        general = build_general_distillation_corpus()
        mixed = list(train) + general
        (out_dir / "train_mac_admin_mixed_sft.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mixed), encoding="utf-8"
        )
        msg += f" + mixed {len(mixed)} rows -> train_mac_admin_mixed_sft.jsonl"
    print(msg)
    print(json.dumps({k: v for k, v in report.items() if k != "per_family_train_variants"}, indent=2))


if __name__ == "__main__":
    main()
