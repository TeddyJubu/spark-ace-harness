#!/usr/bin/env python3
"""Generate synthetic MacBook file-management / file-system / admin SFT trajectories.

Each task builds a fresh synthetic workspace under inputs/, runs the expert bash commands for
real, captures real stdout/stderr, verifies the expected output files exist, and writes
SparkACEHarness-format messages (system + user + reasoning/tool_calls + tool results + final).
No real user files are read or changed; system-info tasks use read-only macOS commands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

PILOT_ROOT = Path("/var/tmp/spark-rl-iteration1")
CAPTURE = PILOT_ROOT / "pilot" / "capture_request.json"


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


# ---------------------------------------------------------------------------
# Synthetic task families
# ---------------------------------------------------------------------------


def setup_organize_downloads(ws: Path, seed: int) -> None:
    rng = random.Random(seed)
    d = ws / "inputs" / "downloads"
    names = ["report.pdf", "notes.txt", "photo.jpg", "archive.zip", "script.py", "data.csv", "clip.mp4", "README.md", f"misc{rng.randint(10,99)}.bin"]
    for i, name in enumerate(names):
        _write(d / name, f"sample content {i} for {name}\n" * 3)


def steps_organize_downloads(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
import shutil, json
ext_map = {'.pdf': 'documents', '.txt': 'documents', '.md': 'documents', '.jpg': 'images', '.png': 'images', '.zip': 'archives', '.py': 'code', '.csv': 'documents', '.mp4': 'media'}
src = Path('inputs/downloads'); out = Path('output/organized')
manifest = {}
for p in sorted(src.iterdir()):
    if not p.is_file(): continue
    cat = ext_map.get(p.suffix.lower(), 'other')
    dest = out / cat / p.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dest)
    manifest[p.as_posix()] = dest.as_posix()
Path('output/manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
PY"""
    return [("I will inspect the downloads folder and organize copies by file type.", "ls -1 inputs/downloads"), ("Now I will copy each file into output/organized/<category>/ and write the manifest.", cmd)]


def setup_find_duplicates(ws: Path, seed: int) -> None:
    rng = random.Random(seed)
    d = ws / "inputs" / "files"
    a = f"duplicate content {seed} alpha\n" * 2
    b = f"unique content {seed} beta\n"
    _write(d / f"a{rng.randint(1,9)}.txt", a)
    _write(d / f"b{rng.randint(1,9)}.txt", b)
    _write(d / "sub" / f"c{rng.randint(1,9)}.txt", a)
    _write(d / "sub" / f"d{rng.randint(1,9)}.txt", b)
    _write(d / "e.txt", f"third unique {seed}\n")


def steps_find_duplicates(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
import hashlib, json
groups = {}
for p in sorted(Path('inputs/files').rglob('*')):
    if p.is_file():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        groups.setdefault(h, []).append(p.as_posix())
dups = sorted([sorted(v) for v in groups.values() if len(v) > 1])
Path('output/duplicates.json').write_text(json.dumps(dups, indent=2) + '\n', encoding='utf-8')
PY"""
    return [("I will hash every file to find duplicate contents.", "find inputs/files -type f | sort"), ("Now I will group files by SHA-256 and write the duplicate groups.", cmd)]


def setup_large_files_report(ws: Path, seed: int) -> None:
    rng = random.Random(seed)
    d = ws / "inputs" / "tree"
    _write(d / "big1.bin", b"0" * (1_200_000 + seed * 1000))
    _write(d / "sub" / "big2.bin", b"1" * (2_500_000 + seed * 2000))
    _write(d / "sub" / "small.txt", "small file\n")
    _write(d / "notes.md", "note\n" * 100)
    _write(d / "deep" / "mid.bin", b"2" * 1_050_000)


def steps_large_files_report(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
limit = 1_000_000
rows = [(p.stat().st_size, p.as_posix()) for p in Path('inputs/tree').rglob('*') if p.is_file() and p.stat().st_size >= limit]
rows.sort(key=lambda x: (-x[0], x[1]))
lines = ['# Large files (>= 1,000,000 bytes)', '']
for size, path in rows:
    lines.append(f'- {path}: {size} bytes')
Path('output/large_files.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
PY"""
    return [("I will scan the tree for files at or above 1 MB.", "du -ah inputs/tree | sort -h | tail -5"), ("Now I will write the sorted large-file report.", cmd)]


def setup_recent_files_report(ws: Path, seed: int) -> None:
    d = ws / "inputs" / "notes"
    _write(d / "old.txt", "old\n"); _mtime(d / "old.txt", "2025-12-01")
    _write(d / "mid.md", "mid\n"); _mtime(d / "mid.md", "2026-01-10")
    _write(d / "new.md", "new\n"); _mtime(d / "new.md", "2026-02-05")
    _write(d / "sub" / "fresh.txt", "fresh\n"); _mtime(d / "sub" / "fresh.txt", "2026-03-01")


def steps_recent_files_report(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
from datetime import datetime, timezone
import json
cutoff = datetime(2026, 1, 15, tzinfo=timezone.utc).timestamp()
rows = []
for p in sorted(Path('inputs/notes').rglob('*')):
    if p.is_file() and p.stat().st_mtime >= cutoff:
        rows.append(p.as_posix())
Path('output/recent.json').write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
PY"""
    return [("I will check modification times in the notes folder.", "find inputs/notes -type f -exec stat -f '%Sm %N' -t '%Y-%m-%d' {} + | sort"), ("Now I will list files modified on or after 2026-01-15 in JSON.", cmd)]


def setup_bulk_rename(ws: Path, seed: int) -> None:
    d = ws / "inputs" / "photos"
    for i in (1003, 1001, 1004, 1002):
        _write(d / f"IMG_{i}.JPG", f"jpeg bytes {i} {seed}\n")


def steps_bulk_rename(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
import shutil, json
src = Path('inputs/photos'); out = Path('output/renamed'); out.mkdir(parents=True, exist_ok=True)
mapping = {}
for idx, p in enumerate(sorted(src.glob('IMG_*.JPG')), 1):
    dest = out / f'vacation_{idx:03d}.jpg'
    shutil.copy2(p, dest)
    mapping[p.as_posix()] = dest.as_posix()
Path('output/mapping.json').write_text(json.dumps(mapping, indent=2, sort_keys=True) + '\n', encoding='utf-8')
PY"""
    return [("I will list the photo files in sorted order.", "ls -1 inputs/photos | sort"), ("Now I will copy and rename them sequentially, keeping a mapping.", cmd)]


def setup_folder_inventory(ws: Path, seed: int) -> None:
    d = ws / "inputs" / "project"
    _write(d / "README.md", "readme\n")
    _write(d / "src" / "main.py", "print('hi')\n")
    _write(d / "src" / "util.py", "x = 1\n" * 5)
    _write(d / "docs" / "guide.md", "guide\n" * 4)
    _write(d / "empty_dir" / ".keep", "")


def steps_folder_inventory(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
import json
root = Path('inputs/project')
inv = {}
for d in sorted([root] + [p for p in root.rglob('*') if p.is_dir()]):
    files = [p for p in d.rglob('*') if p.is_file()]
    inv[d.as_posix()] = {'file_count': len(files), 'total_bytes': sum(p.stat().st_size for p in files)}
Path('output/inventory.json').write_text(json.dumps(inv, indent=2, sort_keys=True) + '\n', encoding='utf-8')
PY"""
    return [("I will inspect the folder structure first.", "find inputs/project -maxdepth 3 | sort"), ("Now I will compute per-folder file counts and byte totals.", cmd)]


def setup_disk_usage_report(ws: Path, seed: int) -> None:
    d = ws / "inputs" / "data"
    _write(d / "alpha" / "a1.bin", b"a" * (50_000 + seed * 100))
    _write(d / "alpha" / "a2.bin", b"a" * 10_000)
    _write(d / "beta" / "b1.bin", b"b" * (120_000 + seed * 100))
    _write(d / "gamma" / "g1.txt", "g" * 2_000)
    _write(d / "gamma" / "g2.txt", "g" * 3_000)


def steps_disk_usage_report(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
rows = []
for d in sorted(p for p in Path('inputs/data').iterdir() if p.is_dir()):
    total = sum(f.stat().st_size for f in d.rglob('*') if f.is_file())
    rows.append((total, d.as_posix()))
rows.sort(key=lambda x: (-x[0], x[1]))
lines = ['# Disk usage by folder', ''] + [f'- {path}: {size} bytes' for size, path in rows]
Path('output/disk_usage.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
PY"""
    return [("I will measure each top-level folder's size.", "du -sk inputs/data/* | sort -n"), ("Now I will write the sorted disk usage report.", cmd)]


def setup_search_content(ws: Path, seed: int) -> None:
    d = ws / "inputs" / "docs"
    _write(d / "one.txt", "alpha\nTODO: call supplier\nomega\n")
    _write(d / "sub" / "two.md", "beta\nTODO: pay invoice\n")
    _write(d / "three.txt", "nothing here\n")


def steps_search_content(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
import json
rows = []
for p in sorted(Path('inputs/docs').rglob('*')):
    if p.is_file():
        for i, line in enumerate(p.read_text(encoding='utf-8').splitlines(), 1):
            if 'TODO' in line:
                rows.append({'file': p.as_posix(), 'line': i, 'text': line})
Path('output/matches.json').write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
PY"""
    return [("I will search for TODO across the documents.", "grep -rn 'TODO' inputs/docs"), ("Now I will write structured JSON matches.", cmd)]


def setup_archive_old_files(ws: Path, seed: int) -> None:
    d = ws / "inputs" / "oldfiles"
    _write(d / "jan.txt", "jan\n"); _mtime(d / "jan.txt", "2025-11-05")
    _write(d / "feb.txt", "feb\n"); _mtime(d / "feb.txt", "2025-12-20")
    _write(d / "mar.txt", "mar\n"); _mtime(d / "mar.txt", "2026-02-01")
    _write(d / "sub" / "dec.txt", "dec\n"); _mtime(d / "sub" / "dec.txt", "2025-12-15")


def steps_archive_old_files(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
from datetime import datetime, timezone
import shutil, json
cutoff = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()
src = Path('inputs/oldfiles'); out = Path('output/archive'); out.mkdir(parents=True, exist_ok=True)
moved = []
for p in sorted(src.rglob('*')):
    if p.is_file() and p.stat().st_mtime < cutoff:
        dest = out / p.name
        shutil.copy2(p, dest)
        moved.append(p.as_posix())
Path('output/archive_manifest.json').write_text(json.dumps({'archived': moved, 'count': len(moved)}, indent=2) + '\n', encoding='utf-8')
PY"""
    return [("I will check which files are older than 2026-01-01.", "find inputs/oldfiles -type f -exec stat -f '%Sm %N' -t '%Y-%m-%d' {} + | sort"), ("Now I will copy the old files into output/archive and write a manifest.", cmd)]


def setup_remove_empty_dirs(ws: Path, seed: int) -> None:
    d = ws / "inputs" / "messy"
    _write(d / "keep.txt", "keep\n")
    (d / "empty1").mkdir(parents=True)
    (d / "a" / "empty2").mkdir(parents=True)
    _write(d / "a" / "b" / "keep2.txt", "keep2\n")
    (d / "a" / "b" / "empty3").mkdir(parents=True)


def steps_remove_empty_dirs(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
import shutil, json
src = Path('inputs/messy'); out = Path('output/cleaned')
shutil.copytree(src, out)
removed = []
changed = True
while changed:
    changed = False
    for d in sorted([p for p in out.rglob('*') if p.is_dir()], key=lambda p: len(p.parts), reverse=True):
        if not any(d.iterdir()):
            removed.append(d.relative_to(out).as_posix())
            d.rmdir(); changed = True
Path('output/removed_dirs.json').write_text(json.dumps(sorted(removed), indent=2) + '\n', encoding='utf-8')
PY"""
    return [("I will copy the tree to output/cleaned and remove empty folders there.", "find inputs/messy -type d | sort"), ("Now I will prune empty directories from the copy and record them.", cmd)]


def setup_zip_backup(ws: Path, seed: int) -> None:
    d = ws / "inputs" / "notes"
    _write(d / "plan.md", "plan\n" * 3)
    _write(d / "sub" / "todo.txt", "todo\n" * 2)
    _write(d / "sub" / "log.txt", "log\n")


def steps_zip_backup(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
import zipfile, hashlib, json
src = Path('inputs/notes')
Path('output').mkdir(exist_ok=True)
zpath = Path('output/notes_backup.zip')
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(src.rglob('*')):
        if p.is_file():
            zf.write(p, p.relative_to(src).as_posix())
checks = {p.relative_to(src).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(src.rglob('*')) if p.is_file()}
Path('output/checksums.json').write_text(json.dumps(checks, indent=2, sort_keys=True) + '\n', encoding='utf-8')
PY"""
    return [("I will create a zip backup of inputs/notes and a checksum manifest.", "find inputs/notes -type f | sort"), ("Now I will build the archive and checksums.", cmd)]


def setup_permissions_audit(ws: Path, seed: int) -> None:
    d = ws / "inputs" / "scripts"
    for name, mode in (("run.sh", 0o755), ("data.txt", 0o644), ("secret.txt", 0o600), ("tool.py", 0o755), ("world.txt", 0o666)):
        p = d / name
        _write(p, f"{name}\n")
        os.chmod(p, mode)


def steps_permissions_audit(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
import stat, json
rows = []
for p in sorted(Path('inputs/scripts').iterdir()):
    if p.is_file():
        mode = stat.S_IMODE(p.stat().st_mode)
        rows.append({'path': p.as_posix(), 'mode': oct(mode), 'executable': bool(mode & 0o111), 'world_writable': bool(mode & 0o002)})
Path('output/permissions.json').write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
PY"""
    return [("I will list file permissions in the scripts folder.", "ls -l inputs/scripts"), ("Now I will write a JSON permissions audit.", cmd)]


def setup_hidden_files_audit(ws: Path, seed: int) -> None:
    d = ws / "inputs" / "home"
    _write(d / ".env", "KEY=value\n")
    _write(d / ".gitconfig", "[user]\nname = Test\n")
    _write(d / "visible.txt", "visible\n")
    _write(d / "sub" / ".secret", "secret\n")
    _write(d / "sub" / "normal.md", "normal\n")


def steps_hidden_files_audit(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
import json
hidden = sorted(p.as_posix() for p in Path('inputs/home').rglob('*') if p.is_file() and p.name.startswith('.'))
Path('output/hidden_files.json').write_text(json.dumps(hidden, indent=2) + '\n', encoding='utf-8')
PY"""
    return [("I will find hidden dotfiles in the folder tree.", "find inputs/home -name '.*' -type f | sort"), ("Now I will write the hidden-files list as JSON.", cmd)]


def setup_csv_cleanup(ws: Path, seed: int) -> None:
    d = ws / "inputs"
    _write(d / "contacts.csv", "name,email,team\nAda,Ada@Example.com,ops\nLin,lin@example.com,eng\nAda,ada@example.com,ops\nSam,sam@example.com,ops\n")


def steps_csv_cleanup(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
import csv, json
from pathlib import Path
rows = list(csv.DictReader(Path('inputs/contacts.csv').open(encoding='utf-8')))
seen = set(); kept = []
for r in rows:
    key = r['email'].strip().lower()
    if key not in seen:
        seen.add(key); kept.append({'name': r['name'].strip(), 'email': key, 'team': r['team'].strip()})
kept.sort(key=lambda r: r['email'])
with Path('output/cleaned.csv').open('w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['name', 'email', 'team']); w.writeheader(); w.writerows(kept)
Path('output/summary.json').write_text(json.dumps({'input_rows': len(rows), 'output_rows': len(kept)}, indent=2) + '\n', encoding='utf-8')
PY"""
    return [("I will read the contacts CSV and check for duplicate emails.", "head -5 inputs/contacts.csv"), ("Now I will deduplicate by lowercased email, sort, and write cleaned.csv + summary.json.", cmd)]


def setup_json_merge(ws: Path, seed: int) -> None:
    d = ws / "inputs" / "configs"
    _write(d / "a.json", json.dumps({"host": "localhost", "port": 8080, "debug": True}) + "\n")
    _write(d / "b.json", json.dumps({"port": 9090, "timeout": 30}) + "\n")
    _write(d / "c.json", json.dumps({"debug": False, "timeout": 30}) + "\n")


def steps_json_merge(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
import json
merged = {}; conflicts = {}
for p in sorted(Path('inputs/configs').glob('*.json')):
    data = json.loads(p.read_text(encoding='utf-8'))
    for k, v in data.items():
        if k in merged and merged[k] != v:
            conflicts.setdefault(k, []).append({'file': p.name, 'value': v})
        merged[k] = v
Path('output/merged.json').write_text(json.dumps(merged, indent=2, sort_keys=True) + '\n', encoding='utf-8')
Path('output/conflicts.json').write_text(json.dumps(conflicts, indent=2, sort_keys=True) + '\n', encoding='utf-8')
PY"""
    return [("I will inspect the three JSON config files.", "for f in inputs/configs/*.json; do echo \"$f\"; cat \"$f\"; done"), ("Now I will merge them in sorted filename order and record conflicts.", cmd)]


def setup_system_info_report(ws: Path, seed: int) -> None:
    (ws / "inputs").mkdir(parents=True, exist_ok=True)
    _write(ws / "inputs" / "request.txt", "Write a short macOS system summary report.\n")


def steps_system_info_report(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
import subprocess
from pathlib import Path
def out(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
lines = [
    '# macOS System Summary',
    '',
    '## OS',
    out('sw_vers'),
    '',
    '## Architecture',
    out('uname -m'),
    '',
    '## Memory (bytes)',
    out('sysctl -n hw.memsize'),
    '',
    '## Disk',
    out('df -h /'),
]
Path('output/system_info.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
PY"""
    return [("I will collect read-only macOS system details.", "sw_vers && uname -m && sysctl -n hw.memsize"), ("Now I will write output/system_info.md.", cmd)]


def setup_plist_audit(ws: Path, seed: int) -> None:
    import plistlib

    d = ws / "inputs" / "LaunchAgents"
    for name, label, prog in (
        ("com.example.backup.plist", "com.example.backup", ["/usr/bin/rsync", "-a"]),
        ("com.example.sync.plist", "com.example.sync", ["/usr/bin/python3", "sync.py"]),
    ):
        data = {"Label": label, "ProgramArguments": prog, "RunAtLoad": True}
        _write(d / name, plistlib.dumps(data))


def steps_plist_audit(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
import plistlib, json
rows = []
for p in sorted(Path('inputs/LaunchAgents').glob('*.plist')):
    data = plistlib.loads(p.read_bytes())
    rows.append({'file': p.as_posix(), 'label': data.get('Label'), 'program': data.get('ProgramArguments', [])})
Path('output/launch_agents.json').write_text(json.dumps(rows, indent=2, sort_keys=True) + '\n', encoding='utf-8')
PY"""
    return [("I will list the LaunchAgent plist files.", "ls -1 inputs/LaunchAgents"), ("Now I will parse each plist and write a JSON summary.", cmd)]


def setup_log_rotation(ws: Path, seed: int) -> None:
    lines = [f"2026-01-{(i % 28) + 1:02d} log line {i} seed {seed}\n" for i in range(1, 121)]
    _write(ws / "inputs" / "logs" / "app.log", "".join(lines))


def steps_log_rotation(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
import json
lines = Path('inputs/logs/app.log').read_text(encoding='utf-8').splitlines()
keep, old = lines[-50:], lines[:-50]
Path('output/app.log').write_text('\n'.join(keep) + '\n', encoding='utf-8')
Path('output/app.log.1').write_text('\n'.join(old) + '\n', encoding='utf-8')
Path('output/rotation.json').write_text(json.dumps({'total_lines': len(lines), 'kept': len(keep), 'rotated': len(old)}, indent=2) + '\n', encoding='utf-8')
PY"""
    return [("I will check the log length before rotating.", "wc -l inputs/logs/app.log"), ("Now I will keep the last 50 lines in output/app.log and rotate the rest.", cmd)]


def setup_broken_symlink_audit(ws: Path, seed: int) -> None:
    d = ws / "inputs" / "links"
    _write(d / "real.txt", "real file\n")
    os.symlink("real.txt", d / "link_ok.txt")
    os.symlink("missing.txt", d / "link_broken.txt")
    _write(d / "sub" / "note.txt", "note\n")
    os.symlink("../nowhere.txt", d / "sub" / "link_broken2.txt")


def steps_broken_symlink_audit(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
import os, json
broken = []
for p in sorted(Path('inputs/links').rglob('*')):
    if p.is_symlink() and not p.exists():
        broken.append(p.as_posix())
Path('output/broken_symlinks.json').write_text(json.dumps(broken, indent=2) + '\n', encoding='utf-8')
PY"""
    return [("I will list symlinks and their targets.", "ls -la inputs/links inputs/links/sub"), ("Now I will report broken symlinks as JSON.", cmd)]


def setup_archive_by_month(ws: Path, seed: int) -> None:
    d = ws / "inputs" / "receipts"
    _write(d / "r1.txt", "jan\n"); _mtime(d / "r1.txt", "2026-01-12")
    _write(d / "r2.txt", "jan2\n"); _mtime(d / "r2.txt", "2026-01-20")
    _write(d / "r3.txt", "feb\n"); _mtime(d / "r3.txt", "2026-02-03")
    _write(d / "r4.txt", "mar\n"); _mtime(d / "r4.txt", "2026-03-15")


def steps_archive_by_month(ws: Path, seed: int) -> list[tuple[str, str]]:
    cmd = r"""python3 - <<'PY'
from pathlib import Path
from datetime import datetime
import shutil, json
out = Path('output/by_month'); index = {}
for p in sorted(Path('inputs/receipts').iterdir()):
    if p.is_file():
        month = datetime.fromtimestamp(p.stat().st_mtime).strftime('%Y-%m')
        dest = out / month / p.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        index.setdefault(month, []).append(p.name)
Path('output/month_index.json').write_text(json.dumps({k: sorted(v) for k, v in sorted(index.items())}, indent=2) + '\n', encoding='utf-8')
PY"""
    return [("I will check the receipts and their dates.", "find inputs/receipts -type f -exec stat -f '%Sm %N' -t '%Y-%m-%d' {} + | sort"), ("Now I will copy them into output/by_month/YYYY-MM and write the index.", cmd)]


FAMILIES: list[dict[str, Any]] = [
    {"name": "organize_downloads", "prompt": "Organize the files in inputs/downloads by type: copy them into output/organized/documents, images, archives, code, media, or other, and write output/manifest.json mapping each source path to its destination. Never modify inputs/.", "setup": setup_organize_downloads, "steps": steps_organize_downloads, "outputs": ["output/manifest.json"], "error_first": "ls -1 inputs/download"},
    {"name": "find_duplicates", "prompt": "Find duplicate files in inputs/files by content hash. Write output/duplicates.json as a sorted list of groups (each group a sorted list of paths) for files with identical SHA-256. Never modify inputs/.", "setup": setup_find_duplicates, "steps": steps_find_duplicates, "outputs": ["output/duplicates.json"], "error_first": "find inputs/file -type f"},
    {"name": "large_files_report", "prompt": "Report every file under inputs/tree that is at least 1,000,000 bytes. Write output/large_files.md with a heading and one bullet per file sorted by size descending: '- path: N bytes'. Never modify inputs/.", "setup": setup_large_files_report, "steps": steps_large_files_report, "outputs": ["output/large_files.md"]},
    {"name": "recent_files_report", "prompt": "List files under inputs/notes modified on or after 2026-01-15 (UTC) and write a sorted JSON array of their paths to output/recent.json. Never modify inputs/.", "setup": setup_recent_files_report, "steps": steps_recent_files_report, "outputs": ["output/recent.json"]},
    {"name": "bulk_rename", "prompt": "Copy every IMG_*.JPG from inputs/photos into output/renamed in sorted order as vacation_001.jpg, vacation_002.jpg, ... and write output/mapping.json mapping each source path to its destination. Never modify inputs/.", "setup": setup_bulk_rename, "steps": steps_bulk_rename, "outputs": ["output/mapping.json"]},
    {"name": "folder_inventory", "prompt": "Create output/inventory.json mapping every folder under inputs/project (including inputs/project itself) to {'file_count': N, 'total_bytes': N} using recursive file counts. Never modify inputs/.", "setup": setup_folder_inventory, "steps": steps_folder_inventory, "outputs": ["output/inventory.json"]},
    {"name": "disk_usage_report", "prompt": "Write output/disk_usage.md with the total recursive byte size of each immediate subfolder of inputs/data, sorted largest first as '- path: N bytes' under a heading. Never modify inputs/.", "setup": setup_disk_usage_report, "steps": steps_disk_usage_report, "outputs": ["output/disk_usage.md"]},
    {"name": "search_content", "prompt": "Search all files under inputs/docs for lines containing TODO. Write output/matches.json as a sorted list of {'file','line','text'} objects. Never modify inputs/.", "setup": setup_search_content, "steps": steps_search_content, "outputs": ["output/matches.json"], "error_first": "grep -rn TODO inputs/doc"},
    {"name": "archive_old_files", "prompt": "Copy files under inputs/oldfiles modified before 2026-01-01 (UTC) into output/archive/ (flat by filename) and write output/archive_manifest.json with keys 'archived' (sorted source paths) and 'count'. Never modify inputs/.", "setup": setup_archive_old_files, "steps": steps_archive_old_files, "outputs": ["output/archive_manifest.json"]},
    {"name": "remove_empty_dirs", "prompt": "Copy inputs/messy to output/cleaned, remove all empty directories inside output/cleaned (recursively until none remain), and write output/removed_dirs.json as a sorted list of removed relative folder paths. Never modify inputs/.", "setup": setup_remove_empty_dirs, "steps": steps_remove_empty_dirs, "outputs": ["output/removed_dirs.json"]},
    {"name": "zip_backup", "prompt": "Create output/notes_backup.zip containing all files from inputs/notes (relative paths inside the archive) and write output/checksums.json mapping each relative path to its SHA-256 hex digest. Never modify inputs/.", "setup": setup_zip_backup, "steps": steps_zip_backup, "outputs": ["output/notes_backup.zip", "output/checksums.json"]},
    {"name": "permissions_audit", "prompt": "Audit permissions of files in inputs/scripts: write output/permissions.json as a list of {'path','mode','executable','world_writable'} with mode as an octal string (e.g. '0o755'). Never modify inputs/.", "setup": setup_permissions_audit, "steps": steps_permissions_audit, "outputs": ["output/permissions.json"]},
    {"name": "hidden_files_audit", "prompt": "Find all hidden dotfiles (names starting with '.') under inputs/home and write output/hidden_files.json as a sorted list of their paths. Never modify inputs/.", "setup": setup_hidden_files_audit, "steps": steps_hidden_files_audit, "outputs": ["output/hidden_files.json"]},
    {"name": "csv_cleanup", "prompt": "Clean inputs/contacts.csv: drop rows whose lowercased email was already seen (keep first), normalize email to lowercase, sort by email, and write output/cleaned.csv plus output/summary.json with input_rows and output_rows. Never modify inputs/.", "setup": setup_csv_cleanup, "steps": steps_csv_cleanup, "outputs": ["output/cleaned.csv", "output/summary.json"], "error_first": "head -5 inputs/contact.csv"},
    {"name": "json_merge", "prompt": "Merge inputs/configs/*.json in sorted filename order (later files override earlier keys). Write output/merged.json and output/conflicts.json (for each key with differing values, a list of {'file','value'} entries from files after the first). Never modify inputs/.", "setup": setup_json_merge, "steps": steps_json_merge, "outputs": ["output/merged.json", "output/conflicts.json"]},
    {"name": "system_info_report", "prompt": "Create a read-only macOS system summary in output/system_info.md with sections for OS (sw_vers), Architecture (uname -m), Memory (sysctl -n hw.memsize), and Disk (df -h /). Do not modify any system settings.", "setup": setup_system_info_report, "steps": steps_system_info_report, "outputs": ["output/system_info.md"]},
    {"name": "plist_audit", "prompt": "Parse every *.plist in inputs/LaunchAgents and write output/launch_agents.json as a sorted list of {'file','label','program'} objects (program from ProgramArguments). Never modify inputs/.", "setup": setup_plist_audit, "steps": steps_plist_audit, "outputs": ["output/launch_agents.json"]},
    {"name": "log_rotation", "prompt": "Rotate inputs/logs/app.log: keep the last 50 lines in output/app.log, put the earlier lines in output/app.log.1, and write output/rotation.json with total_lines, kept, rotated. Never modify inputs/.", "setup": setup_log_rotation, "steps": steps_log_rotation, "outputs": ["output/app.log", "output/app.log.1", "output/rotation.json"]},
    {"name": "broken_symlink_audit", "prompt": "Find all broken symbolic links under inputs/links and write a sorted JSON list of their paths to output/broken_symlinks.json. Never modify inputs/.", "setup": setup_broken_symlink_audit, "steps": steps_broken_symlink_audit, "outputs": ["output/broken_symlinks.json"]},
    {"name": "archive_by_month", "prompt": "Copy files from inputs/receipts into output/by_month/YYYY-MM/ based on each file's modification month, and write output/month_index.json mapping each month to its sorted filenames. Never modify inputs/.", "setup": setup_archive_by_month, "steps": steps_archive_by_month, "outputs": ["output/month_index.json"]},
]


def _assistant(reasoning: str, calls: list[dict[str, Any]] | None = None, content: str = "") -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    if calls:
        msg["tool_calls"] = calls
    return msg


def _call(cid: str, command: str) -> dict[str, Any]:
    return {"id": cid, "type": "function", "function": {"name": "bash", "arguments": {"command": command}}}


def _tool(cid: str, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": cid, "content": content}


def build_row(fam: dict[str, Any], seed: int, system_prompt: str, tools: list[Any], *, split: str, error_fix: bool = False) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="real-mac-sft-") as td:
        ws = Path(td) / "ws"
        (ws / "inputs").mkdir(parents=True)
        (ws / "output").mkdir(parents=True)
        fam["setup"](ws, seed)
        steps = fam["steps"](ws, seed)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": fam["prompt"]},
        ]
        call_no = 0
        if error_fix:
            call_no += 1
            first = _run_bash(fam["error_first"], ws)
            if first["returncode"] == 0:
                raise RuntimeError(f"error_first unexpectedly succeeded for {fam['name']}")
            messages.append(_assistant("Let me inspect the inputs with bash first.", [_call(f"call_{call_no}", fam["error_first"])]))
            messages.append(_tool(f"call_{call_no}", first["content"]))
        for idx, (reasoning, cmd) in enumerate(steps):
            if error_fix and idx == 0:
                reasoning = "The path failed. I will use the correct inputs path and continue. " + reasoning
            call_no += 1
            res = _run_bash(cmd, ws)
            if res["returncode"] != 0:
                raise RuntimeError(f"{fam['name']} seed={seed} command failed: {res['content'][-500:]}")
            messages.append(_assistant(reasoning, [_call(f"call_{call_no}", cmd)]))
            messages.append(_tool(f"call_{call_no}", res["content"]))
        # Verification tool call listing output files.
        call_no += 1
        verify = _run_bash("find output -type f | sort", ws)
        messages.append(_assistant("Let me verify the output files exist.", [_call(f"call_{call_no}", "find output -type f | sort")]))
        messages.append(_tool(f"call_{call_no}", verify["content"]))
        missing = [o for o in fam["outputs"] if not (ws / o).is_file()]
        if missing:
            raise RuntimeError(f"{fam['name']} seed={seed} missing outputs: {missing}")
        deliverables = ", ".join(fam["outputs"])
        messages.append(
            _assistant(
                f"The requested outputs are present. Done. Delivered {deliverables}.",
                content=f"Done. Delivered {deliverables}.",
            )
        )
    rid = f"mac-{fam['name']}-{seed}" + ("-errorfix" if error_fix else "")
    return {"id": rid, "family": fam["name"], "split": split, "tools": tools, "messages": messages, "prompt": fam["prompt"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(PILOT_ROOT / "pilot" / "expert"))
    ap.add_argument("--train-variants", type=int, default=4)
    ap.add_argument("--val-variants", type=int, default=2)
    ap.add_argument("--include-general", action="store_true")
    ap.add_argument("--capture", default=str(CAPTURE))
    args = ap.parse_args()

    cap = json.loads(Path(args.capture).read_text(encoding="utf-8"))
    system_prompt = cap["messages"][0]["content"]
    tools = cap["tools"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    error_count = 0
    for fam in FAMILIES:
        for i in range(args.train_variants):
            seed = 100 + i
            train.append(build_row(fam, seed, system_prompt, tools, split="train"))
            if i == 0 and fam.get("error_first") and error_count < 8:
                error_count += 1
                train.append(build_row(fam, seed, system_prompt, tools, split="train", error_fix=True))
        for i in range(args.val_variants):
            seed = 200 + i
            val.append(build_row(fam, seed, system_prompt, tools, split="val"))

    (out_dir / "train_mac_admin_sft.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train), encoding="utf-8"
    )
    (out_dir / "val_mac_admin_sft.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val), encoding="utf-8"
    )
    msg = f"wrote {len(train)} train ({error_count} error-fix) and {len(val)} val mac-admin rows to {out_dir}"
    if args.include_general:
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from scripts.pruning.distill_data import build_general_distillation_corpus

        general = build_general_distillation_corpus()
        # Repeat mac rows twice so task-specific data stays about half the mix.
        mixed = list(train) + [dict(r, id=r["id"] + "-rep2") for r in train] + general
        (out_dir / "train_mac_admin_mixed_sft.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mixed), encoding="utf-8"
        )
        msg += f" + mixed {len(mixed)} rows -> train_mac_admin_mixed_sft.jsonl"
    print(msg)


if __name__ == "__main__":
    main()
