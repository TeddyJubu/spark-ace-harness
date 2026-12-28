"""Read client folder membership without opening or changing client databases in place."""
from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import time
import threading
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from .inventory import FileInventory

# Observed Coremail edbx2 byte obfuscation, not an account credential.
EDBX_MASK = bytes.fromhex("8b7a941c04f7bbd7f90c4c80ec0e412805ee799cd770e05ce814a296656430d6")
SYSTEM_NAMES = {1: "收件箱", 2: "已发送", 3: "草稿箱", 4: "已删除", 254: "本地存档"}
_RECENT = {}
_CATALOG_LOCK = threading.RLock()


def path_key(path):
    # Roots have already been resolved by discovery; do not stat each ancestor of every mail.
    return os.path.normcase(os.path.abspath(path))


def read_snapshot(path):
    path = Path(path)
    before = path.stat()
    if before.st_size > 512 * 1024 * 1024:
        raise ValueError("客户端目录数据库超过当前 512 MiB 读取上限")
    # A hot journal requires client recovery; do not pretend it is a stable snapshot.
    if any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-journal")):
        raise ValueError("客户端正在更新目录数据库，请稍后重试或退出 Coremail 后重试")
    data = bytearray(path.read_bytes())
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("客户端目录数据库读取时发生变化，请重试")
    if not data.startswith(b"SQLite format 3\0"):
        for offset, mask in enumerate(EDBX_MASK):
            data[offset::32] = data[offset::32].translate(bytes(i ^ mask for i in range(256)))
    if not data.startswith(b"SQLite format 3\0"):
        raise ValueError("此版本 Coremail 文件夹数据库格式尚不支持")
    db = sqlite3.connect(":memory:")
    try:
        db.deserialize(bytes(data))
        db.execute("PRAGMA query_only=ON")
        db.row_factory = sqlite3.Row
        return db
    except Exception:
        db.close()
        raise


def account_roots(account):
    folder = Path(account["directory"])
    roots = [folder / "mails", folder / "archmails"]
    config = folder / "datapath.dat"
    if config.is_file():
        raw = config.read_bytes()
        text = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
        for line in text.splitlines():
            value = line.strip().lstrip("+").rstrip("*").rstrip("\\/").strip('"')
            if value:
                root = Path(value)
                roots.append(root if root.is_absolute() else folder / root)
    return [p.resolve() for p in roots if p.is_dir()]


def catalog(source, *, cache_directory=None, refresh=False, cancelled=None, progress=None, force=False):
    with _CATALOG_LOCK:
        return _catalog_locked(source, cache_directory, refresh, cancelled, progress, force)


def _catalog_locked(source, cache_directory, refresh, cancelled, progress, force):
    """Return public nodes plus private local file membership; no email bodies are read."""
    stamps = []
    for account in source.get("accounts", []):
        for name in ("setting.edbx2", "mail.edbx2", "datapath.dat", "setting.edbx2-wal", "setting.edbx2-journal", "mail.edbx2-wal", "mail.edbx2-journal"):
            path = Path(account["directory"]) / name
            stat = path.stat() if path.exists() else None
            stamps.append((str(path), stat.st_size if stat else -1, stat.st_mtime_ns if stat else -1))
    accounts = tuple((a["directory"], a.get("name", Path(a["directory"]).name)) for a in source.get("accounts", []))
    cache_key = (source["client"], tuple(source["roots"]), accounts, tuple(stamps), str(cache_directory))
    recent = _RECENT.get(cache_key)
    # Client membership changes invalidate this cache through the metadata stamps.
    # Reuse one discovery snapshot across discover -> save -> build, not across sync intervals.
    if not refresh and not force and source["client"] == "coremail" and recent and time.monotonic() - recent[0] < 30:
        return recent[1]
    # Membership must reflect new files even if metadata did not change.
    failures = []
    inventory = FileInventory(source["roots"], source["client"], cache_directory)
    paths = tuple(inventory.scan(on_error=failures.append, cancelled=cancelled, progress=progress, force=force))
    if failures:
        raise ValueError("部分邮件目录无法读取，未更新选择范围：" + str(failures[0]))
    format_warnings = []
    if source['client'] not in ('coremail','eml'):
        from .mail_formats import expand_containers
        paths, format_warnings = expand_containers(paths,source['client'],cache_directory,cancelled,force)
    result = {**_catalog(source["client"], tuple(source["roots"]), accounts, tuple(stamps), paths), "inventory": dict(inventory.stats), "_files": paths}
    result['warnings'] = list(result['warnings']) + format_warnings
    for value, size, mtime in stamps:
        p = Path(value)
        stat = p.stat() if p.exists() else None
        if (stat.st_size if stat else -1, stat.st_mtime_ns if stat else -1) != (size, mtime):
            raise ValueError("客户端文件夹或邮件归属在读取时发生变化，请重新识别")
    if len(_RECENT) >= 2:
        _RECENT.pop(next(iter(_RECENT)))
    _RECENT[cache_key] = (time.monotonic(), result)
    return result


@lru_cache(maxsize=2)
def _catalog(client, roots, accounts, stamps, paths):
    nodes, warnings, members = [], [], defaultdict(set)
    if client == "eml":
        files_by_parent = defaultdict(set)
        for value in paths:
            files_by_parent[Path(value).parent].add(value)
        for root in roots:
            base = Path(root).resolve()
            root_key = "eml:" + hashlib.sha256(path_key(base).encode()).hexdigest()[:16]
            directories = {base}
            for value in paths:
                p = Path(value)
                if p.is_relative_to(base):
                    directories.add(p.parent)
                    directories.update(parent for parent in p.parents if parent.is_relative_to(base))
            keys = {p: root_key + ":" + p.relative_to(base).as_posix() for p in directories}
            for p in sorted(directories, key=lambda p: (len(p.parts), str(p))):
                key = keys[p]
                nodes.append({"id": key, "parent_id": keys.get(p.parent), "name": p.name, "kind": "folder"})
                members[key].update(files_by_parent[p])
    elif client != 'coremail':
        from .format_folders import build_folders
        nodes, members = build_folders(client,roots,paths)
    else:
        lookup = defaultdict(list)
        for value in paths:
            parent = os.path.dirname(value)
            lookup[(os.path.basename(os.path.dirname(parent)).casefold(), os.path.basename(parent).casefold(), os.path.splitext(os.path.basename(value))[0].casefold())].append(value)
        assigned = set()
        for directory, name in accounts:
            aid = "coremail:" + hashlib.sha256(path_key(directory).encode()).hexdigest()[:16]
            nodes.append({"id": aid, "parent_id": None, "name": name, "kind": "account"})
            try:
                allowed_roots = tuple(path_key(p).rstrip(os.sep) + os.sep for p in account_roots({"directory": directory}))
                with_snapshot = read_snapshot(Path(directory) / "setting.edbx2")
                try:
                    folders = [dict(r) for r in with_snapshot.execute("SELECT FID,Name,ParentID,Type FROM folder")]
                finally:
                    with_snapshot.close()
                known = {int(row["FID"]) for row in folders}
                for row in folders:
                    fid, parent = int(row["FID"]), int(row["ParentID"])
                    nodes.append({"id": f"{aid}:{fid}", "parent_id": f"{aid}:{parent}" if parent in known and parent != fid else aid,
                                  "name": row["Name"] or SYSTEM_NAMES.get(row["Type"], f"系统文件夹 {fid}"), "kind": "folder"})
                mail_db = read_snapshot(Path(directory) / "mail.edbx2")
                try:
                    for row in mail_db.execute("SELECT FID,SavePos FROM mails"):
                        fid = int(row["FID"])
                        match = re.fullmatch(r"[0-9a-fA-F]{2}-([0-9a-fA-F]{2})-([0-9a-fA-F]{2})-([0-9a-fA-F]+)", row["SavePos"] or "")
                        if fid not in known or not match:
                            continue
                        candidates = [value for value in lookup.get(tuple(s.casefold() for s in match.groups()), []) if value.startswith(allowed_roots)]
                        if len(candidates) == 1:
                            members[f"{aid}:{fid}"].add(candidates[0])
                            assigned.add(candidates[0])
                finally:
                    mail_db.close()
            except (OSError, ValueError, UnicodeError, sqlite3.Error) as error:
                warnings.append(f"{name}：无法读取客户端文件夹，{error}。未匹配邮件单独列出。")
        missing = set(paths) - assigned
        owners = defaultdict(list)
        for key, values in members.items():
            for value in values:
                owners[value].append(key)
        ambiguous = {value: keys for value, keys in owners.items() if len(keys) > 1}
        for value, keys in ambiguous.items():
            for key in keys:
                members[key].discard(value)
            missing.add(value)
        if ambiguous:
            warnings.append(f"{len(ambiguous)} 个本地文件有多个归属记录，已单独列为未匹配邮件。")
        if missing:
            nodes.append({"id": "coremail:unmapped", "parent_id": None, "name": "未匹配到客户端文件夹的本地邮件", "kind": "unmapped"})
            members["coremail:unmapped"] = missing
        if not accounts:
            warnings.append("没有找到 Coremail 账户目录配置，暂不能恢复客户端文件夹。")
    # Broken client hierarchies must not create a cyclic UI or recursion.
    by_id = {n["id"]: n for n in nodes}
    for node in nodes:
        visited, parent = {node["id"]}, node["parent_id"]
        while parent in by_id:
            if parent in visited:
                node["parent_id"] = None
                warnings.append("检测到循环文件夹关系，已将该文件夹单独展示。")
                break
            visited.add(parent)
            parent = by_id[parent]["parent_id"]
    for node in nodes:
        node["local_count"] = len(members[node["id"]])
    return {"folders": nodes, "warnings": warnings, "local_files": len(paths),
            "_paths": {key: tuple(sorted(value)) for key, value in members.items()}}


def public_catalog(result):
    return {key: value for key, value in result.items() if not key.startswith("_")}


def membership_rows(snapshot):
    """Persist logical client folders, never infer them from Coremail cache paths."""
    by_id = {node['id']: node for node in snapshot['folders']}
    rows = set()
    for identifier, paths in snapshot['_paths'].items():
        node = by_id.get(identifier)
        if not node:
            continue
        chain, seen, current = [], set(), node
        while current and current['id'] not in seen:
            seen.add(current['id'])
            chain.append(current)
            current = by_id.get(current['parent_id'])
        chain.reverse()
        display = ' / '.join(item['name'] for item in chain)
        account = next((item['name'] for item in chain if item['kind'] == 'account'), '')
        for path in paths:
            rows.add((path_key(path), identifier, node['name'], display, account, node['kind']))
    return sorted(rows)


def selection(source, ids=None, include_subfolders=False, *, snapshot=None, cache_directory=None):
    if ids is None:
        return None
    if not isinstance(ids, list) or any(not isinstance(key, str) for key in ids) or len(ids) > 10000:
        raise ValueError("folder_ids 必须是文件夹 ID 列表；null 表示全部邮件，[] 表示不选择任何邮件")
    if not isinstance(include_subfolders, bool):
        raise ValueError("include_subfolders 必须为布尔值")
    result = snapshot if snapshot is not None else catalog(source, cache_directory=cache_directory)
    by_id = {n["id"]: n for n in result["folders"]}
    known = set(by_id)
    chosen = set(ids)
    if chosen - known:
        raise ValueError("所选文件夹已不存在或属于其他账户，请重新识别后选择")
    if include_subfolders:
        while True:
            expanded = chosen | {n["id"] for n in result["folders"] if n["parent_id"] in chosen}
            if expanded == chosen:
                break
            chosen = expanded
    # Account checkboxes always include their folders.
    for node in result["folders"]:
        parent = node["parent_id"]
        while parent:
            ancestor = by_id.get(parent)
            if ancestor and ancestor["kind"] == "account" and parent in chosen:
                chosen.add(node["id"])
                break
            parent = ancestor["parent_id"] if ancestor else None
    return sorted({path for key in chosen for path in result["_paths"].get(key, ())})
