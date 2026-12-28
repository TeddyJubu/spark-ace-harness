"""Cache directory inventories and check file attributes in batches."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import time
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

from .mail_formats import EXTENSIONS, MARKER, accepts_file, split_locator

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    class _AttributeData(ctypes.Structure):
        _fields_ = [("attributes", wintypes.DWORD), ("created", wintypes.FILETIME),
                    ("accessed", wintypes.FILETIME), ("written", wintypes.FILETIME),
                    ("size_high", wintypes.DWORD), ("size_low", wintypes.DWORD)]

    _attributes = ctypes.WinDLL("kernel32", use_last_error=True).GetFileAttributesExW
    _attributes.argtypes = (wintypes.LPCWSTR, ctypes.c_int, ctypes.POINTER(_AttributeData))
    _attributes.restype = wintypes.BOOL


def directory_info(path):
    if os.name != "nt":
        return os.stat(path, follow_symlinks=False)
    # Query attributes directly; os.stat also obtains file IDs through an expensive file handle.
    # FindFirstFile's cached child-directory timestamps can lag, so do not use them for invalidation.
    value = _AttributeData()
    target = os.path.abspath(path)
    if len(target) >= 248 and not target.startswith("\\\\?\\"):
        target = "\\\\?\\UNC\\" + target[2:] if target.startswith("\\\\") else "\\\\?\\" + target
    if not _attributes(target, 0, ctypes.byref(value)):
        error = ctypes.WinError(ctypes.get_last_error())
        error.filename = path
        raise error
    def ns(filetime):
        return ((filetime.dwHighDateTime << 32) | filetime.dwLowDateTime) * 100 - 11644473600000000000
    return SimpleNamespace(st_mtime_ns=ns(value.written), st_ctime_ns=ns(value.created),
                           st_mode=stat.S_IFDIR if value.attributes & 0x10 else stat.S_IFREG,
                           st_reparse_tag=0xA0000003 if value.attributes & 0x400 else 0)


class ScanCancelled(Exception):
    pass


def directory_stamp(value):
    return [value.st_mtime_ns, value.st_ctime_ns, stat.S_IFMT(value.st_mode), getattr(value, "st_reparse_tag", 0)]


def file_states(paths):
    """Read Windows file attributes in directory batches, detecting in-place edits too."""
    if any(MARKER in str(value) for value in paths):
        physical = {str(value):str(split_locator(value)[0]) for value in paths}
        states = dict(file_states(sorted(set(physical.values()))))
        for value in paths:
            yield value, states[physical[str(value)]]
        return
    if os.name != "nt":
        for value in paths:
            try:
                yield value, os.stat(value)
            except OSError as error:
                yield value, error
        return
    for parent, values in groupby(paths, key=os.path.dirname):
        group = list(values)
        wanted = {os.path.normcase(os.path.basename(value)) for value in group}
        found = {}
        failure = None
        try:
            with os.scandir(parent) as entries:
                for entry in entries:
                    key = os.path.normcase(entry.name)
                    if key in wanted:
                        try:
                            if not entry.is_symlink() and entry.is_file(follow_symlinks=False):
                                found[key] = entry.stat(follow_symlinks=False)
                        except OSError as error:
                            found[key] = error
        except OSError as error:
            failure = error
        for value in group:
            yield value, found.get(os.path.normcase(os.path.basename(value)), failure or FileNotFoundError(f"Mail file unavailable: {value}"))


class FileInventory:
    def __init__(self, roots, client, cache_directory=None):
        self.roots = tuple(os.path.normcase(os.path.abspath(root)) for root in roots)
        self.client = client
        self.extensions = EXTENSIONS[client]
        identity = hashlib.sha256(json.dumps([self.roots, client]).encode()).hexdigest()[:24]
        self.cache_path = Path(cache_directory) / f"files-{identity}.json" if cache_directory else None
        self.stats = {}

    def scan(self, *, on_error=None, cancelled=None, progress=None, force=False):
        started = time.monotonic()
        old = {}
        if not force and self.cache_path:
            try:
                saved = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict) and saved.get("version") in (1, 2) and saved.get("roots") == list(self.roots) and isinstance(saved.get("directories"), dict):
                    old = saved["directories"]
                    if saved["version"] == 1:
                        old = {path: {**listing, "stamp": [listing["stamp"][2], listing["stamp"][3], stat.S_IFDIR, 0]} for path, listing in old.items()
                               if isinstance(listing, dict) and isinstance(listing.get("stamp"), list) and len(listing["stamp"]) == 4}
            except (OSError, ValueError, TypeError, KeyError):
                pass
        self.stats = {"directories_checked": 0, "directories_scanned": 0, "directories_reused": 0, "files_listed": 0}
        fresh, paths, errors = {}, [], []
        pending = list(reversed(self.roots))
        while pending:
            if cancelled and cancelled():
                raise ScanCancelled()
            current = pending.pop()
            try:
                before = directory_info(current)
                if stat.S_ISREG(before.st_mode) and current in self.roots:
                    if accepts_file(current,self.client):paths.append(current)
                    self.stats['files_listed'] += 1
                    continue
                if not stat.S_ISDIR(before.st_mode) or stat.S_ISLNK(before.st_mode) or getattr(before, "st_reparse_tag", 0) == 0xA0000003:
                    continue
                stamp = directory_stamp(before)
                self.stats["directories_checked"] += 1
                cached = old.get(current)
                valid = isinstance(cached, dict) and cached.get("stamp") == stamp and all(
                    isinstance(cached.get(field), list) and all(isinstance(name, str) and name not in ("", ".", "..") and os.path.basename(name) == name for name in cached[field])
                    for field in ("directories", "files"))
                if valid:
                    listing = cached
                    self.stats["directories_reused"] += 1
                else:
                    directories, files = [], []
                    with os.scandir(current) as scan:
                        for entry in scan:
                            if entry.is_symlink():
                                continue
                            if entry.is_dir(follow_symlinks=False):
                                directories.append(entry.name)
                            elif entry.is_file(follow_symlinks=False):
                                if accepts_file(entry.path,self.client):files.append(entry.name)
                    # Cache the pre-scan stamp; concurrent changes invalidate it on the next check.
                    listing = {"stamp": stamp, "directories": sorted(directories), "files": sorted(files)}
                    self.stats["directories_scanned"] += 1
                fresh[current] = listing
                paths.extend(os.path.join(current, name) for name in listing["files"])
                pending.extend(os.path.join(current, name) for name in reversed(listing["directories"]))
                self.stats["files_listed"] += len(listing["files"])
                if progress and self.stats["directories_checked"] % 128 == 0:
                    progress(dict(self.stats))
            except OSError as error:
                errors.append(error)
                if on_error:
                    on_error(error)
        if cancelled and cancelled():
            raise ScanCancelled()
        if self.cache_path and not errors and fresh != old:
            self._save(fresh)
        self.stats["seconds"] = round(time.monotonic() - started, 3)
        if progress:
            progress(dict(self.stats))
        return sorted(set(paths))

    def _save(self, directories):
        temporary = None
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.cache_path.parent, prefix="inventory-", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump({"version": 2, "roots": self.roots, "directories": directories}, stream, ensure_ascii=False, separators=(",", ":"))
            os.replace(temporary, self.cache_path)
        except OSError:
            # The cache is optional; indexing can still proceed with a fresh listing.
            pass
        finally:
            if temporary and temporary.exists():
                try:
                    temporary.unlink()
                except OSError:
                    pass
