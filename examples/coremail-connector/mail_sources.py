"""Offline mailbox discovery. Only directory entries and Coremail path hints are inspected."""
import io
import os
import re
import struct
from pathlib import Path

CLIENTS = ('coremail', 'foxmail', 'thunderbird', 'outlook', 'eml')
SKIP_DIRS = {'node_modules', '__pycache__', 'cache', 'caches', 'search', 'temp'}
MAX_FOLDERS = 3000
MAX_ENTRIES = 80000
LIMIT = 24 << 20


def local(path):
    if not path.is_absolute() or str(path).startswith(('\\\\', '//')) or path == Path(path.anchor):
        return False
    if os.name == 'nt':
        import ctypes
        if ctypes.windll.kernel32.GetDriveTypeW(path.anchor) not in (2, 3):
            return False
    return True


def unsafe_entry(entry):
    return entry.is_symlink() or (os.name == 'nt' and
                                  entry.stat(follow_symlinks=False).st_file_attributes & 1024)


def mail_locations(home, env):
    roaming = Path(env.get('APPDATA') or home / 'AppData/Roaming')
    local_data = Path(env.get('LOCALAPPDATA') or home / 'AppData/Local')
    result = {
        'coremail': [home / 'Coremail', home / 'Documents/Coremail', home / 'Library/Application Support/Coremail'],
        'foxmail': [home / 'Foxmail', home / 'Documents/Foxmail', home / 'Library/Application Support/Foxmail'],
        'thunderbird': [roaming / 'Thunderbird/Profiles', home / '.thunderbird', home / 'Library/Thunderbird/Profiles'],
        'outlook': [home / 'Documents/Outlook Files', local_data / 'Microsoft/Outlook'],
        'eml': [home / parent / name for parent in ('', 'Documents', 'Downloads', 'Desktop')
                for name in ('EML', 'Mail', 'Emails', '邮件', '邮件归档', '邮件导出')],
    }
    bases = [roaming, local_data]
    if os.name == 'nt':
        bases.extend(Path(env[k]) for k in ('ProgramFiles', 'ProgramFiles(x86)') if env.get(k))
        bases.extend(Path(f'{drive}:/') for drive in 'CDEFG')
    for base in bases:
        result['coremail'].append(base / 'Coremail')
        result['foxmail'].append(base / 'Foxmail')
    return result


def mapped_locations(config):
    # Common settings are a short local path list in UTF-8 or UTF-16.
    if config.stat().st_size > 32768 or config.stat().st_nlink != 1:
        return
    raw = config.read_bytes()
    codec = 'utf-16' if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig'
    for line in raw.decode(codec).splitlines()[:32]:
        line = line.strip().lstrip('+').rstrip('*').strip('" ')
        if not line or '\x00' in line:
            continue
        mapped = Path(os.path.abspath(config.parent / line))
        if local(mapped) and len(mapped.parts) > 1:
            yield mapped


def discover(client, hint, data, check_root, linked, locations=None, *, logical=True):
    if client != 'auto' and client not in CLIENTS:
        raise ValueError('client')
    known = locations if locations is not None else mail_locations(Path.home(), os.environ)
    roots = [(key, path) for key in CLIENTS if client in ('auto', key) for path in known.get(key, [])]
    if hint:
        selected = Path(hint)
        if client == 'auto':
            names = {part.lower() for part in selected.parts}
            client = 'coremail' if names & {'coremail', 'mails', 'archmails'} else 'eml'
        roots = [(client, selected)]
    # Account catalogs are small compared to the numbered storage tree. Resolve them first.
    from coremail_catalog import discover_catalogs
    # Only a host that understands logical selections may suppress the physical results.
    catalogs, handled, warnings = [], set(), []
    if logical:
        catalogs, handled, warnings = discover_catalogs(
            [folder for source,folder in roots if source == 'coremail'], data, check_root, linked, hint)
    seen = set()
    items = []
    limited = False
    unsupported = 0
    budget = MAX_ENTRIES
    visited = set()
    while roots and budget > 0 and len(visited) < MAX_FOLDERS and len(items) < 100:
        source, start = roots.pop(0)
        if not local(start) or start in seen:
            continue
        seen.add(start)
        try:
            root = check_root(start, data)
        except (ValueError, OSError):
            continue
        # Keep account mail and archive stores distinct, group loose EML files by directory.
        groups = {}
        pending = [(root, None)]
        while pending and budget > 0 and len(visited) < MAX_FOLDERS:
            folder, store = pending.pop()
            if folder in visited or folder in handled:
                continue
            visited.add(folder)
            if source == 'coremail' and folder.name.lower() in ('mails', 'archmails') and store is None:
                store = folder
            try:
                with os.scandir(folder) as entries:
                    for entry in entries:
                        budget -= 1
                        if budget < 0:
                            break
                        if entry.name.startswith(('.', '~', '$')):
                            continue
                        file = Path(entry.path)
                        if unsafe_entry(entry):
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if entry.name.lower() not in SKIP_DIRS:
                                if len(file.relative_to(root).parts) <= 12:
                                    pending.append((file, store))
                                else:
                                    limited = True
                            continue
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        ext = file.suffix.lower()
                        if source == 'coremail' and entry.name.lower() == 'datapath.dat':
                            try:
                                for mapped in mapped_locations(file):
                                    if mapped not in seen and not root.is_relative_to(mapped):
                                        roots.append((source, mapped))
                            except (ValueError, OSError):
                                pass
                        if ext in ('.pst','.ost','.mbox','.box','.msg','.emlx'):
                            unsupported += 1
                        if ext != '.eml' and not (source == 'coremail' and ext == '.data' and (store or hint or start not in known.get('coremail', []))):
                            continue
                        group = store or folder
                        groups[group] = groups.get(group, 0) + 1
            except OSError:
                continue
        for folder, count in sorted(groups.items()):
            if len(items) >= 100:
                limited = True
                break
            items.append(dict(path=str(folder), client=source, count=count,
                              recursive=source == 'coremail' and folder.name.lower() in ('mails','archmails')))
    return dict(items=items, limited=limited or bool(roots) or budget <= 0 or len(visited) >= MAX_FOLDERS,
                unsupported=unsupported, catalogs=catalogs, warnings=warnings)


def children(folder, data, check_root, linked, offset=0):
    """Enumerate one page of a previously discovered Coremail store, without opening messages."""
    root = check_root(Path(folder), data)
    subdirs = []
    direct = 0
    limited = False
    with os.scandir(root) as entries:
        for n, entry in enumerate(entries):
            if n >= MAX_ENTRIES:
                limited = True
                break
            if entry.name.startswith(('.', '$', '~')):
                continue
            file = Path(entry.path)
            if unsafe_entry(entry):
                continue
            if entry.is_dir(follow_symlinks=False):
                if entry.name.lower() not in SKIP_DIRS:
                    subdirs.append(file)
            elif file.suffix.lower() in ('.eml', '.data') and entry.is_file(follow_symlinks=False):
                direct += 1

    # Apply a fresh budget to this level so even a truncated parent can be drilled into.
    items = []
    if direct and subdirs and offset == 0:
        items.append(dict(path=str(root), count=direct, recursive=False, direct=True, partial=limited))
    budget = MAX_ENTRIES
    remaining = MAX_FOLDERS
    page = sorted(subdirs, key=lambda f: f.name.casefold())[offset:offset+80]
    for branch in page:
        count = 0
        nested = partial = False
        stack = [branch]
        while stack:
            if budget <= 0 or remaining <= 0:
                partial = True
                break
            here = stack.pop()
            remaining -= 1
            try:
                if linked(here):
                    continue
                with os.scandir(here) as entries:
                    for entry in entries:
                        budget -= 1
                        if budget < 0:
                            partial = True
                            break
                        if entry.name.startswith(('.', '~', '$')):
                            continue
                        file = Path(entry.path)
                        if unsafe_entry(entry):
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if entry.name.lower() not in SKIP_DIRS:
                                nested = True
                                stack.append(file)
                        elif file.suffix.lower() in ('.eml', '.data') and entry.is_file(follow_symlinks=False):
                            count += 1
            except OSError:
                partial = True
        if count or partial:
            items.append(dict(path=str(branch), count=count, recursive=nested or partial, partial=partial))
    following = offset + len(page)
    return dict(items=items, limited=limited, next=following if following < len(subdirs) else None)


def unpack_mail(raw):
    """Read a bounded cmms v1/CMCD archive without writing to the mail store."""
    if raw.startswith(b'cmms'):
        if len(raw) < 96 or int.from_bytes(raw[4:8], 'little') != 1:
            raise ValueError('mail header')
        expected = int.from_bytes(raw[16:20], 'little')
        if expected not in range(1, LIMIT + 1):
            raise ValueError('mail size')
        payload = bytearray()
        stream = io.BytesIO(raw)
        stream.seek(64)
        while True:
            header = stream.read(32)
            if len(header) != 32 or header[:4] != b'CMCD':
                raise ValueError('mail block')
            size, packed = struct.unpack_from('<II', header, 4)
            if not (size or packed):
                break
            if not (0 < size <= 16 << 20 and 0 < packed <= 16 << 20 and len(payload) + size <= expected + 15):
                raise ValueError('mail block size')
            chunk = stream.read(packed)
            if len(chunk) != packed:
                raise ValueError('short mail')
            try:
                from compression import zstd
                decoder = zstd.ZstdDecompressor()
                plain = decoder.decompress(chunk, max_length=size + 1)
                if not decoder.eof:
                    raise ValueError('incomplete frame')
            except ImportError:
                import zstandard
                with zstandard.ZstdDecompressor(max_window_size=32768).stream_reader(chunk) as reader:
                    plain = reader.read(size + 1)
            if len(plain) != size:
                raise ValueError('mail decoding')
            payload.extend(plain)
        if len(payload) < expected:
            raise ValueError('unfinished mail')
        raw = bytes(payload[:expected])
        if not re.match(rb'^[A-Za-z][\w-]*:', raw):
            raw = bytes(b ^ 28 for b in raw)
    if not re.match(rb'^[A-Za-z][\w-]*:', raw):
        raise ValueError('not a message')
    return raw
