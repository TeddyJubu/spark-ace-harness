"""Read-only Coremail folder metadata. Never interpret a database field as a file path."""
from collections import defaultdict
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys

from mail_sources import local, mapped_locations, SKIP_DIRS, unsafe_entry

LABELS = {1: '收件箱', 2: '已发送', 3: '草稿箱', 4: '已删除', 254: '本地存档'}
DATABASES = ('setting.edbx2', 'mail.edbx2')
POSITION = re.compile(r'[0-9a-fA-F]{2}-([0-9a-fA-F]{2})-([0-9a-fA-F]{2})-([0-9a-fA-F]+)')
CATALOG_ERRORS = (OSError, ValueError, ImportError, AttributeError, TypeError, KeyError, sqlite3.Error)


def open_catalog(file, data):
    # Plain SQLite exports are portable. Non-SQLite clients require a trusted,
    # separately installed reader; no adapter is loaded from the scanned folders.
    with file.open('rb') as stream:
        plain = stream.read(16) == b'SQLite format 3\0'
    if plain:
        db = sqlite3.connect(file.as_uri() + '?mode=ro&immutable=1', uri=True)
    else:
        package = (Path(__file__).resolve().parent / 'mailkb').resolve()
        if not package.is_dir():
            raise ValueError('reader missing')
        import importlib.util
        if 'mailkb' not in sys.modules:
            spec = importlib.util.spec_from_file_location('mailkb', package / '__init__.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules['mailkb'] = module
            spec.loader.exec_module(module)
        from mailkb import folders
        db = folders.read_snapshot(file)
    db.execute('PRAGMA trusted_schema=OFF')
    db.execute('PRAGMA query_only=ON')
    db.execute('PRAGMA temp_store=MEMORY')
    return db


def stamps(account, linked):
    values = []
    for name in (*DATABASES, 'datapath.dat'):
        file = account / name
        if name == 'datapath.dat' and not file.exists():
            continue
        if not file.exists():
            raise ValueError('metadata missing')
        if linked(file) or not file.is_file() or file.stat().st_nlink != 1:
            raise ValueError('unsafe metadata')
        for ext in ('-wal', '-journal'):
            if (account / (name + ext)).exists():
                raise ValueError('client updating ' + ext)
        stat = file.stat()
        if stat.st_size > 512 << 20:
            raise ValueError('oversized catalog')
        values.append((name,stat.st_size,stat.st_mtime_ns))
    return values


def account_dirs(bases, data, check_root, linked):
    """Look for account metadata before large mail stores consume the discovery budget."""
    visited = set()
    for base in bases:
        if not local(base):
            continue
        try:
            base = check_root(base, data)
        except (ValueError,OSError):
            continue
        if base.name.lower() in ('mails','archmails'):
            base = base.parent
            if base in (Path.home(),Path(base.anchor)):
                continue
        stack = [(base,0)]
        while stack and len(visited) < 3000:
            folder,depth = stack.pop()
            if folder in visited:
                continue
            visited.add(folder)
            try:
                if all((folder / name).is_file() for name in DATABASES):
                    yield folder
                    continue
                if depth >= 6:
                    continue
                with os.scandir(folder) as entries:
                    for entry in entries:
                        if (entry.name.startswith(('.', '$','~')) or
                                entry.name.lower() in SKIP_DIRS | {'mails','archmails','backup'}):
                            continue
                        if entry.is_dir(follow_symlinks=False) and not unsafe_entry(entry):
                            stack.append((Path(entry.path),depth+1))
            except OSError:
                continue


def stores(account, data, check_root, linked):
    candidates = [account / 'mails', account / 'archmails']
    config = account / 'datapath.dat'
    if config.exists() and not linked(config):
        for folder in mapped_locations(config):
            if not local(folder) or folder == Path.home() or folder == account or account.is_relative_to(folder):
                continue
            if not folder.is_dir() or linked(folder):
                continue
            sub = [folder / n for n in ('mails','archmails') if (folder / n).is_dir()]
            candidates.extend(sub or [folder])
    roots = []
    for candidate in candidates:
        if not local(candidate) or not candidate.is_dir():
            continue
        path = check_root(candidate,data)
        if not any(path.is_relative_to(parent) for parent in roots):
            roots.append(path)
    return roots


def inventory(roots, linked):
    # Only filename metadata is needed. A suffix shared by multiple files is ambiguous.
    positions = defaultdict(list)
    count = 0
    # Reuse directory-entry metadata instead of issuing a Windows stat for each message.
    for n,root in enumerate(roots):
        stack = [root]
        while stack:
            parent = stack.pop()
            prefix = (parent.parent.name.lower(),parent.name.lower())
            with os.scandir(parent) as entries:
                for entry in entries:
                    name = entry.name
                    if name.startswith(('.', '$', '~')) or unsafe_entry(entry):
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if name.lower() not in SKIP_DIRS:
                            stack.append(parent / name)
                        continue
                    stem,ext = os.path.splitext(name)
                    if ext.lower() not in ('.eml','.data') or not entry.is_file(follow_symlinks=False):
                        continue
                    positions[(*prefix,stem.lower())].append((n,parent / name))
                    count += 1
                    if count > 300000:
                        raise ValueError('mail store too large')
    return positions, count


def read_tree(account, roots, data, linked):
    version = stamps(account,linked)
    nodes = {}
    with closing(open_catalog(account / DATABASES[0], data)) as db:
        for fid,name,parent,kind in db.execute('SELECT FID, Name, ParentID, Type FROM folder'):
            fid = int(fid)
            if fid in nodes or len(nodes) >= 5000:
                raise ValueError('invalid folder catalog')
            label = str(name or '').strip() or LABELS.get(kind) or '文件夹 ' + str(fid)
            nodes[fid] = dict(fid=fid,name=label[:180],parent=int(parent) if parent is not None else None,
                              count=0,direct=0,children=[],ancestors=[])
    if not nodes:
        raise ValueError('empty folder catalog')
    for fid,node in nodes.items():
        seen = {fid}
        parent = node['parent']
        while parent in nodes:
            if parent in seen or len(seen)>64:
                node['parent'] = None
                break
            seen.add(parent)
            parent = nodes[parent]['parent']
        if node['parent'] not in nodes:
            node['parent'] = None
        else:
            nodes[node['parent']]['children'].append(fid)
    for node in nodes.values():
        parent = node['parent']
        while parent is not None:
            node['ancestors'].append(parent)
            parent = nodes[parent]['parent']
        node['ancestors'].reverse()

    files,total = inventory(roots,linked)
    owners = {}
    with closing(open_catalog(account / DATABASES[1], data)) as db:
        for fid,position in db.execute('SELECT FID, SavePos FROM mails'):
            match = POSITION.fullmatch(str(position))
            if not match:
                continue
            candidates = files.get(tuple(part.lower() for part in match.groups()), ())
            if len(candidates) != 1:
                continue
            file = candidates[0]
            fid = int(fid) if fid is not None else None
            if fid not in nodes or (file in owners and owners[file] != fid):
                owners[file] = None
            else:
                owners[file] = fid
    if stamps(account,linked) != version:
        raise ValueError('catalog changed')
    mapped = {}
    for file,fid in owners.items():
        if fid is None:
            continue
        mapped[file] = fid
        node = nodes[fid]
        node['direct'] += 1
        for key in [*node['ancestors'],fid]:
            nodes[key]['count'] += 1
    return nodes,mapped,total-len(mapped)


def scope_label(account, nodes, fid):
    return ' / '.join([account.name, *(nodes[k]['name'] for k in [*nodes[fid]['ancestors'],fid])])


def resolve_scope(scope, data, check_root, linked):
    account = check_root(Path(scope['account']), data)
    version = stamps(account,linked)
    roots = stores(account,data,check_root,linked)
    if scope.get('single'):
        roots = [root for root in roots if str(root) in scope['roots']]
    if sorted(map(str,roots)) != sorted(scope['roots']):
        raise ValueError('storage changed')
    nodes, owners, _ = read_tree(account,roots,data,linked)
    fid = scope['fid']
    if fid not in nodes:
        raise ValueError('folder no longer available')
    selected = [(roots[n],file) for (n,file),owner in owners.items()
                if owner == fid or (scope['recursive'] and fid in nodes[owner]['ancestors'])]
    return account,version,scope_label(account,nodes,fid),selected


def discover_catalogs(bases, data, check_root, linked, hint=None):
    results, handled, warnings = [], set(), []
    accounts = []
    for account in account_dirs(bases, data, check_root, linked):
        try:
            stamps(account,linked)
            roots = stores(account,data,check_root,linked)
            if hint and Path(hint).name.lower() in ('mails','archmails'):
                roots = [r for r in roots if r == Path(hint)]
            if roots:
                accounts.append((account,roots))
        except CATALOG_ERRORS:
            warnings.append('busy' if any((account / (name + suffix)).exists()
                                            for name in DATABASES for suffix in ('-wal','-journal'))
                            else 'unavailable')
    for account,roots in accounts:
        try:
            if any(x.is_relative_to(y) or y.is_relative_to(x) for other,paths in accounts
                   if other != account for x in roots for y in paths):
                warnings.append('shared')
                continue
            nodes, owners, unmatched = read_tree(account,roots,data,linked)
            if not owners:
                warnings.append('unmatched')
                continue
            handled.update(roots)
            results.append(dict(account=str(account),single=bool(hint and Path(hint).name.lower() in ('mails','archmails')),roots=list(map(str,roots)), unmatched=unmatched,
                                nodes=list(nodes.values())))
        except CATALOG_ERRORS:
            warnings.append('unavailable')
    return results,handled,sorted(set(warnings))

