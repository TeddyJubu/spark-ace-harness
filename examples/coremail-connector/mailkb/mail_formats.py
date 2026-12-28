"""Read-only mail format adapters. Container members retain source locators.

No mailbox is copied, compacted, repaired or opened for writing. MBOX indexes
contain byte ranges only; attachment downloads always revalidate message hashes.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import re
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from pathlib import Path

MAX_MESSAGE = 256 * 1024 * 1024
MARKER = '!mailkb!'
CLIENTS = ('coremail', 'thunderbird', 'outlook', 'foxmail', 'applemail', 'eml', 'mbox', 'maildir')
EXTENSIONS = {
    'coremail': ('.data', '.eml'), 'eml': ('.eml',),
    'thunderbird': ('.eml', '.mbox', '.mbx'),
    'outlook': ('.eml', '.msg', '.pst', '.ost'),
    'foxmail': ('.eml', '.mbox', '.mbx', '.box'),
    'applemail': ('.eml', '.emlx', '.mbox'),
    'mbox': ('.mbox', '.mbx', '.mbs'), 'maildir': ('.eml',),
}


def locator(path, kind, **member):
    # Hex survives Windows normcase; a base64 locator would not.
    return str(path) + MARKER + json.dumps({'kind': kind, **member}, ensure_ascii=False,
                                         sort_keys=True, separators=(',', ':')).encode().hex()


def split_locator(value):
    value = str(value)
    if MARKER not in value:
        return Path(value), None
    path, encoded = value.rsplit(MARKER, 1)
    try:
        data = json.loads(bytes.fromhex(encoded))
    except (ValueError, UnicodeError):
        raise ValueError('邮件容器定位信息无效，请重新同步') from None
    if not isinstance(data, dict) or data.get('kind') not in ('mbox', 'pst'):
        raise ValueError('不支持的邮件容器定位信息')
    if data['kind']=='mbox':
        if type(data.get('start')) is not int or type(data.get('length')) is not int or data['start']<0 or data['length']<1:
            raise ValueError('MBOX 邮件定位范围无效')
    else:
        route,labels=data.get('route'),data.get('folders')
        if (not isinstance(route,list) or len(route)>64 or any(type(i) is not int or i<0 for i in route)
                or type(data.get('index')) is not int or data['index']<0 or not isinstance(labels,list)
                or any(not isinstance(label,str) for label in labels)):
            raise ValueError('PST 邮件定位范围无效')
    return Path(path), data


def source_stat(value):
    return split_locator(value)[0].stat()


def source_description(value):
    path, member = split_locator(value)
    if not member:
        return {'path':str(path),'format':path.suffix.lower().lstrip('.') or 'maildir'}
    result={'path':str(path),'format':member['kind']}
    if member['kind']=='mbox':
        result.update(byte_offset=member['start'],byte_length=member['length'])
    else:
        result.update(folder_path=' / '.join(member.get('folders',[])),message_index=member['index'])
    return result


def accepts_file(path, client):
    if client in ('coremail','eml','outlook','applemail','foxmail'):
        return str(path).lower().endswith(EXTENSIONS[client])
    p = Path(path)
    if client in ('thunderbird','maildir') and p.parent.name.lower() == 'tmp':
        return False
    if p.suffix.lower() in EXTENSIONS.get(client, ()):
        return True
    if client in ('thunderbird', 'maildir') and p.parent.name.lower() in ('cur', 'new'):
        return True
    # Thunderbird's default MBOX folders normally have no extension.
    return client in ('thunderbird', 'mbox') and not p.suffix and p.name.lower() not in ('msgfilterrules', 'popstate')


def _fingerprint(path):
    s = path.stat()
    return s.st_size, s.st_mtime_ns


def _is_header(data):
    end = re.search(rb'\r?\n\r?\n', data)
    if not end:
        return False
    header = data[:end.start()]
    return bool(re.search(rb'(?im)^(From|To|Subject|Message-ID|Date):', header))


def mbox_members(path, cancelled=None):
    """Find envelope boundaries without parsing messages or allocating a mailbox.

    Supports conventional mboxo/mboxrd envelopes, not mboxcl Content-Length
    records with unescaped envelope lines in the body.
    """
    path = Path(path)
    before = _fingerprint(path)
    if not before[0]:
        return []
    starts = []
    with path.open('rb') as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        position = 0
        while position >= 0:
            if cancelled and cancelled():
                from .inventory import ScanCancelled
                raise ScanCancelled()
            if data[position:position+5] == b'From ':
                end = data.find(b'\n', position, min(len(data), position+4096))
                if end >= 0 and _is_header(data[end+1:min(len(data), end+65537)]):
                    starts.append((position, end+1))
            next_line = data.find(b'\nFrom ', position+1)
            position = next_line+1 if next_line >= 0 else -1
        if not starts or starts[0][0] != 0:
            raise ValueError(f'不是支持的 MBOX 邮箱：{path.name}')
        result = [locator(path, 'mbox', start=body, length=(starts[i+1][0] if i+1<len(starts) else len(data))-body)
                  for i, (_, body) in enumerate(starts)]
    if before != _fingerprint(path):
        raise ValueError('MBOX 在扫描期间变化，请稍后重试或关闭邮件客户端')
    return result


def _pff():
    try:
        import pypff
    except ImportError:
        raise ValueError('读取 PST/OST 需要 libyal/libpff 的 pypff 原生模块；当前环境未安装。可先使用 Outlook MSG/EML。') from None
    if not callable(getattr(pypff, 'file', None)):
        raise ValueError('已安装的 pypff 不是 libyal/libpff 原生模块，无法读取 PST/OST')
    return pypff


def pst_members(path, cancelled=None):
    pff = _pff().file()
    result = []
    before = _fingerprint(path)
    try:
        pff.open(str(path))
        def visit(folder, route, labels):
            if cancelled and cancelled():
                from .inventory import ScanCancelled
                raise ScanCancelled()
            if len(route) > 64:
                raise ValueError('PST 文件夹层级超过 64 层')
            for i in range(folder.number_of_sub_messages):
                if cancelled and cancelled():
                    from .inventory import ScanCancelled
                    raise ScanCancelled()
                result.append(locator(path, 'pst', route=route, index=i, folders=labels))
            for i in range(folder.number_of_sub_folders):
                child = folder.get_sub_folder(i)
                visit(child, route+[i], labels+[child.name or f'文件夹 {i+1}'])
        visit(pff.get_root_folder(), [], [])
    finally:
        pff.close()
    if before != _fingerprint(path):
        raise ValueError('PST/OST 在扫描期间变化，请关闭客户端后重试')
    return result


def expand_containers(paths, client, cache_directory=None, cancelled=None, force=False):
    result, warnings = [], []
    for value in paths:
        if cancelled and cancelled():
            from .inventory import ScanCancelled
            raise ScanCancelled()
        path = Path(value)
        suffix = path.suffix.lower()
        container = suffix in ('.mbox', '.mbx', '.mbs', '.box', '.pst', '.ost') or (
            client in ('thunderbird', 'mbox') and not suffix and path.parent.name not in ('cur', 'new'))
        if not container:
            result.append(value)
            continue
        if suffix == '.box':
            with path.open('rb') as stream:
                if stream.read(5) != b'From ':
                    warnings.append(f'{path.name}：Foxmail 专有 BOX 尚不支持；不猜测其格式，请选择 EML/MBOX 数据。')
                    continue
        # Extensionless application support files are not mailboxes.
        if not suffix:
            with path.open('rb') as stream:
                if stream.read(5) != b'From ':
                    if client == 'mbox':
                        raise ValueError(f'不是支持的 MBOX 邮箱：{path.name}')
                    continue
        key = hashlib.sha256(os.path.normcase(str(path)).encode()).hexdigest()
        target = Path(cache_directory)/f'mailbox-{key}.json' if cache_directory else None
        stamp = list(_fingerprint(path))
        saved = None
        if target and not force:
            try:
                candidate = json.loads(target.read_text(encoding='utf-8'))
                if candidate.get('version') == 1 and candidate.get('stamp') == stamp:
                    entries = candidate['members']
                    if isinstance(entries, list) and all(isinstance(e,str) and split_locator(e)[0] == path for e in entries):
                        saved = entries
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if saved is None:
            saved = pst_members(path, cancelled) if suffix in ('.pst', '.ost') else mbox_members(path, cancelled)
            if target:
                target.parent.mkdir(parents=True, exist_ok=True)
                # Only an optimization; never write alongside the source mailbox.
                import tempfile
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=target.parent,delete=False) as stream:
                        temporary = Path(stream.name)
                        json.dump({'version':1,'stamp':stamp,'members':saved},stream,ensure_ascii=False)
                    os.replace(temporary,target)
                except OSError:
                    pass
                finally:
                    if temporary and temporary.exists():
                        try:temporary.unlink()
                        except OSError:pass
        result.extend(saved)
    return tuple(sorted(set(result))), warnings


def _canonical(message, seed):
    # MIME libraries generate random multipart boundaries otherwise; stable
    # conversion is essential for deduplication and attachment verification.
    for i, part in enumerate(message.walk()):
        if part.is_multipart():
            part.set_boundary('mailkb-'+hashlib.sha256((seed+':'+str(i)).encode()).hexdigest()[:40])
    return message.as_bytes(policy=policy.SMTP)


def read_msg(data):
    try:
        import extract_msg
    except ImportError:
        raise ValueError('MSG 解析依赖缺失，请安装 requirements.txt 中的 extract-msg') from None
    obj = extract_msg.openMsg(data)
    try:
        if not hasattr(obj, 'asEmailMessage'):
            raise ValueError('当前 MSG 类型不是支持的 Outlook 邮件（如日历或联系人）')
        message = obj.asEmailMessage()
        return _canonical(message, hashlib.sha256(data).hexdigest())
    finally:
        obj.close()


def _pff_bytes(path, member):
    pff = _pff().file()
    try:
        pff.open(str(path))
        folder = pff.get_root_folder()
        for index in member['route']:
            folder = folder.get_sub_folder(index)
        mail = folder.get_sub_message(member['index'])
        def text(value):
            return value.decode('utf-8','replace') if isinstance(value,bytes) else str(value or '')
        headers = text(mail.transport_headers).encode()
        message = BytesParser(policy=policy.default).parsebytes(headers+b'\r\n\r\n')
        # Retain original transport headers; synthesize only absent fields.
        if not message.get('Subject'):
            message['Subject'] = text(mail.subject)
        if not message.get('From'):
            message['From'] = text(getattr(mail,'sender_email_address','') or getattr(mail,'sender_name',''))
        if not message.get('Date'):
            dt = getattr(mail,'client_submit_time',None) or getattr(mail,'delivery_time',None)
            if dt:
                from email.utils import format_datetime
                message['Date'] = format_datetime(dt)
        for name in ('Content-Type','Content-Transfer-Encoding','Content-Disposition','MIME-Version'):
            if name in message:del message[name]
        plain, html = text(mail.plain_text_body), text(mail.html_body)
        message.set_content(plain or '')
        if html:message.add_alternative(html,subtype='html')
        total = len(plain.encode('utf8')) + len(html.encode('utf8'))
        for i in range(mail.number_of_attachments):
            a = mail.get_attachment(i)
            total += a.size
            if total > MAX_MESSAGE:
                raise ValueError('PST 附件超过单封读取上限')
            payload = a.read_buffer(a.size)
            message.add_attachment(payload,maintype='application',subtype='octet-stream',filename=a.name or f'attachment-{i}')
        raw = _canonical(message, str(member))
        if len(raw) > MAX_MESSAGE:
            raise ValueError('PST 转换后邮件超过 256 MiB')
        return raw
    finally:
        pff.close()


def read_special(path):
    """Return RFC bytes for adapted formats, None for the existing EML/Coremail path."""
    physical, member = split_locator(path)
    if member:
        before = _fingerprint(physical)
        if member['kind'] == 'mbox':
            start, size = member.get('start'), member.get('length')
            if type(start) is not int or type(size) is not int or start < 0 or not 0 < size <= MAX_MESSAGE:
                raise ValueError('MBOX 单封定位范围无效或超过 256 MiB')
            if start+size > before[0]:
                raise ValueError('MBOX 已压缩、变化或缺失，请重新同步')
            with physical.open('rb') as stream:
                stream.seek(start)
                raw = stream.read(size)
            # mboxrd escapes each body line starting with zero or more > + From.
            # Header bytes remain unchanged; use one stable newline convention.
            raw = re.sub(rb'(?m)^>(>*From )',rb'\1',raw)
            # Preserve significant body whitespace; only one mailbox separator
            # line is stripped, matching the conventional mbox container layer.
            if raw.endswith(b'\r\n\r\n'):raw=raw[:-2]
            elif raw.endswith(b'\n\n'):raw=raw[:-1]
        else:
            raw = _pff_bytes(physical,member)
        if before != _fingerprint(physical):
            raise ValueError('邮件容器读取时发生变化，请重新同步')
        return raw
    suffix = physical.suffix.lower()
    if suffix not in ('.msg','.emlx'):
        return None
    before = _fingerprint(physical)
    if before[0] > MAX_MESSAGE:
        raise ValueError('单封邮件超过 256 MiB')
    data = physical.read_bytes()
    if before != _fingerprint(physical):
        raise ValueError('邮件读取时发生变化，请重试')
    if suffix == '.msg':
        raw = read_msg(data)
        if len(raw) > MAX_MESSAGE:
            raise ValueError('MSG 转换后邮件超过 256 MiB')
        return raw
    count, separator, tail = data.partition(b'\n')
    if not separator or not count.strip().isdigit():
        raise ValueError('Apple Mail EMLX 缺少有效正文长度')
    size = int(count.strip())
    if not 0 < size <= len(tail):
        raise ValueError('Apple Mail EMLX 正文不完整')
    return tail[:size]
