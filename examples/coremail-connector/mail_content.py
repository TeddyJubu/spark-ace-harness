"""Offline parsing helpers. Mail parts never become files or network requests."""
from email import policy
from email.parser import BytesParser
from email.utils import parsedate_to_datetime, parseaddr
from html.parser import HTMLParser
from pathlib import PurePosixPath
import re


class VisibleText(HTMLParser):
    hidden = {'script', 'style', 'noscript', 'template', 'svg', 'iframe', 'head', 'object'}
    blocks = {'p', 'h1', 'h2', 'h3', 'h4', 'li', 'div', 'tr', 'br', 'section', 'article'}

    def __init__(self):
        super().__init__()
        self.ignored = []
        self.parts = []
        self.in_title = False
        self.title = []

    def handle_starttag(self, tag, attrs):
        if tag == 'title' and self.ignored in ([], ['head']):
            self.in_title = True
            return
        if tag == 'body' and self.ignored == ['head']:
            self.ignored.clear()
        if tag in self.hidden:
            self.ignored.append(tag)
        if not self.ignored and tag in self.blocks:
            self.parts.append('\n')

    def handle_endtag(self, tag):
        if tag in ('title', 'head'):
            self.in_title = False
        if self.ignored and self.ignored[-1] == tag:
            self.ignored.pop()
        if not self.ignored and tag in self.blocks:
            self.parts.append('\n')

    def handle_data(self, data):
        if self.in_title and self.ignored in ([], ['head']):
            self.title.append(data)
        elif not self.ignored:
            self.parts.append(data)


def html_text(html):
    reader = VisibleText()
    reader.feed(html)
    reader.close()
    body = '\n'.join(line.strip() for line in ''.join(reader.parts).splitlines() if line.strip())
    title = ''.join(reader.title).strip()
    if title and body and not body.startswith(title):
        return title + '\n' + body
    return body


def mail_parts(raw, parse, formats, stats):
    mail = BytesParser(policy=policy.default).parsebytes(raw)
    # Some exported multipart messages contain an unquoted equals sign in the boundary.
    if not mail.is_multipart() and mail.get_content_maintype() == 'multipart' and mail.defects:
        repaired = re.sub(rb'(?im)(\bboundary\s*=\s*)(---=_CM_[^;\r\n" \t]+)', rb'\1"\2"',
                          raw.replace(b'\r\r\n', b'\r\n'))
        alternative = BytesParser(policy=policy.default).parsebytes(repaired)
        if alternative.is_multipart():
            mail = alternative
    try:
        sent = parsedate_to_datetime(str(mail.get('Date','')))
        if sent.tzinfo is not None:
            stats['sent'] = int(sent.timestamp())
    except (ValueError, TypeError, OverflowError, IndexError, OSError):
        pass
    subject = str(mail.get('Subject', ''))
    body = mail.get_body(preferencelist=('plain', 'html'))
    content = ''
    if body:
        try:
            content = body.get_content()
            if body.get_content_subtype() == 'html':
                content = html_text(content)
        except (UnicodeError, LookupError, ValueError):
            stats['failed'] += 1
    stats['empty'] = int(not content.strip())
    sender,address=parseaddr(str(mail.get('From','')))
    identifiers=lambda value: re.findall(r'<[^<>\s]{1,500}>',str(value))
    ids=identifiers(mail.get('Message-ID',''))
    parents=identifiers(mail.get('References',''))+identifiers(mail.get('In-Reply-To',''))
    own=re.split(r'(?im)^\s*(?:>{1,}|[-—]{2,}\s*(?:原始邮件|原邮件|回复的邮件信息|original message)|发件人\s*[:：]|from\s*:|on .{1,250} wrote:|.{1,150}写道[:：])',content,1)[0]
    stats['header']={'subject':subject[:350],'sender':sender[:150],'address':address.lower()[:320],
                     'message':ids[0] if ids else '', 'parents':parents[-40:], 'own':own.strip()[:4000]}
    yield 'EML', subject + '\n' + content
    taken = 0
    for number, part in enumerate(mail.walk()):
        if part is body or not (part.get_filename() or part.get_content_disposition() == 'attachment'):
            continue
        try:
            name = str(part.get_filename() or '').replace('\\', '/').split('/')[-1]
            name = re.sub(r'[\x00-\x1f\u202a-\u202e\u2066-\u2069]', '', name)[:180]
            file = PurePosixPath(name)
            if file.suffix.lower() not in formats - {'.eml'} or taken >= 30 or part.is_multipart():
                raise ValueError('unsupported')
            taken += 1
            data = part.get_payload(decode=True)
            if not data or len(data) > 12 << 20:
                raise ValueError('size')
            count = 0
            rows = []
            for locator, text in parse(file, data, stats):
                count += len(text)
                if count > 250_000:
                    raise ValueError('size')
                if text.strip():
                    rows.append((f'附件 #{number} · {name} · {locator}', text))
            if not rows:
                raise ValueError('empty')
        except Exception:
            stats['failed'] += 1
            continue
        stats['attachments'] += 1
        yield from rows


# Extract complete quotes and label them conservatively. Dates are mentions, not deadlines.
CATEGORIES = [
    ('风险', r'风险|阻塞|延期|延误|故障|缺失|逾期|投诉|受阻|待解决|risk\b|delay|blocked'),
    ('待办', r'待办|截止|跟进|负责人|责任人|需[要补]?[完提交]|还需|尚未|计划|请于|todo\b|due\b|follow.up|action item'),
    ('决策', r'决定|决议|确认|同意|批准|通过|approved|decided|agreed'),
    ('进展', r'完成|已交付|上线|进度|验收|completed|progress|delivered'),
]
DATE = re.compile(r'(?:(?:19|20)\d\d\s*[年./-]\s*)?\d{1,2}\s*[月./-]\s*\d{1,2}(?:\s*日)?')
OWNER = re.compile(r'(?:责任人|负责人|经办人|owner)\s*(?:为|是|[：:])?\s*([\w·\-]{2,20})(?=[，,。；;、|\s]|$)', re.I)


def extract(hits):
    cards, seen = [], set()
    for n, hit in enumerate(hits, 1):
        selected = []
        for line in re.split(r'(?<=[。！？；!?])|(?<=\.)\s+|[\n\r]+', hit['body']):
            text = line.strip()
            if len(text) < 3 or text in seen:
                continue
            category = next((k for k, pattern in CATEGORIES if re.search(pattern, text, re.I)), '摘录')
            owner, date = OWNER.search(text), DATE.search(text)
            selected.append(dict(ref=n, kind=category, text=text, owner=owner[1] if owner else '',
                                 date=date[0] if date else ''))
            seen.add(text)
        selected.sort(key=lambda r: r['kind'] == '摘录')
        cards.extend(selected[:4])
    return cards
