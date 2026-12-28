"""Optional read-only Coremail local mail connector for SparkACEHarness Knowledge Library.

Protocol (JSON over stdin -> stdout):
  {"op": "discover", "params": {}}
  {"op": "list",     "params": {"scope": {...}}}
  {"op": "extract",  "params": {"scope": {...}}}
"""
from email import policy
from email.parser import BytesParser
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from coremail_catalog import resolve_scope
from mail_content import html_text
from mail_sources import discover, unpack_mail


def _check_root(p):
    target = Path(p).resolve()
    if not target.exists():
        raise ValueError(f"Path not found: {target}")
    return target


def _linked(p):
    try:
        return Path(p).is_symlink() or Path(p).stat(follow_symlinks=False).st_nlink > 1
    except OSError:
        return True


def _extract_raw_mail(raw_bytes, rel_path, folder_label):
    unpacked = unpack_mail(raw_bytes)
    msg = BytesParser(policy=policy.default).parsebytes(unpacked)
    subject = str(msg.get("Subject") or Path(rel_path).stem).strip()[:200]
    sender = str(msg.get("From") or "").strip()[:240]
    to = str(msg.get("To") or "").strip()
    cc = str(msg.get("Cc") or "").strip()
    recipients = "; ".join(x for x in (to, cc) if x)[:600]
    sent_at = 0
    if msg.get("Date"):
        try:
            sent_at = int(parsedate_to_datetime(str(msg.get("Date"))).timestamp() * 1000)
        except Exception:
            sent_at = 0
    body_part = msg.get_body(preferencelist=("plain", "html"))
    body = ""
    if body_part:
        try:
            body = body_part.get_content()
            if body_part.get_content_subtype() == "html":
                body = html_text(body)
        except Exception:
            body = ""
    header_lines = [
        f"主题：{subject}" if subject else "",
        f"发件人：{sender}" if sender else "",
        f"收件人：{to}" if to else "",
        f"抄送：{cc}" if cc else "",
        f"日期：{msg.get('Date')}" if msg.get("Date") else "",
    ]
    sections = []
    hdr = "\n".join(x for x in header_lines if x)
    if hdr:
        sections.append({"location": "邮件头", "text": hdr})
    if body.strip():
        sections.append({"location": "邮件正文", "text": body.strip()})
    return {
        "relPath": rel_path,
        "title": subject,
        "ext": ".eml",
        "sizeBytes": len(unpacked),
        "mtimeMs": sent_at,
        "sha256": hashlib.sha256(unpacked).hexdigest(),
        "sections": sections,
        "mailMeta": {
            "messageId": str(msg.get("Message-ID") or "").strip("<>").lower(),
            "inReplyTo": str(msg.get("In-Reply-To") or "").strip("<>").lower(),
            "references": str(msg.get("References") or "").lower(),
            "subject": subject,
            "sender": sender,
            "recipients": recipients,
            "sentAt": sent_at,
            "folder": folder_label,
        },
    }


def handle_discover(params):
    data_dir = Path(os.environ.get("SPARKACEHARNESS_HOME") or (Path.home() / ".sparkaceharness")) / "knowledge"
    res = discover("coremail", params.get("hint") or "", data_dir, _check_root, _linked, logical=True)
    scopes = []
    for cat in res.get("catalogs", []):
        account = cat.get("account") or cat.get("name") or "Coremail"
        for node in cat.get("folders", []):
            scopes.append({
                "id": f"{account}:{node.get('id')}",
                "account": account,
                "label": f"{account} / {node.get('path') or node.get('name')}",
                "count": node.get("count", 0),
                "scope": {"account": cat.get("accountDir"), "folderId": node.get("id"), "label": node.get("path") or node.get("name")},
            })
    return {"scopes": scopes, "warnings": res.get("warnings", [])}


def handle_list(params):
    return handle_discover(params)


def handle_extract(params):
    scope = params.get("scope") or {}
    data_dir = Path(os.environ.get("SPARKACEHARNESS_HOME") or (Path.home() / ".sparkaceharness")) / "knowledge"
    files = resolve_scope(scope, data_dir, _check_root, _linked)
    documents = []
    label = str(scope.get("label") or "Coremail")
    for idx, fpath in enumerate(files[:2000]):
        p = Path(fpath)
        try:
            raw = p.read_bytes()
            doc = _extract_raw_mail(raw, f"{label}/{p.name}", label)
            if doc["sections"]:
                documents.append(doc)
        except Exception:
            continue
    return {"documents": documents}


def main():
    req = json.loads(sys.stdin.read() or "{}")
    op = req.get("op")
    params = req.get("params") or {}
    if op == "discover":
        out = handle_discover(params)
    elif op == "list":
        out = handle_list(params)
    elif op == "extract":
        out = handle_extract(params)
    else:
        raise ValueError(f"Unknown connector op: {op}")
    sys.stdout.write(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
