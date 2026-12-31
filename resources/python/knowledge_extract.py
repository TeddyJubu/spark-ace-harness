"""Thin document extraction and Office export helper using the managed Python runtime."""
import base64
import email
from email import policy
from email.utils import parsedate_to_datetime
import hashlib
import io
import json
import mailbox
import re
import sys
import zipfile
from pathlib import Path

MAX_ARCHIVE_UNCOMPRESSED = 80 << 20
MAX_FILE_BYTES = 24 << 20
MAX_CHARS = 500_000


def clean_text(text):
    return re.sub(r"[\x00-\x08\x0b-\x1f]", " ", text or "").strip()


def extract_bytes(suffix, raw):
    suffix = suffix.lower()
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MiB limit")
    if suffix in (".docx", ".xlsx", ".pptx"):
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            if sum(info.file_size for info in archive.infolist()) > MAX_ARCHIVE_UNCOMPRESSED:
                raise ValueError("Office archive uncompressed size exceeds safety limit")

    sections = []
    total_chars = 0

    def add(location, text):
        nonlocal total_chars
        cleaned = clean_text(text)
        if not cleaned:
            return
        if total_chars + len(cleaned) > MAX_CHARS:
            remaining = MAX_CHARS - total_chars
            if remaining > 0:
                sections.append({"location": location, "text": cleaned[:remaining]})
                total_chars = MAX_CHARS
            return
        sections.append({"location": location, "text": cleaned})
        total_chars += len(cleaned)

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw))
        for idx, page in enumerate(reader.pages, 1):
            add(f"p.{idx}", page.extract_text() or "")
            if total_chars >= MAX_CHARS:
                break
    elif suffix == ".docx":
        from docx import Document

        doc = Document(io.BytesIO(raw))
        for idx, para in enumerate(doc.paragraphs, 1):
            add(f"¶{idx}", para.text)
        for t_idx, table in enumerate(doc.tables, 1):
            for r_idx, row in enumerate(table.rows, 1):
                cells = [clean_text(cell.text) for cell in row.cells]
                if any(cells):
                    add(f"T{t_idx}·R{r_idx}", " | ".join(cells))
    elif suffix == ".xlsx":
        from openpyxl import load_workbook

        wb = load_workbook(io.BytesIO(raw), read_only=True, data_only=True, keep_links=False)
        try:
            for sheet in wb.worksheets:
                if (sheet.max_column or 0) > 512:
                    raise ValueError(f"Sheet {sheet.title} exceeds 512 columns")
                for r_idx, row in enumerate(sheet.iter_rows(values_only=True), 1):
                    if r_idx > 25000 or total_chars >= MAX_CHARS:
                        break
                    cells = [str(v).strip() if v is not None else "" for v in row]
                    if any(cells):
                        add(f"{sheet.title}·R{r_idx}", " | ".join(cells).strip(" |"))
        finally:
            wb.close()
    elif suffix == ".pptx":
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE

        def walk_shapes(shapes):
            lines = []
            for shape in shapes:
                if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                    lines.extend(walk_shapes(shape.shapes))
                elif shape.has_table:
                    for row in shape.table.rows:
                        cells = [clean_text(cell.text) for cell in row.cells]
                        if any(cells):
                            lines.append(" | ".join(cells))
                elif shape.has_text_frame:
                    txt = clean_text(shape.text)
                    if txt:
                        lines.append(txt)
            return lines

        prs = Presentation(io.BytesIO(raw))
        for s_idx, slide in enumerate(prs.slides, 1):
            lines = walk_shapes(slide.shapes)
            if lines:
                add(f"Slide {s_idx}", "\n".join(lines))
    elif suffix == ".eml":
        msg = email.message_from_bytes(raw, policy=policy.default)
        headers = []
        for field in ("Subject", "From", "To", "Cc", "Date"):
            val = msg.get(field)
            if val:
                headers.append(f"{field}: {val}")
        body_parts = []
        if msg.is_multipart():
            for part in msg.walk():
                disp = (part.get_content_disposition() or "").lower()
                ctype = part.get_content_type()
                if disp == "attachment":
                    fname = part.get_filename() or ""
                    ext = Path(fname).suffix.lower()
                    if ext in (".pdf", ".docx", ".xlsx", ".pptx", ".txt", ".md", ".csv"):
                        payload = part.get_payload(decode=True) or b""
                        if ext in (".txt", ".md", ".csv"):
                            add(f"Attachment:{fname}", payload.decode("utf-8", errors="replace"))
                        else:
                            try:
                                for sub in extract_bytes(ext, payload):
                                    add(f"Attachment:{fname} ({sub['location']})", sub["text"])
                            except Exception:
                                pass
                elif ctype == "text/plain":
                    payload = part.get_payload(decode=True)
                    if payload:
                        charset = part.get_content_charset() or "utf-8"
                        body_parts.append(payload.decode(charset, errors="replace"))
        else:
            payload = msg.get_payload(decode=True)
            if payload:
                charset = msg.get_content_charset() or "utf-8"
                body_parts.append(payload.decode(charset, errors="replace"))
        combined = "\n".join(headers) + ("\n\n" + "\n\n".join(body_parts) if body_parts else "")
        add("Email", combined)
    else:
        raise ValueError(f"Unsupported binary format: {suffix}")

    return sections


def handle_extract_mbox(params):
    """Extracts individual messages from standard RFC 4155 .mbox files using stdlib mailbox."""
    file_path = Path(params["path"])
    max_messages = int(params.get("limit") or 500)
    messages = []
    mbox = mailbox.mbox(str(file_path))
    try:
        for idx, raw_msg in enumerate(mbox):
            if idx >= max_messages:
                break
            raw_bytes = raw_msg.as_bytes()
            msg = email.message_from_bytes(raw_bytes, policy=policy.default)
            subject = clean_text(str(msg.get("Subject") or f"邮件 #{idx + 1}"))[:200]
            sender = clean_text(str(msg.get("From") or ""))[:240]
            to = clean_text(str(msg.get("To") or ""))
            cc = clean_text(str(msg.get("Cc") or ""))
            recipients = "; ".join([x for x in (to, cc) if x])[:600]
            date_raw = str(msg.get("Date") or "")
            sent_at = 0
            if date_raw:
                try:
                    sent_at = int(parsedate_to_datetime(date_raw).timestamp() * 1000)
                except Exception:
                    sent_at = 0
            msg_id = clean_text(str(msg.get("Message-ID") or "")).strip("<>").lower()
            in_reply = clean_text(str(msg.get("In-Reply-To") or "")).strip("<>").lower()
            refs = clean_text(str(msg.get("References") or "")).lower()
            sections = extract_bytes(".eml", raw_bytes)
            if not sections:
                continue
            messages.append({
                "index": idx + 1,
                "title": subject,
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "sizeBytes": len(raw_bytes),
                "sections": sections,
                "mailMeta": {
                    "messageId": msg_id,
                    "inReplyTo": in_reply,
                    "references": refs,
                    "subject": subject,
                    "sender": sender,
                    "recipients": recipients,
                    "sentAt": sent_at,
                },
            })
    finally:
        mbox.close()
    return {"messages": messages}


def handle_extract(params):
    results = []
    for item in params.get("files", []):
        file_path = Path(item["path"])
        try:
            raw = file_path.read_bytes()
            sections = extract_bytes(file_path.suffix, raw)
            results.append({"path": str(file_path), "ok": True, "sections": sections})
        except Exception as exc:
            results.append({"path": str(file_path), "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return {"results": results}


def handle_export_docx(params):
    from docx import Document
    from docx.shared import Pt, RGBColor

    is_en = params.get("lang") == "en"
    title = params.get("title") or ("Knowledge Brief" if is_en else "知识库简报")
    question = params.get("question") or ""
    answer = params.get("answer") or ""
    citations = params.get("citations") or []

    doc = Document()
    heading = doc.add_heading(title, level=1)
    for run in heading.runs:
        run.font.color.rgb = RGBColor(0x16, 0x24, 0x3E)

    if question:
        p = doc.add_paragraph()
        r = p.add_run("Question: " if is_en else "检索问题：")
        r.bold = True
        p.add_run(question)

    doc.add_heading("Key Findings" if is_en else "核心结论", level=2)
    for line in answer.splitlines():
        text = line.strip()
        if not text:
            continue
        if text.startswith(("- ", "* ", "• ")):
            doc.add_paragraph(text[2:].strip(), style="List Bullet")
        else:
            doc.add_paragraph(text)

    if citations:
        doc.add_heading("Sources & Excerpts" if is_en else "参考来源与原文依据", level=2)
        table = doc.add_table(rows=1, cols=4)
        table.style = "Table Grid"
        headers = ["#", "Document", "Location", "Excerpt"] if is_en else ["编号", "来源文件", "定位", "原文摘录"]
        for idx, h in enumerate(headers):
            cell = table.rows[0].cells[idx]
            cell.text = h
            for para in cell.paragraphs:
                for run in para.runs:
                    run.bold = True
                    run.font.size = Pt(9.5)
        for idx, cit in enumerate(citations, 1):
            row = table.add_row().cells
            row[0].text = f"[{idx}]"
            row[1].text = str(cit.get("title") or "")
            row[2].text = str(cit.get("location") or "")
            row[3].text = str(cit.get("snippet") or cit.get("text") or "")[:400]

    buf = io.BytesIO()
    doc.save(buf)
    return {"content": base64.b64encode(buf.getvalue()).decode("ascii")}


def handle_export_xlsx(params):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    is_en = params.get("lang") == "en"
    title = params.get("title") or ("Knowledge Ledger" if is_en else "知识库台账")
    question = params.get("question") or ""
    answer = params.get("answer") or ""
    citations = params.get("citations") or []

    wb = Workbook()
    ws_summary = wb.active
    ws_summary.title = "Summary" if is_en else "结论摘要"
    header_fill = PatternFill(start_color="E8EEF7", end_color="E8EEF7", fill_type="solid")
    bold_font = Font(bold=True, size=11)

    ws_summary["A1"] = "Title" if is_en else "标题"
    ws_summary["B1"] = title
    ws_summary["A2"] = "Question" if is_en else "问题"
    ws_summary["B2"] = question
    ws_summary["A3"] = "Answer" if is_en else "回答"
    ws_summary["B3"] = answer
    for row_idx in (1, 2, 3):
        ws_summary.cell(row=row_idx, column=1).font = bold_font
        ws_summary.cell(row=row_idx, column=1).fill = header_fill
        ws_summary.cell(row=row_idx, column=2).alignment = Alignment(wrap_text=True, vertical="top")
    ws_summary.column_dimensions["A"].width = 14
    ws_summary.column_dimensions["B"].width = 88

    table = params.get("table")
    if isinstance(table, dict) and table.get("columns") and table.get("rows"):
        ws_stats = wb.create_sheet("Daily Metrics" if is_en else "逐日统计")
        cols = [str(c) for c in table["columns"]]
        ws_stats.append(cols)
        for col_idx in range(1, len(cols) + 1):
            cell = ws_stats.cell(row=1, column=col_idx)
            cell.font = bold_font
            cell.fill = header_fill
        for row in table["rows"]:
            ws_stats.append([row.get(c, "") if isinstance(row, dict) else v for c, v in zip(cols, row if isinstance(row, list) else cols)])
        for col_idx in range(1, len(cols) + 1):
            col_letter = ws_stats.cell(row=1, column=col_idx).column_letter
            ws_stats.column_dimensions[col_letter].width = 16 if col_idx > 1 else 14

    ws_refs = wb.create_sheet("Sources" if is_en else "原文溯源")
    headers = ["#", "Source", "File", "Location", "Excerpt"] if is_en else ["编号", "资料来源", "文件名", "定位", "原文片段"]
    ws_refs.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws_refs.cell(row=1, column=col_idx)
        cell.font = bold_font
        cell.fill = header_fill
    for idx, cit in enumerate(citations, 1):
        ws_refs.append([
            f"[{idx}]",
            str(cit.get("sourceName") or ""),
            str(cit.get("title") or ""),
            str(cit.get("location") or ""),
            str(cit.get("text") or cit.get("snippet") or "")[:1200],
        ])
    for row in ws_refs.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for col, width in (("A", 8), ("B", 20), ("C", 30), ("D", 16), ("E", 72)):
        ws_refs.column_dimensions[col].width = width

    buf = io.BytesIO()
    wb.save(buf)
    return {"content": base64.b64encode(buf.getvalue()).decode("ascii")}


def main():
    payload = json.loads(sys.stdin.read() or "{}")
    op = payload.get("op")
    params = payload.get("params") or {}
    if op == "extract":
        out = handle_extract(params)
    elif op == "extract_mbox":
        out = handle_extract_mbox(params)
    elif op == "export_docx":
        out = handle_export_docx(params)
    elif op == "export_xlsx":
        out = handle_export_xlsx(params)
    else:
        raise ValueError(f"Unknown op: {op}")
    sys.stdout.write(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
