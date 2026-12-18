"""读取本地资料原文：每段带引用位置，可按字面词检索、按字符预算分页。"""
import argparse
import csv
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from docx import Document
from docx.text.paragraph import Paragraph
from openpyxl import load_workbook
from pypdf import PdfReader

_PPT_NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}


_A = _PPT_NS["a"]


def _extract_xml_lines(xml_bytes):
    root = ET.fromstring(xml_bytes)
    lines = []

    def table_lines(tbl):
        for tr in tbl.findall(f"{{{_A}}}tr"):
            cells = []
            for tc in tr.findall(f"{{{_A}}}tc"):
                paras = []
                for p in tc.findall(f".//{{{_A}}}p"):
                    t = "".join(n.text or "" for n in p.findall(f".//{{{_A}}}t")).strip()
                    if t:
                        paras.append(t)
                cells.append(" / ".join(paras))
            if any(cells):
                lines.append(" | ".join(cells))

    def walk(element):
        # Document order: paragraphs and tables appear in the order the slide author placed them.
        for child in element:
            if child.tag == f"{{{_A}}}tbl":
                table_lines(child)
            elif child.tag == f"{{{_A}}}p":
                t = "".join(n.text or "" for n in child.findall(f".//{{{_A}}}t")).strip()
                if t:
                    lines.append(t)
            else:
                walk(child)

    walk(root)
    return lines


def decode_text(file):
    """UTF-8 first; then GB18030, which Excel and Notepad on Chinese Windows write by default."""
    data = file.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("gb18030")


def serial(value):
    return value.isoformat() if hasattr(value, "isoformat") else value


def extract(file, warnings=None):
    file = Path(file)
    suffix = file.suffix.lower()
    blocks = []
    if suffix == ".docx":
        doc = Document(file)
        for index, block in enumerate(doc.iter_inner_content(), 1):
            if isinstance(block, Paragraph):
                blocks.append({"locator": f"body/{index}", "type": "paragraph", "style": block.style.name, "text": block.text})
            else:
                for row_index, row in enumerate(block.rows, 1):
                    blocks.append({"locator": f"body/{index}/row/{row_index}", "type": "table-row",
                                   "values": [cell.text for cell in row.cells], "text": " | ".join(cell.text for cell in row.cells)})
        for index, section in enumerate(doc.sections, 1):
            for name in ("header", "footer"):
                for pos, paragraph in enumerate(getattr(section, name).paragraphs, 1):
                    blocks.append({"locator": f"section/{index}/{name}/{pos}", "type": name, "text": paragraph.text})
    elif suffix in (".xlsx", ".xlsm"):
        wb = load_workbook(file, data_only=False, read_only=True)
        cached = load_workbook(file, data_only=True, read_only=True)
        try:
            for sheet in wb:
                values = cached[sheet.title]
                # A blank cell stays in the row text as an empty field: dropped, every later value moved
                # one column left and a missing score read as the next column's (HR-01, 20261120).
                # Blank cells are never printed as literal （空） (SKL-03: the model copied it into deliverables).
                span = None
                for row_index, (row, cached_row) in enumerate(zip(sheet.iter_rows(), values.iter_rows()), 1):
                    row = list(row)
                    cached_cells = list(cached_row)
                    filled = [i for i, c in enumerate(row) if c.value is not None]
                    if not filled:
                        continue
                    span = span or (filled[0], filled[-1] + 1)   # the first row with values sets the columns
                    cells, texts = [], []
                    for index, c in enumerate(row):
                        if c.value is None:
                            continue
                        cached_value = cached_cells[index].value if index < len(cached_cells) and c.data_type == "f" else None
                        cells.append({"cell": c.coordinate, "value": serial(c.value), "type": c.data_type,
                                      "format": c.number_format, "cached": serial(cached_value)})
                    for index in range(min(span[0], filled[0]), max(span[1], filled[-1] + 1)):
                        c = row[index] if index < len(row) else None
                        if c is None or c.value is None:
                            texts.append("")
                        elif c.data_type == "f":
                            cached_value = cached_cells[index].value if index < len(cached_cells) else None
                            # Show the saved result beside the formula: read-tool prints only block.text.
                            texts.append(str(serial(c.value)) if cached_value is None else f"{serial(c.value)} = {serial(cached_value)}")
                        else:
                            texts.append(str(serial(c.value)))
                    blocks.append({"locator": f"{sheet.title}!{row_index}", "type": "sheet-row", "cells": cells,
                                   "text": " | ".join(texts)})
        finally:
            wb.close()
            cached.close()
    elif suffix in (".csv", ".tsv"):
        for index, row in enumerate(csv.reader(io.StringIO(decode_text(file), newline=""), delimiter="\t" if suffix == ".tsv" else ","), 1):
            blocks.append({"locator": f"row/{index}", "type": "row", "values": row, "text": " | ".join(value for value in row)})
    elif suffix == ".pdf":
        with open(file, "rb") as stream:
            for index, page in enumerate(PdfReader(stream).pages, 1):
                try:
                    text = page.extract_text()
                except Exception:
                    text = ""
                if not text or not text.strip():
                    # A blank cover page is skipped with a warning instead of failing the whole document.
                    if warnings is not None:
                        warnings.append(f"{file.name} page {index} has no extractable text; skipped.")
                    continue
                blocks.append({"locator": f"page/{index}", "type": "page", "text": text})
    elif suffix == ".pptx":
        with zipfile.ZipFile(file) as zf:
            slides = sorted(
                (int(m.group(1)), name)
                for name in zf.namelist()
                if (m := re.fullmatch(r"ppt/slides/slide(\d+)\.xml", name))
            )
            if not slides:
                raise ValueError(f"{file} contains no readable slides")
            for num, slide_name in slides:
                slide_lines = _extract_xml_lines(zf.read(slide_name))
                if slide_lines:
                    blocks.append({"locator": f"slide/{num}", "type": "slide", "text": "\n".join(slide_lines)})
                notes_name = f"ppt/notesSlides/notesSlide{num}.xml"
                if notes_name in zf.namelist():
                    notes_lines = _extract_xml_lines(zf.read(notes_name))
                    if notes_lines:
                        blocks.append({"locator": f"slide/{num}/notes", "type": "slide-notes", "text": "\n".join(notes_lines)})
    elif suffix in (".txt", ".log", ".md", ".json"):
        for index, line in enumerate(decode_text(file).splitlines(), 1):
            blocks.append({"locator": f"line/{index}", "type": "line", "text": line})
    else:
        raise ValueError("Unsupported source format: " + str(file))
    return blocks


def read(file, terms=None, offset=0, char_offset=0, max_chars=8000):
    """One file's blocks in order, each with its locator. Pages by a character budget: a block
    longer than the budget comes in fragments (next_char_offset)."""
    if file.is_symlink() or not file.is_file():
        raise ValueError(f"{file.name} is not a readable regular file")
    warnings = []
    matches = [block for block in extract(file, warnings)
               if not terms or all(term.casefold() in block["text"].casefold() for term in terms)]
    if not 0 <= offset <= len(matches) or char_offset < 0 or not 1000 <= max_chars <= 50000:
        raise ValueError("Invalid pagination offset or character budget")
    selected, used, position = [], 0, offset
    while position < len(matches):
        block = matches[position]
        encoded = json.dumps(block, ensure_ascii=False)
        if char_offset >= len(encoded):
            raise ValueError("char_offset is out of range")
        room = max_chars - used
        if len(encoded) - char_offset > room:
            if selected:
                break
            chunk = encoded[char_offset:char_offset + room]
            selected.append({"locator": block["locator"], "fragment": chunk, "char_offset": char_offset, "total_chars": len(encoded)})
            return page(file, matches, offset, position, char_offset + len(chunk), selected)
        selected.append({"locator": block["locator"], "fragment": encoded[char_offset:], "char_offset": char_offset,
                         "total_chars": len(encoded)} if char_offset else block)
        used += len(encoded) - char_offset
        char_offset = 0
        position += 1
    result = page(file, matches, offset, position if position < len(matches) else None, 0, selected)
    if warnings:
        result["warnings"] = warnings
    return result


def page(file, matches, offset, next_offset, next_char_offset, blocks):
    return {"file": file.name, "total_blocks": len(matches), "offset": offset,
            "next_offset": next_offset, "next_char_offset": next_char_offset, "blocks": blocks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--terms", nargs="+")
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(read(Path(args.file), args.terms, args.offset), ensure_ascii=False, indent=2))
