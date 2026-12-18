"""按明确的结构化内容创建 Word；不负责生成或改写业务事实。"""
import argparse
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from tempfile import NamedTemporaryFile
from docx import Document
from docx.shared import Cm, Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def font(element, name):
    props = element.get_or_add_rPr()
    fonts = props.get_or_add_rFonts()
    for key in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn("w:" + key), name)
    for key in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(qn("w:" + key), None)


def new_document(name="PingFang SC", font_size=11):
    document = Document()
    for style in document.styles:
        if style.type in (1, 2):
            font(style.element, name)
    document.styles["Normal"].font.size = Pt(font_size)
    for section in document.sections:
        section.page_width, section.page_height = Cm(21), Cm(29.7)
        section.top_margin = section.bottom_margin = Cm(2.5)
        section.left_margin = section.right_margin = Cm(2.5)
        footer = section.footer.paragraphs[0]
        footer.alignment = 1
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        footer._p.append(field)
    return document


def drop_repeats(document, minimum=40):
    """Removes body paragraphs and tables that repeat an earlier one word for word, and repeated
    headings left with nothing under them. An office document never wants a long paragraph twice; in round
    3 of 20261119 three documents repeated whole sections (spec and files both carrying the text,
    part files containing each other), and the model ignored the warning. Table cells stay."""
    seen, removed, dropped_tables = set(), 0, 0
    for paragraph in list(document.paragraphs):
        text = paragraph.text.strip()
        if len(text) >= minimum and text in seen:
            paragraph._element.getparent().remove(paragraph._element)
            removed += 1
        elif len(text) >= minimum:
            seen.add(text)
    tables = set()
    for table in list(document.tables):
        cells = tuple(tuple(cell.text.strip() for cell in row.cells) for row in table.rows)
        if sum(len(text) for row in cells for text in row) < minimum // 2:
            continue
        if cells in tables:
            table._element.getparent().remove(table._element)
            removed += 1
            dropped_tables += 1
        tables.add(cells)
    headings = set()
    heading = lambda element: element.tag.endswith("}p") and any(style.get(qn("w:val"), "").lower().startswith("heading") for style in element.iter(qn("w:pStyle")))
    for element in list(document.element.body):
        if not heading(element):
            continue
        text = "".join(node.text or "" for node in element.iter(qn("w:t"))).strip()
        following = element.getnext()
        if text in headings and (following is None or heading(following) or following.tag.endswith("}sectPr")):
            element.getparent().remove(element)
            removed += 1
        headings.add(text)
    return removed, dropped_tables


def soffice():
    found = shutil.which("soffice") or shutil.which("soffice.exe")
    if found:
        return found
    mac = Path("/Applications/LibreOffice.app/Contents/MacOS/soffice")
    return str(mac) if mac.is_file() else None


def rendered_pages(docx, total_chars):
    """Rendered page count from LibreOffice + pypdf; a character estimate when LibreOffice is missing."""
    office = soffice()
    if office:
        try:
            from pypdf import PdfReader
            with tempfile.TemporaryDirectory() as temporary:
                profile = (Path(temporary) / "profile").resolve().as_uri()
                subprocess.run([office, "-env:UserInstallation=" + profile, "--headless", "--convert-to", "pdf",
                                "--outdir", temporary, str(docx)], capture_output=True, text=True, check=True, timeout=120)
                produced = Path(temporary) / (Path(docx).stem + ".pdf")
                if produced.is_file():
                    with open(produced, "rb") as stream:
                        return max(1, len(PdfReader(stream).pages))
        except Exception:
            pass
    return max(1, math.ceil(total_chars / 900))


def save_document(document, output, name, block_count, table_count, equation_count, deduplicate=False):
    removed, dropped_tables = (drop_repeats(document) if deduplicate else (0, 0))
    table_count -= dropped_tables
    for paragraph in document.paragraphs:
        for run in paragraph.runs:
            font(run._element, name)
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        font(run._element, name)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".docx", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        document.save(temporary)
        checked = Document(temporary)
        if len(checked.tables) != table_count:
            raise ValueError("Table count differed after reopening")
        if len(checked._element.xpath("//m:oMath")) != equation_count:
            raise ValueError("Equation count differed after reopening")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    result = {"file": str(output.resolve()), "blocks": block_count, "tables": len(checked.tables),
              "validation": "DOCX structure passed the reopen check. Verify the content and layout."}
    if removed:
        result["deduplicated"] = f"Removed {removed} repeated paragraphs or empty headings. Supply each passage once across spec and files."
    result["characters"] = characters(checked)
    result["pages"] = rendered_pages(output, result["characters"]["total_chars_incl_tables_and_spaces"])
    repeated = repeated_paragraphs(checked)
    if repeated:
        result["repeated"] = (f"{len(repeated)} long passages repeat (e.g. “{repeated[0][:30]}…”). "
                              "Remove duplicates and regenerate at the same output path.")
    return result


def characters(document, shown=40):
    """Character counts: body text without spaces (Word's 字数) plus a total that includes tables
    and spaces, because rubrics such as DOC-01's 330-character cap count the whole document."""
    total, sections = 0, []
    incl = 0
    for paragraph in document.paragraphs:
        incl += len(paragraph.text)
        size = len("".join(paragraph.text.split()))
        if paragraph.style.name.startswith(("Heading", "Title")):
            sections.append([paragraph.text.strip()[:30], 0])
        elif size:
            total += size
            if sections:
                sections[-1][1] += size
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                incl += len(cell.text)
    counted = {"全文": total, "total_chars_incl_tables_and_spaces": incl}
    if sections:
        counted["各节"] = sections[:shown]
    return counted


def repeated_paragraphs(document, minimum=40):
    """Long paragraphs that occur more than once: a section written twice (DOC-02 put the whole
    speech in its first part file and then wrote the other parts too)."""
    seen, repeated = set(), []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if len(text) < minimum:
            continue
        if text in seen and text not in repeated:
            repeated.append(text)
        seen.add(text)
    return repeated if len(repeated) >= 2 else []


def append_markdown_inline(paragraph, tokens, header=False):
    bold = italic = 0
    links = []
    for token in tokens:
        kind = token.type
        if kind == "strong_open":
            bold += 1
        elif kind == "strong_close":
            bold -= 1
        elif kind == "em_open":
            italic += 1
        elif kind == "em_close":
            italic -= 1
        elif kind == "link_open":
            links.append(token.attrGet("href"))
        elif kind == "link_close":
            paragraph.add_run(" (" + links.pop() + ")")
        elif kind in ("text", "code_inline", "softbreak"):
            run = paragraph.add_run(" " if kind == "softbreak" else token.content)
            run.bold = header or bool(bold)
            run.italic = bool(italic)
        elif kind == "hardbreak":
            paragraph.add_run().add_break()
        elif kind == "html_inline" and re.match(r"^<br\s*/?>$", (token.content or "").strip(), re.I):
            # edge-tables teaches <br> for line breaks; render it as a line break instead of failing.
            paragraph.add_run().add_break()
        else:
            raise ValueError("Unsupported Markdown inline element: " + kind)


def render_markdown(text, output, *, replace_existing=False, files=None, base=None, deduplicate=False):
    """按 CommonMark + GFM 表格语法解析；不猜测或修复不支持的内容。files 是按顺序拼接的 Markdown
    分节文件：长文档一次写完时 1.7B 模型会写不全（HR-02 六人评语只写出一人），一次写一节再合成，
    每一步的输出都短；它本来就习惯先 write 一份 .md 草稿。"""
    from markdown_it import MarkdownIt

    if files:
        text = "\n\n".join([(Path(base) / file).read_text(encoding="utf-8").strip() for file in files] + ([text.strip()] if text else []))
    if not text or not text.strip():
        raise ValueError("Specify spec or files: pass the body in spec or list the Markdown sections in files.")
    output = Path(output)
    if output.exists() and not replace_existing:
        raise FileExistsError(str(output) + ". To replace this file, pass --replace explicitly.")
    tokens = MarkdownIt("commonmark").enable("table").parse(text)
    if not tokens:
        raise ValueError("The Markdown body is empty")
    for token in tokens:
        unsupported = [t.type for t in [token, *(token.children or [])]
                       if t.type in ("image", "html_block", "html_inline")
                       and not (t.type == "html_inline" and re.match(r"^<br\s*/?>$", (t.content or "").strip(), re.I))]
        if unsupported:
            line = token.map[0] + 1 if token.map else "unknown"
            raise ValueError(f"Markdown line {line} uses unsupported {unsupported[0]}. Images and HTML are unsupported.")

    document = new_document()
    lists, items = [], []
    quote_depth = 0
    paragraph = table = row = None
    column = 0
    header = False
    table_count = 0

    def new_paragraph(style=None):
        paragraph = document.add_paragraph(style=style or ("Quote" if quote_depth else None))
        depth = len(lists) + quote_depth
        if depth:
            paragraph.paragraph_format.left_indent = Cm(0.6 * depth)
        if items and items[-1]["first"]:
            listing = lists[-1]
            marker = str(listing["next"]) + "." if listing["ordered"] else "•"
            paragraph.add_run(marker + " ")
            listing["next"] += 1
            items[-1]["first"] = False
        return paragraph

    for index, token in enumerate(tokens):
        kind = token.type
        if kind in ("paragraph_open", "heading_open"):
            paragraph = new_paragraph("Heading " + token.tag[1:] if kind == "heading_open" else None)
        elif kind in ("paragraph_close", "heading_close"):
            paragraph = None
        elif kind == "inline":
            append_markdown_inline(paragraph, token.children or [], header)
        elif kind in ("bullet_list_open", "ordered_list_open"):
            lists.append({"ordered": kind == "ordered_list_open", "next": token.attrGet("start") if token.attrGet("start") is not None else 1})
        elif kind in ("bullet_list_close", "ordered_list_close"):
            lists.pop()
        elif kind == "list_item_open":
            items.append({"first": True})
        elif kind == "list_item_close":
            if items[-1]["first"]:
                new_paragraph()
            items.pop()
        elif kind == "blockquote_open":
            quote_depth += 1
        elif kind == "blockquote_close":
            quote_depth -= 1
        elif kind in ("fence", "code_block"):
            new_paragraph().add_run(token.content.rstrip("\n"))
        elif kind == "hr":
            new_paragraph().add_run("────────────────")
        elif kind == "table_open":
            if lists or quote_depth:
                raise ValueError("Markdown tables must be standalone blocks outside lists and block quotes")
            # 列数来自解析器给出的表头单元格，不自行拆分管道符。
            end = next(i for i in range(index + 1, len(tokens)) if tokens[i].type == "thead_close")
            width = sum(t.type == "th_open" for t in tokens[index + 1:end])
            table = document.add_table(rows=0, cols=width)
            table.style = "Table Grid"
            table_count += 1
        elif kind == "table_close":
            table = None
            header = False
        elif kind == "tr_open":
            row = table.add_row()
            column = 0
        elif kind == "tr_close":
            if header:
                row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
            row = None
        elif kind in ("th_open", "td_open"):
            paragraph = row.cells[column].paragraphs[0]
            header = kind == "th_open"
            align = token.attrGet("style")
            if align:
                paragraph.alignment = {"text-align:left": 0, "text-align:center": 1, "text-align:right": 2}[align]
        elif kind in ("th_close", "td_close"):
            column += 1
            paragraph = None
        elif kind in ("thead_open", "thead_close", "tbody_open", "tbody_close"):
            pass
        else:
            raise ValueError("Unsupported Markdown block: " + kind)
    return save_document(document, output, "PingFang SC",
                         len(document.paragraphs) + table_count, table_count, 0, deduplicate=deduplicate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="UTF-8 input file")
    parser.add_argument("output", help="Output .docx path")
    parser.add_argument("--replace", action="store_true", help="Replace the output file after successful validation")
    args = parser.parse_args()
    content = Path(args.input).read_text(encoding="utf-8")
    result = render_markdown(content, args.output, replace_existing=args.replace)
    print(json.dumps(result, ensure_ascii=False))
