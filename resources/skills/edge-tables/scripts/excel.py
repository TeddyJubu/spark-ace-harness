"""Markdown 生成可复核的 Excel：手写的表格、公式，以及 ```sql 块直接查出的整份数据。"""
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

from tabular import connect, load_tables, missing_tables, query_rows, soffice  # noqa: E402

FONT_NAME = "PingFang SC"


def render(spec, output, *, replace_existing=False):
    if output.exists() and not replace_existing:
        raise FileExistsError(str(output) + ". To replace this file, pass --replace explicitly.")
    if not isinstance(spec, dict):
        raise ValueError("Spreadsheet input must be a JSON object with a sheets array")
    sheets = spec["sheets"]
    if not isinstance(sheets, list) or not sheets:
        raise ValueError("sheets must be a nonempty array of worksheet objects")
    wb = Workbook()
    wb.remove(wb.active)
    formula_count = 0
    for sheet_index, sheet in enumerate(sheets):
        if not isinstance(sheet, dict):
            raise ValueError(f"sheets[{sheet_index}] must be a worksheet object")
        name = sheet["name"]
        if not isinstance(name, str) or not name or name.casefold() in [n.casefold() for n in wb.sheetnames] or len(name) > 31 or any(c in name for c in "[]:*?/\\"):
            raise ValueError(f"Invalid or duplicate worksheet name at sheets[{sheet_index}].name: {name!r}")
        headers = sheet["headers"]
        if not isinstance(headers, list) or not headers:
            raise ValueError(f"{name}.headers must be a nonempty array of strings")
        rows = sheet["rows"]
        if not isinstance(rows, list):
            raise ValueError(f"{name}.rows must be an array of rows with cells in header order")
        ws = wb.create_sheet(name)
        for col, header in enumerate(headers, 1):
            if not isinstance(header, str) or not header:
                raise ValueError("Headers must be nonempty text")
            cell = ws.cell(1, col, header)
            cell.data_type = "s"
        for row_index, row in enumerate(rows):
            if not isinstance(row, list):
                raise ValueError(f"{name}.rows[{row_index}] must be an array of cells, got {type(row).__name__}. "
                                 'Provide cells in header order, e.g. ["Project A", 7]. A row cannot be an object or string.')
            if len(row) != len(headers):
                raise ValueError(f"{name}.rows[{row_index}] has {len(row)} cells but there are {len(headers)} headers")
            for col, value in enumerate(row, 1):
                cell = ws.cell(ws.max_row + 1, col) if col == 1 else ws.cell(ws.max_row, col)
                if isinstance(value, dict):
                    if set(value) != {"formula"} or not value["formula"].startswith("="):
                        raise ValueError("Formula cells must use the format {formula: =...}")
                    cell.value = value["formula"]
                    formula_count += 1
                else:
                    cell.value = value
                    if isinstance(value, str):
                        cell.data_type = "s"
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = Font(name=FONT_NAME, bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="365F91")
        cell_formats = sheet.get("cell_formats", {})
        for index, header in enumerate(headers, 1):
            letter = get_column_letter(index)
            # Column width from the longest header or cell value (CJK counts double).
            def width_of(text):
                return sum(2 if ord(ch) > 0x2E80 else 1 for ch in str(text))
            longest = max([width_of(header)] + [width_of(row[index - 1]) for row in rows if index - 1 < len(row) and row[index - 1] is not None] or [0])
            ws.column_dimensions[letter].width = sheet.get("widths", {}).get(header, min(48, max(14, longest + 4)))
            for cells in ws.iter_rows(min_row=2, min_col=index, max_col=index):
                cell = cells[0]
                cell.font = Font(name=FONT_NAME)
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                cell.number_format = sheet.get("formats", {}).get(header, "General")
        # Per-cell formats (a percent cell keeps its own format; other cells in the column stay General).
        for coordinate, fmt in cell_formats.items():
            ws[coordinate].number_format = fmt
        for coordinate in sheet.get("highlight", []):
            ws[coordinate].fill = PatternFill("solid", fgColor="FFF2CC")
    if not wb.sheetnames:
        raise ValueError("At least one worksheet is required")
    output.parent.mkdir(parents=True, exist_ok=True)
    # LibreOffice computes formulas ahead so their results can be checked; most Windows and Mac users
    # do not have it, and then Excel computes them when the file is opened.
    office = soffice() if formula_count else None
    if formula_count and not office:
        wb.calculation.fullCalcOnLoad = True
    with TemporaryDirectory(dir=output.parent) as temporary:
        candidate = Path(temporary) / output.name
        wb.save(candidate)
        if office:
            # 独立用户配置与输出目录，不改标准技能或用户的 LibreOffice 宏。
            converted = Path(temporary) / "calculated"
            converted.mkdir()
            profile = (Path(temporary) / "profile").resolve().as_uri()
            subprocess.run([office, "-env:UserInstallation=" + profile, "--headless",
                            "--convert-to", "xlsx:Calc MS Excel 2007 XML", "--outdir",
                            str(converted.resolve()), str(candidate.resolve())],
                           capture_output=True, text=True, check=True, timeout=60)
            candidate = converted / output.name
            if not candidate.is_file():
                raise ValueError("LibreOffice returned no recalculated file")
        checked = load_workbook(candidate, data_only=False)
        values = None
        try:
            values = load_workbook(candidate, data_only=True)
            for ws in checked:
                for row in ws:
                    for cell in row:
                        cached = values[ws.title][cell.coordinate]
                        if cell.data_type == "e" or cached.data_type == "e":
                            raise ValueError("Excel error at " + ws.title + "!" + cell.coordinate)
                        if office and cell.data_type == "f" and cached.value is None:
                            raise ValueError("Formula has no cached result at " + ws.title + "!" + cell.coordinate)
            if checked.sheetnames != wb.sheetnames:
                raise ValueError("Worksheet names differed after reopening")
        finally:
            checked.close()
            if values is not None:
                values.close()
        candidate.replace(output)
    return {"file": str(output.resolve()), "sheets": wb.sheetnames, "formulas": formula_count,
            "validation": "Structure and formula checks passed. Verify the methodology against the sources." if office or not formula_count
            else "Structure checks passed. Excel will recalculate the formulas on open. Results are unverified."}


NUMBER = re.compile(r"^[-+]?(0|[1-9]\d*|[1-9]\d{0,2}(,\d{3})+)(\.\d+)?$")
PERCENT = re.compile(r"^[-+]?(0|[1-9]\d*)(\.\d+)?%$")
SEPARATOR = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?$")
INLINE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__|`([^`]*)`")


def table_cells(line):
    """Cells of one Markdown table row; `\\|` is a literal bar."""
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    cells = re.split(r"(?<!\\)\|", line)
    return [cell.strip().replace("\\|", "|") for cell in cells]


def cell_value(text):
    """Plain numbers become numbers (amounts can be summed in Excel); leading zeros, long IDs (over 10
    digits: phone and ID numbers, which Excel would also show in scientific notation) and dates stay text."""
    text = re.sub(r"<br\s*/?>", "\n", INLINE.sub(lambda m: next(g for g in m.groups() if g is not None), text))
    if text == "":
        return None, None
    if text.startswith("="):
        return {"formula": text}, None
    if NUMBER.match(text) and len(text.replace(",", "").split(".")[0].lstrip("-+")) <= 10:
        number = float(text.replace(",", ""))
        return (int(number) if number.is_integer() and "." not in text else number), None
    if PERCENT.match(text):
        return float(text[:-1]) / 100, "0.00%" if "." in text else "0%"
    return text, None


def render_markdown(text, output, *, base, data=None, replace_existing=False):
    """每个标题下的一张 Markdown 表格或一个 ```sql 块成为一个工作表，表名取它上方最近的标题；
    表格外的文字收进「说明」表。sql 块对 data 里的表执行，结果整份写入：一个 1.7B 模型手抄名单时
    只抄得下几行（ET-02 108 单中 91 单未关闭，交付表只列出 4 个）。"""
    sheets, notes, heading, current = [], [], None, None
    used = set()

    def sheet_name(base_name):
        base_name = re.sub(r"[\[\]:*?/\\]", " ", (base_name or "Sheet1")).strip()[:31] or "Sheet1"
        name, index = base_name, 2
        while name.casefold() in used:
            suffix = f" {index}"
            name, index = base_name[:31 - len(suffix)] + suffix, index + 1
        used.add(name.casefold())
        return name

    lines = text.strip().splitlines()
    if lines and re.match(r"^```(markdown|md)?\s*$", lines[0].strip()) and lines[-1].strip() == "```":
        lines = lines[1:-1]
    connection, tables = None, {}
    separator, query = None, None
    try:
        for number, raw in enumerate(lines, 1):
            line = raw.strip()
            if query is not None:
                if line.startswith("```"):
                    if not data:
                        raise missing_tables(text, base)
                    if connection is None:
                        connection = connect()
                        tables, _ = load_tables(connection, data, Path(base))
                    headers, _, rows = query_rows(connection, tables, "\n".join(query))
                    sheets.append({"name": sheet_name(heading), "headers": headers, "rows": rows, "formats": {}})
                    query = None
                else:
                    query.append(raw)
                continue
            if re.match(r"^```\s*sql\s*$", line, re.IGNORECASE):
                current, query = None, []
                continue
            if number == separator:
                continue
            if current is not None and line.startswith("|"):
                cells = table_cells(line)
                if len(cells) > len(current["headers"]):
                    raise ValueError(f"Line {number} has {len(cells)} cells, {len(cells) - len(current['headers'])} more than the header. "
                                     "Escape pipes within cells or add the missing headers.")
                values = [cell_value(cell) for cell in cells] + [(None, None)] * (len(current["headers"]) - len(cells))
                current["rows"].append([value for value, _ in values])
                row_number = len(current["rows"]) + 1
                for col, (_, fmt) in enumerate(values, 1):
                    if fmt:
                        current.setdefault("cell_formats", {})[f"{get_column_letter(col)}{row_number}"] = fmt
                continue
            current = None
            if line.startswith("|") and number < len(lines):
                next_line = lines[number].strip()
                has_sep = bool(SEPARATOR.match(next_line))
                headers = [INLINE.sub(lambda m: next(g for g in m.groups() if g is not None), cell) for cell in table_cells(line)]
                # Tolerate small-model Markdown tables that omit the `|---|---|` divider when the
                # next line is a pipe row with the exact same column count (>=2 columns).
                implicit_table = not has_sep and next_line.startswith("|") and len(headers) >= 2 and len(table_cells(next_line)) == len(headers) and all(headers)
                if has_sep or implicit_table:
                    if any(not header for header in headers):
                        raise ValueError(f"Line {number} has a blank header. Name every column.")
                    current = {"name": sheet_name(heading), "headers": headers, "rows": [], "formats": {}}
                    sheets.append(current)
                    if has_sep:
                        separator = number + 1
                    continue
            heading_match = re.match(r"^#{1,6}\s+(.+?)\s*#*$", line)
            if heading_match:
                heading = heading_match.group(1)
            elif line and not line.startswith("```") and heading:
                # Prose belongs in a notes sheet only when the model placed it under a heading;
                # stray lines outside any section never spawn a surprise 说明 tab (MT-01).
                notes.append(line)
    finally:
        if connection is not None:
            connection.close()
    if query is not None:
        raise ValueError("The SQL block is unclosed. Add a closing fence on its own line.")
    if not sheets:
        raise ValueError("No Markdown table or SQL block found. Use a level-two heading for the worksheet, followed by a Markdown table with headers and rows, "
                         "or a fenced SQL query under the worksheet heading.")
    if notes:
        sheets.append({"name": sheet_name("说明"), "headers": ["说明"], "rows": [[note] for note in notes], "formats": {}})
    result = render({"sheets": sheets}, Path(output), replace_existing=replace_existing)
    result["rows"] = {sheet["name"]: len(sheet["rows"]) for sheet in sheets}
    if connection is not None and getattr(connection, "notes", None):
        result["notes"] = list(connection.notes)
    return result
