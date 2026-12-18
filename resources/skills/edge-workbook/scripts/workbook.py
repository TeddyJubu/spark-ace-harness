"""An existing Excel workbook addressed the way Excel users address it: sheets, cells (B12), ranges
(A1:Z1, A:Z, 3:5). Every cell is a row of one SQL table, so finding cells is a query and changing
them is a query whose result says what to set; the model never writes openpyxl code (code written
by models edits real spreadsheets badly: SpreadsheetBench, under 1% for 7B models).

Plumbing a model gets wrong stays here: formula references are parsed (absolute, ranges, other
sheets), column widths are converted between Excel's character units and the stored value, and
formula results are recalculated after an edit."""
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
import time as time_module
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path

import duckdb
from openpyxl import load_workbook
from openpyxl.formula import Tokenizer
from openpyxl.utils import column_index_from_string, get_column_letter, range_boundaries
from openpyxl.worksheet.formula import ArrayFormula


VIEW_CELLS, QUERY_ROWS, LIST_SHOWN, CHANGES_SHOWN, MAX_REFS = 300, 50, 20, 10, 5_000_000
CELL = re.compile(r"^\$?([A-Za-z]{1,3})\$?(\d+)$")
COLUMNS = re.compile(r"^\$?([A-Za-z]{1,3}):\$?([A-Za-z]{1,3})$")
ROWS = re.compile(r"^\$?(\d+):\$?(\d+)$")
VOLATILE = re.compile(r"\b(NOW|TODAY|RAND|RANDBETWEEN|RANDARRAY)\s*\(", re.IGNORECASE)
AREA = re.compile(r"^\$?([A-Za-z]{1,3})\$?(\d+):\$?([A-Za-z]{1,3})\$?(\d+)$")


# ---------- reading ----------

def is_formula(value):
    return isinstance(value, ArrayFormula) or (isinstance(value, str) and value.startswith("="))


def formula_text(value):
    return value.text if isinstance(value, ArrayFormula) else value


def stored_cells(ws):
    """Cells that hold something, in row order. A sheet's dimension can end at row 534555 with a
    dozen cells in it; walking the grid would visit every empty row."""
    return sorted((cell for cell in ws._cells.values() if cell.value is not None), key=lambda c: (c.row, c.column))


def used_bounds(ws):
    cells = stored_cells(ws)
    if not cells:
        return None
    return (min(c.row for c in cells), min(c.column for c in cells), max(c.row for c in cells), max(c.column for c in cells))


def address(row, column):
    return f"{get_column_letter(column)}{row}"


def area(bounds):
    top, left, bottom, right = bounds
    return address(top, left) if (top, left) == (bottom, right) else f"{address(top, left)}:{address(bottom, right)}"


RECALC_CACHE_FILES = 20
RECALC_CACHE_BYTES = 200 * 1024 * 1024


def soffice():
    found = shutil.which("soffice") or shutil.which("soffice.exe")
    if found:
        return found
    mac = Path("/Applications/LibreOffice.app/Contents/MacOS/soffice")
    return str(mac) if mac.is_file() else None


def prune_cache(cache):
    """LRU cap for the recalc cache: at most 20 files and 200 MB (leak #13)."""
    try:
        entries = [(item, item.stat()) for item in cache.iterdir() if item.is_file() and item.suffix == ".xlsx"]
    except OSError:
        return
    entries.sort(key=lambda pair: pair[1].st_mtime, reverse=True)
    total = 0
    for index, (item, stat) in enumerate(entries):
        total += stat.st_size
        if index >= RECALC_CACHE_FILES or total > RECALC_CACHE_BYTES:
            try:
                item.unlink()
            except OSError:
                pass


def recalculated(file):
    """A copy of the workbook with every formula computed by LibreOffice, kept per content digest.
    A workbook saved by Excel carries its own results and is read as it is; one saved by a program
    (this skill's edit included) has none, and its formulas are worked out here."""
    with open(file, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()[:24]
    cache = Path(tempfile.gettempdir()) / "sparkaceharness-workbook-recalc"
    target = cache / f"{digest}.xlsx"
    if target.is_file():
        try:
            os_utime = time_module.time()
            target.touch()
        except OSError:
            pass
        return target
    office = soffice()
    if not office:
        raise ValueError(f"Formula results in {file.name} need recalculation. Install LibreOffice and retry.")
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        source = Path(temporary) / f"{digest}{file.suffix.lower()}"
        shutil.copyfile(file, source)
        profile = (Path(temporary) / "profile").resolve().as_uri()
        try:
            subprocess.run([office, "-env:UserInstallation=" + profile, "--headless", "--convert-to", "xlsx:Calc MS Excel 2007 XML",
                            "--outdir", temporary, str(source)], capture_output=True, text=True, check=True, timeout=600)
        except Exception as error:
            raise ValueError(f"LibreOffice recalculation failed for {file.name}: {str(error)[:200]}") from None
        produced = Path(temporary) / f"{digest}.xlsx"
        if not produced.is_file():
            raise ValueError("LibreOffice did not produce a result for " + file.name)
        shutil.move(produced, target)
    prune_cache(cache)
    return target


def stale(formulas, values):
    for ws in formulas.worksheets:
        for cell in stored_cells(ws):
            if is_formula(cell.value) and values[ws.title][cell.coordinate].value is None:
                return True
    return False


class Book:
    """The workbook with formulas (for editing and references) and with results (for values)."""

    def __init__(self, file):
        self.file = Path(file)
        if self.file.suffix.lower() not in (".xlsx", ".xlsm"):
            raise ValueError(f"{self.file.name} is not an Excel workbook (.xlsx/.xlsm)")
        self.formulas = load_workbook(self.file, keep_vba=self.file.suffix.lower() == ".xlsm")
        self.values = load_workbook(self.file, data_only=True)
        self.recalculated = False
        try:
            if stale(self.formulas, self.values):
                self.values.close()
                self.values = load_workbook(recalculated(self.file), data_only=True)
                self.recalculated = True
        except Exception:
            self.close()
            raise

    def close(self):
        for workbook in (getattr(self, "values", None), getattr(self, "formulas", None)):
            try:
                if workbook is not None:
                    workbook.close()
            except Exception:
                pass
        self.values = self.formulas = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def sheet(self, name):
        if name in self.formulas.sheetnames:
            return self.formulas[name]
        folded = {n.replace(" ", "").casefold(): n for n in self.formulas.sheetnames}
        if (key := str(name).replace(" ", "").casefold()) in folded:
            return self.formulas[folded[key]]
        raise ValueError(f"No sheet named {name!r}. Available sheets: {', '.join(self.formulas.sheetnames[:40])}" + (" and more" if len(self.formulas.sheetnames) > 40 else ""))

    def value(self, ws, coordinate):
        return self.values[ws.title][coordinate].value


def plain(value):
    """A value as Excel shows it: numbers to 15 significant digits, so a sum of cents reads
    2000000, not the 1999999.9999999884 that binary floating point adds up to."""
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, float) and math.isfinite(value):
        value = float(f"{value:.15g}")
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return int(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    return value


def split_value(value):
    """(number, text) of a cell result: numbers sum, everything else is text."""
    if isinstance(value, bool):
        return None, "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)) and not (isinstance(value, float) and math.isnan(value)):
        return value, None
    if value is None:
        return None, None
    return None, str(plain(value))


# ---------- references ----------

def operand_ranges(formula):
    """(sheet or None, reference) for each cell or range operand of a formula."""
    try:
        tokens = Tokenizer(formula).items
    except Exception:
        return []
    found = []
    for token in tokens:
        if token.type != "OPERAND" or token.subtype != "RANGE":
            continue
        text = token.value
        sheet = None
        if "!" in text:
            sheet, text = text.rsplit("!", 1)
            sheet = sheet.strip("'").replace("''", "'")
        found.append((sheet, text))
    return found


def expand(reference, bounds):
    """Cells of one reference, a whole column or row clipped to the referenced sheet's used cells."""
    text = reference.replace("$", "")
    if match := CELL.match(text):
        return [match.group(1).upper() + match.group(2)]
    if bounds is None:
        return []
    top, left, bottom, right = bounds
    if match := COLUMNS.match(text):
        first, last = sorted((column_index_from_string(match.group(1).upper()), column_index_from_string(match.group(2).upper())))
        return [address(r, c) for c in range(max(first, left), min(last, right) + 1) for r in range(top, bottom + 1)]
    if match := ROWS.match(text):
        first, last = sorted((int(match.group(1)), int(match.group(2))))
        return [address(r, c) for r in range(max(first, top), min(last, bottom) + 1) for c in range(left, right + 1)]
    if AREA.match(text):
        c1, r1, c2, r2 = range_boundaries(text.upper())
        return [address(r, c) for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)]
    return []  # a defined name or structured reference: not a cell address


def references(book, ws, formula, bounds_of):
    """Cells a formula uses, ranges expanded: same-sheet cells as B12, others as Sheet1!B12."""
    cells = []
    for sheet, reference in operand_ranges(formula):
        target = ws.title if sheet is None else sheet
        prefix = "" if target == ws.title else f"{target}!"
        cells.extend(prefix + cell for cell in expand(reference, bounds_of(target)))
    return list(dict.fromkeys(cells))


# ---------- the cells table ----------

def cell_rows(book):
    bounds = {}

    def bounds_of(name):
        if name not in bounds:
            bounds[name] = used_bounds(book.formulas[name]) if name in book.formulas.sheetnames else None
        return bounds[name]

    rows, total = [], 0
    for ws in book.formulas.worksheets:
        for cell in stored_cells(ws):
            written = cell.value
            formula = formula_text(written) if is_formula(written) else None
            number, text = split_value(book.value(ws, cell.coordinate) if formula else written)
            refs = references(book, ws, formula, bounds_of) if formula else []
            total += len(refs)
            if total > MAX_REFS:
                raise ValueError("Formula references exceed five million expanded cells. Query smaller ranges when selecting refs.")
            rows.append({"sheet": ws.title, "address": cell.coordinate, "row": cell.row, "col": cell.column_letter,
                         "col_no": cell.column, "number": number, "text": text, "formula": formula,
                         "format": cell.number_format, "refs": refs})
    return rows


def sheet_rows(book):
    rows = []
    for ws in book.formulas.worksheets:
        b = used_bounds(ws)
        rows.append({"sheet": ws.title, "hidden": ws.sheet_state != "visible", "protected": bool(ws.protection.sheet),
                     "used_range": area(b) if b else None, "last_cell": address(b[2], b[3]) if b else None,
                     "last_row": b[2] if b else 0, "last_col": get_column_letter(b[3]) if b else None})
    return rows


def connect(book):
    # No external file/network access from SQL: read_text('/etc/hosts') and friends stay refused.
    connection = duckdb.connect(config={"enable_external_access": False, "autoinstall_known_extensions": False,
                                        "autoload_known_extensions": False, "python_enable_replacements": False})
    cell_columns = ["sheet", "address", "row", "col", "col_no", "number", "text", "formula", "format", "refs"]
    sheet_columns = ["sheet", "hidden", "protected", "used_range", "last_cell", "last_row", "last_col"]
    connection.execute("CREATE TABLE cells (sheet VARCHAR, address VARCHAR, row BIGINT, col VARCHAR, col_no BIGINT, number DECIMAL(38,12), text VARCHAR, formula VARCHAR, format VARCHAR, refs VARCHAR[])")
    connection.execute("CREATE TABLE sheets (sheet VARCHAR, hidden BOOLEAN, protected BOOLEAN, used_range VARCHAR, last_cell VARCHAR, last_row BIGINT, last_col VARCHAR)")
    cells = [tuple(row.get(column) for column in cell_columns) for row in cell_rows(book)]
    if cells:
        connection.executemany(f"INSERT INTO cells VALUES ({','.join('?' for _ in cell_columns)})", cells)
    sheets = [tuple(row.get(column) for column in sheet_columns) for row in sheet_rows(book)]
    if sheets:
        connection.executemany(f"INSERT INTO sheets VALUES ({','.join('?' for _ in sheet_columns)})", sheets)
    return connection


SCHEMA_HINT = ("cells: one row per populated cell. Fields: sheet, address (e.g. B12), row, col (letter), col_no (index), number (numeric or calculated formula value), "
               "text, formula (NULL for non-formulas), format, and refs (expanded addresses, e.g. Sheet1!A1). "
               "sheets: sheet, hidden, protected, used_range, last_cell, last_row, last_col")


def unknown_name_hint(message):
    """A bare column letter or cell address in SQL reads as a column name; say what it is instead."""
    # Arithmetic on a letters column: col holds 'A', 'AA'; the number to compute with is col_no.
    if re.search(r"No function matches the given name and argument types '[%*/+-]\(VARCHAR", message):
        return "col is a column letter. Use col_no for arithmetic (A=1)."
    # refs is a list of addresses, so LIKE and the other text operators do not apply to it.
    if re.search(r"No function matches the given name and argument types '[^']*\(VARCHAR\[\]", message):
        return ("refs is a list of addresses. Use list_contains instead of LIKE, for example "
                "list_contains(refs, 'Q888') or list_contains(refs, 'Sheet1!A1').")
    match = re.search(r'column "([^"]+)" not found', message)
    if not match:
        return ""
    name = match.group(1)
    if CELL.match(name):
        return f"{name} is a cell address. Quote it as a string: address = '{name.upper()}'."
    if re.fullmatch(r"[A-Za-z]{1,3}", name):
        return (f"If {name} is a column, quote its letter: col = '{name.upper()}'. "
                f"Use numeric ranges with col_no (e.g. col_no BETWEEN 1 AND {column_index_from_string(name.upper())}). Letter comparisons sort alphabetically.")
    return ""


def run_select(connection, query):
    text = query.strip().rstrip(";")
    if not re.match(r"^(select|with)\b", text, re.IGNORECASE):
        raise ValueError("Use a single SELECT, optionally with WITH. " + SCHEMA_HINT)
    try:
        result = connection.execute(text)
    except duckdb.Error as error:
        message = str(error).splitlines()[0]
        raise ValueError(f"Invalid SQL: {message}. {unknown_name_hint(message)} {SCHEMA_HINT}") from None
    columns = [item[0] for item in result.description]
    return columns, result.fetchall()


def shown(value):
    if isinstance(value, list):
        return value[:LIST_SHOWN] + ([f"… {len(value)} total"] if len(value) > LIST_SHOWN else [])
    return plain(value)


# ---------- operations ----------

def view(file, base, sheet=None, cells=None):
    """No sheet: every sheet's state, used range and what it holds. A sheet: its regions and its
    top-left corner. A range: the cells as a grid, formulas with their results."""
    with Book(Path(base) / file) as book:
        return _view(book, sheet, cells)


def _view(book, sheet=None, cells=None):
    if sheet is None:
        return overview(book)
    ws = book.sheet(sheet)
    b = used_bounds(ws)
    if cells is None:
        result = sheet_summary(book, ws, b)
        if b:
            top, left, _, _ = b
            result["grid"] = grid(book, ws, (top, left, min(top + 9, b[2]), min(left + 7, b[3])))
        return result
    text = cells.replace("$", "").upper()
    if CELL.match(text):
        text = f"{text}:{text}"
    if COLUMNS.match(text) or ROWS.match(text):
        if b is None:
            raise ValueError(f"{ws.title} is empty")
        c1, r1, c2, r2 = range_boundaries(text)
        c1, c2 = c1 or b[1], c2 or b[3]
        r1, r2 = r1 or b[0], r2 or b[2]
    else:
        try:
            c1, r1, c2, r2 = range_boundaries(text)
        except ValueError:
            raise ValueError(f"Invalid range {cells!r}. Use B12, A1:H20, C:C, or 5:5.") from None
    if (r2 - r1 + 1) * (c2 - c1 + 1) > VIEW_CELLS:
        raise ValueError(f"{cells} covers {(r2 - r1 + 1) * (c2 - c1 + 1)} cells. Limit is {VIEW_CELLS}. Use a smaller range or workbook_query.")
    return {"sheet": ws.title, "range": area((r1, c1, r2, c2)), "grid": grid(book, ws, (r1, c1, r2, c2)),
            **({"recalculated": "Formula results recalculated"} if book.recalculated else {})}


def grid(book, ws, bounds):
    top, left, bottom, right = bounds
    lines = ["| | " + " | ".join(get_column_letter(c) for c in range(left, right + 1)) + " |",
             "|---|" + "---|" * (right - left + 1)]
    for r in range(top, bottom + 1):
        cells = []
        for c in range(left, right + 1):
            written = ws.cell(r, c).value if (r, c) in ws._cells else None
            if is_formula(written):
                result = book.value(ws, address(r, c))
                cells.append(f"{formula_text(written)} → {plain(result)}")
            else:
                cells.append("" if written is None else str(plain(written)))
        lines.append(f"| {r} | " + " | ".join(cell.replace("|", "\\|").replace("\n", " ") for cell in cells) + " |")
    return "\n".join(lines)


def sheet_summary(book, ws, b):
    numbers, texts, formulas = [], [], []
    for cell in stored_cells(ws):
        (formulas if is_formula(cell.value) else numbers if isinstance(cell.value, (int, float)) and not isinstance(cell.value, bool) else texts).append(cell)
    box = lambda cells: area((min(c.row for c in cells), min(c.column for c in cells), max(c.row for c in cells), max(c.column for c in cells))) if cells else None
    result = {"sheet": ws.title, "hidden": ws.sheet_state != "visible", "protected": bool(ws.protection.sheet),
              "used_range": area(b) if b else None, "last_cell": address(b[2], b[3]) if b else None,
              "numbers": {"count": len(numbers), "within": box(numbers)}, "formulas": {"count": len(formulas), "within": box(formulas)},
              "text_cells": {c.coordinate: str(c.value)[:60] for c in texts[:12]}}
    if len(texts) > 12:
        result["text_cells"]["…"] = f"{len(texts)} text cells total"
    if formulas:
        result["formula_samples"] = {c.coordinate: f"{formula_text(c.value)[:80]} → {plain(book.value(ws, c.coordinate))}" for c in formulas[:5]}
    return result


def overview(book):
    shown_sheets, empty = [], []
    for ws in book.formulas.worksheets:
        b = used_bounds(ws)
        if b is None or (b[0] == b[2] and b[1] == b[3] and not is_formula(ws.cell(b[0], b[1]).value) and ws.cell(b[0], b[1]).value in (None, "")):
            empty.append(ws.title)
            continue
        cells = stored_cells(ws)
        shown_sheets.append({"sheet": ws.title, "hidden": ws.sheet_state != "visible", "protected": bool(ws.protection.sheet),
                             "used_range": area(b), "last_cell": address(b[2], b[3]),
                             "numbers": sum(isinstance(c.value, (int, float)) and not isinstance(c.value, bool) for c in cells),
                             "texts": sum(isinstance(c.value, str) and not c.value.startswith("=") for c in cells),
                             "formulas": sum(is_formula(c.value) for c in cells)})
    result = {"file": book.file.name, "sheet_count": len(book.formulas.sheetnames), "sheets": shown_sheets,
              "next": "Use workbook_view with sheet and optional range (e.g. A1:H20), or workbook_query for filters and aggregates."}
    if empty:
        result["empty_sheets"] = empty if len(empty) <= 6 else f"{empty[0]} … {empty[-1]} ({len(empty)} empty sheets)"
    if book.recalculated:
        result["recalculated"] = "Formula results recalculated"
    return result


def query(file, base, sql):
    with Book(Path(base) / file) as book:
        with connect(book) as connection:
            columns, rows = run_select(connection, sql)
        result = {"columns": columns, "row_count": len(rows), "rows": [[shown(v) for v in row] for row in rows[:QUERY_ROWS]]}
        if len(rows) > QUERY_ROWS:
            result["more"] = (f"Showing the first {QUERY_ROWS} rows. row_count is the full count. Compute totals with SUM(number) and COUNT(*). "
                              "Pass this SELECT to workbook_edit to apply changes to all matching cells.")
        if book.recalculated:
            result["recalculated"] = "Formula results recalculated"
        return result


# ---------- editing ----------

# Maximum digit width in pixels of common default fonts at their usual sizes (Excel's column width
# unit is the width of one digit of the workbook's default font).
DIGIT_WIDTH = {("calibri", 11): 7, ("calibri", 10): 7, ("calibri", 12): 8, ("aptos narrow", 11): 7, ("aptos", 11): 7,
               ("arial", 10): 7, ("arial", 11): 8, ("等线", 11): 7, ("dengxian", 11): 7, ("宋体", 11): 7, ("simsun", 11): 7,
               ("宋体", 12): 8, ("simsun", 12): 8, ("微软雅黑", 11): 8, ("microsoft yahei", 11): 8, ("tahoma", 10): 7}


def digit_width(wb):
    font = wb._fonts[0]
    key = ((font.name or "").casefold(), int(round(font.sz or 11)))
    # Unknown fonts (macOS PingFang, custom themes) fall back to the common 7px digit width.
    return DIGIT_WIDTH.get(key, 7)


def stored_width(characters, mdw):
    """Excel's displayed width (characters) to the value stored in the file, padding included:
    a stored 14 is shown as 13.29 in Excel, and CELL("width") then says 13."""
    return math.trunc((characters * mdw + 5) / mdw * 256) / 256


def shown_width(stored, mdw):
    return round((stored * mdw - 5) / mdw, 2)


PROPERTIES = ("value", "format", "width", "height")
NUMBER = re.compile(r"^[-+]?\d+(\.\d+)?$")


def literal(text):
    """A Markdown table cell: empty clears, numbers are numbers, =… is a formula."""
    text = text.strip()
    if text == "" or text.upper() == "NULL":
        return None
    if NUMBER.match(text.replace(",", "")) and not (len(text) > 1 and text.startswith("0") and not text.startswith("0.")):
        number = float(text.replace(",", ""))
        return int(number) if number.is_integer() and "." not in text else number
    return text


def table_cells(line):
    line = line.strip().strip("|")
    return [cell.strip().replace("\\|", "|") for cell in re.split(r"(?<!\\)\|", line)]


def steps(spec, connection):
    """Each ```sql block or Markdown table of the spec is one step: rows of sheet, address and what
    to set there."""
    found, lines, index = [], spec.strip().splitlines(), 0
    while index < len(lines):
        line = lines[index].strip()
        if re.match(r"^```\s*sql\s*$", line, re.IGNORECASE):
            end = next((i for i in range(index + 1, len(lines)) if lines[i].strip().startswith("```")), None)
            if end is None:
                raise ValueError("The SQL block is unclosed. Add a closing fence on its own line.")
            sql = "\n".join(lines[index + 1:end])
            columns, rows = run_select(connection, sql)
            found.append({"source": "sql", "columns": [c.lower() for c in columns], "rows": rows})
            index = end + 1
            continue
        if line.startswith("|") and index + 1 < len(lines) and re.match(r"^\|?\s*:?-{3,}", lines[index + 1].strip()):
            columns = [c.lower() for c in table_cells(line)]
            rows, index = [], index + 2
            while index < len(lines) and lines[index].strip().startswith("|"):
                cells = table_cells(lines[index])
                rows.append(tuple(literal(c) for c in cells + [""] * (len(columns) - len(cells))))
                index += 1
            found.append({"source": "table", "columns": columns, "rows": rows})
            continue
        index += 1
    if not found:
        raise ValueError("Set spec to a fenced SQL query or a Markdown table. Return sheet, address, and value, format, width, or height.")
    for step in found:
        missing = [c for c in ("sheet", "address") if c not in step["columns"]]
        if missing:
            raise ValueError(f"Missing {', '.join(missing)}. Identify the sheet and address for each change. Use B12, A1:Z1, A:Z, or 3:5. Current columns: {step['columns']}.")
        if not any(c in PROPERTIES for c in step["columns"]):
            raise ValueError(f"Specify value, format, width, or height to update. Current columns: {step['columns']}.")
        unknown = [c for c in step["columns"] if c not in ("sheet", "address", *PROPERTIES)]
        if unknown:
            raise ValueError(f"Unknown result columns {unknown}. Use sheet, address, value, format, width, or height.")
    return found


def targets(ws, reference):
    """(row, column) cells of a cell, area, whole columns or whole rows (the used rows/columns)."""
    text = str(reference).replace("$", "").strip().upper()
    if match := CELL.match(text):
        return [(int(match.group(2)), column_index_from_string(match.group(1)))]
    b = used_bounds(ws) or (1, 1, 1, 1)
    if match := COLUMNS.match(text):
        first, last = sorted((column_index_from_string(match.group(1)), column_index_from_string(match.group(2))))
        return [(r, c) for c in range(first, last + 1) for r in range(b[0], b[2] + 1)]
    if match := ROWS.match(text):
        first, last = sorted((int(match.group(1)), int(match.group(2))))
        return [(r, c) for r in range(first, last + 1) for c in range(b[1], b[3] + 1)]
    if AREA.match(text):
        c1, r1, c2, r2 = range_boundaries(text)
        return [(r, c) for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)]
    raise ValueError(f"Invalid address {reference!r}. Use B12, A1:Z1, A:Z, or 3:5.")


def column_span(ws, reference):
    text = str(reference).replace("$", "").strip().upper()
    if match := COLUMNS.match(text):
        first, last = sorted((column_index_from_string(match.group(1)), column_index_from_string(match.group(2))))
    elif re.match(r"^[A-Z]{1,3}$", text):
        first = last = column_index_from_string(text)
    elif CELL.match(text) or AREA.match(text):
        first, _, last, _ = range_boundaries(text)
    else:
        raise ValueError(f"Use a column address for widths, e.g. A:Z or C. Got {reference!r}.")
    return range(first, last + 1)


def row_span(reference):
    text = str(reference).replace("$", "").strip().upper()
    if match := ROWS.match(text):
        first, last = sorted((int(match.group(1)), int(match.group(2))))
    elif text.isdigit():
        first = last = int(text)
    elif CELL.match(text) or AREA.match(text):
        _, first, _, last = range_boundaries(text)
    else:
        raise ValueError(f"Use a row address for heights, e.g. 3:5 or 7. Got {reference!r}.")
    return range(first, last + 1)


def kind_of(value):
    """What a cell held before the edit, in the words of the cells table."""
    if is_formula(value):
        return "formula"
    if value is None:
        return "empty"
    return "number" if isinstance(value, (int, float)) and not isinstance(value, bool) else "text"


def apply(book, step):
    columns = step["columns"]
    at = {name: columns.index(name) for name in columns}
    mdw = None
    changed = {"values": 0, "cleared": 0, "formats": 0, "widths": 0, "heights": 0}
    touched, kinds = {}, {}
    for row in step["rows"]:
        ws = book.sheet(row[at["sheet"]])
        reference = row[at["address"]]
        if reference is None:
            raise ValueError("address is blank. Specify a cell or range on each row.")
        cells = None
        if "value" in at or "format" in at:
            cells = targets(ws, reference)
            for r, c in cells:
                touched.setdefault(ws.title, []).append((r, c))
                cell = ws.cell(r, c)
                kind = kind_of(cell.value)
                kinds[kind] = kinds.get(kind, 0) + 1
                if "value" in at:
                    value = row[at["value"]]
                    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
                        value = int(value)
                    if value is None:
                        changed["cleared"] += cell.value is not None
                        cell.value = None
                    else:
                        cell.value = value
                        changed["values"] += 1
                if "format" in at and row[at["format"]] is not None:
                    cell.number_format = str(row[at["format"]])
                    changed["formats"] += 1
        if "width" in at and row[at["width"]] is not None:
            mdw = mdw or digit_width(book.formulas)
            for c in column_span(ws, reference):
                ws.column_dimensions[get_column_letter(c)].width = stored_width(float(row[at["width"]]), mdw)
                changed["widths"] += 1
        if "height" in at and row[at["height"]] is not None:
            for r in row_span(reference):
                ws.row_dimensions[r].height = float(row[at["height"]])
                changed["heights"] += 1
    report = {"rows": len(step["rows"]), **{k: v for k, v in changed.items() if v}}
    if kinds:
        report["cells"] = kinds
    if touched:
        report["where"] = {name: area((min(r for r, _ in cells), min(c for _, c in cells), max(r for r, _ in cells), max(c for _, c in cells)))
                           for name, cells in touched.items()}
    if not step["rows"]:
        report["note"] = "The query selected no cells. Check the WHERE clause."
    return report


def changed_results(after, before):
    """Formula cells (not written by this edit) whose result is different after it. Cells no other
    formula uses come first: they are where a chain of formulas ends, usually what the edit is for.
    Volatile formulas (NOW, TODAY, RAND) and the cells built on them change on every calculation
    whatever was edited, so they are left out."""
    changed = []
    for ws in after.formulas.worksheets:
        for cell in stored_cells(ws):
            key = (ws.title, cell.coordinate)
            if key in before and is_formula(cell.value) and (new := plain(after.value(ws, cell.coordinate))) != before[key]:
                changed.append((f"{ws.title}!{cell.coordinate}", before[key], new))
    if not changed:
        return None
    users, moving = {}, []
    for row in cell_rows(after):
        if not row["formula"]:
            continue
        name = f"{row['sheet']}!{row['address']}"
        if VOLATILE.search(row["formula"]):
            moving.append(name)
        for ref in row["refs"]:
            users.setdefault(ref if "!" in ref else f"{row['sheet']}!{ref}", []).append(name)
    volatile = set(moving)
    while moving:
        for user in users.get(moving.pop(), ()):
            if user not in volatile:
                volatile.add(user)
                moving.append(user)
    changed = sorted((item for item in changed if item[0] not in volatile), key=lambda item: item[0] in users)
    if not changed:
        return None
    lines = [f"{name}: {shown_result(old)} → {shown_result(new)}" for name, old, new in changed[:CHANGES_SHOWN]]
    return {"count": len(changed), "cells": lines + ([f"… {len(changed)} cells total"] if len(changed) > CHANGES_SHOWN else [])}


def shown_result(value):
    return "(empty)" if value is None else str(value)


def edit(file, base, spec):
    """Applies the spec's steps in order to the workbook itself, saves it and recalculates it."""
    path = Path(base) / file
    with Book(path) as book:
        reports = []
        with connect(book) as connection:
            planned = steps(spec, connection)
        results = {(ws.title, cell.coordinate): plain(book.value(ws, cell.coordinate))
                   for ws in book.formulas.worksheets for cell in stored_cells(ws) if is_formula(cell.value)}
        # Every step reads the workbook as it was before the edit: a later step that should see an
        # earlier one's change goes into a second edit call.
        for step in planned:
            reports.append(apply(book, step))
        if book.file.suffix.lower() == ".xlsm" and book.formulas.vba_archive is None:
            raise ValueError("Saving would lose unreadable macros")
        book.formulas.calculation.fullCalcOnLoad = True
        with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
            candidate = Path(temporary) / path.name
            book.formulas.save(candidate)
            # Validate and recalculate the candidate BEFORE replacing the original: a failed
            # recalculation (missing LibreOffice, formula error) leaves the file on disk untouched.
            with Book(candidate) as after:
                errors = []
                for ws in after.formulas.worksheets:
                    for cell in stored_cells(ws):
                        value = after.value(ws, cell.coordinate) if is_formula(cell.value) else None
                        if isinstance(value, str) and value.startswith("#"):
                            errors.append(f"{ws.title}!{cell.coordinate} {value}")
                changes = changed_results(after, results)
            candidate.replace(path)
    result = {"file": path.name, "steps": reports, "saved": "Saved and recalculated formulas"}
    if changes:
        result["changed_results"] = changes
    if errors:
        result["formula_errors"] = errors[:10] + ([f"… {len(errors)} total"] if len(errors) > 10 else [])
    return result
