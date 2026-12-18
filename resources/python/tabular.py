"""Tables for skill operations: CSV/TSV files, workbook sheets and earlier calculation results
loaded into DuckDB under the names the model sees (sheet name, file name), and read-only SELECTs
over them. Shared by every edge skill that lets the model write a query instead of copying rows."""
import csv
import io
import json
import math
import re
import shutil
import subprocess
import tempfile
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
import duckdb
from openpyxl import load_workbook


def soffice():
    """LibreOffice executable: PATH first, then the macOS application bundle."""
    found = shutil.which("soffice") or shutil.which("soffice.exe")
    if found:
        return found
    mac = Path("/Applications/LibreOffice.app/Contents/MacOS/soffice")
    return str(mac) if mac.is_file() else None


def recalculate_file(file):
    """A LibreOffice-recalculated copy of a workbook, or None when LibreOffice is unavailable."""
    office = soffice()
    if not office:
        return None
    directory = Path(tempfile.mkdtemp(prefix="sparkaceharness-tabular-"))
    source = directory / file.name
    shutil.copyfile(file, source)
    profile = (directory / "profile").resolve().as_uri()
    out = directory / "out"
    out.mkdir()
    try:
        subprocess.run([office, "-env:UserInstallation=" + profile, "--headless", "--convert-to", "xlsx:Calc MS Excel 2007 XML",
                        "--outdir", str(out), str(source)], capture_output=True, text=True, check=True, timeout=120)
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        return None
    produced = out / (source.stem + ".xlsx")
    return (produced, lambda: shutil.rmtree(directory, ignore_errors=True)) if produced.is_file() else (shutil.rmtree(directory, ignore_errors=True) or None)


def decode_text(file):
    """UTF-8 first; then GB18030, which Excel and Notepad on Chinese Windows write by default."""
    data = file.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("gb18030")


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def result_rows(file):
    """A previous calculation result reused as a table, column types kept; or a file list written
    by files_scan (path, bytes, modified per file), so a plan can join it to a registry."""
    try:
        document = json.loads(file.read_text(encoding="utf-8"))
        if isinstance(document.get("files"), list) and "sheets" not in document:
            files = [item for item in document["files"] if isinstance(item, dict)]
            headers = list(dict.fromkeys(key for item in files for key in item))
            return headers, [[item.get(key) for key in headers] for item in files], ["BIGINT" if key == "bytes" else "VARCHAR" for key in headers]
        sheet = document["sheets"][0]
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        raise ValueError(f"{file.name} is not result JSON. JSON input must come from calculate or files_scan.")
    headers, rows = sheet["headers"], sheet["rows"]
    if len({h.casefold() for h in headers}) != len(headers):
        raise ValueError(f"{file.name} has duplicate result columns")
    return headers, rows, document.get("types") or ["VARCHAR"] * len(headers)


def sheet_names(file):
    wb = load_workbook(file, data_only=False, read_only=True)
    try:
        return wb.sheetnames
    finally:
        wb.close()


def source_rows(file, sheet=None, _recalc_retry=False):
    """Header and text rows of one CSV/TSV file or workbook sheet, plus the _source column.
    Read the way people keep tables, not the way a database would: formulas give the values Excel
    saved, a title or note row above the header is skipped, a table of bare numbers has no header,
    empty or repeated column names are named, and rows shorter or longer than the header are padded."""
    suffix = file.suffix.lower()
    if suffix in (".csv", ".tsv"):
        values = list(csv.reader(io.StringIO(decode_text(file), newline=""), delimiter="\t" if suffix == ".tsv" else ","))
    elif suffix in (".xlsx", ".xlsm"):
        wb = load_workbook(file, data_only=True, read_only=True)
        formulas = load_workbook(file, data_only=False, read_only=True)
        try:
            values = []
            uncached = None
            for number, (row, source) in enumerate(zip(wb[sheet].iter_rows(), formulas[sheet].iter_rows()), 1):
                for cell, written in zip(row, source):
                    # A workbook written by a program and never opened in Excel has no saved results.
                    if written.data_type == "f" and cell.value is None:
                        uncached = f"{sheet}!{written.coordinate}"
                        break
                if uncached:
                    break
                values.append([cell.value for cell in row])
        finally:
            wb.close()
            formulas.close()
        if uncached:
            # Recalculate with LibreOffice before dropping the sheet (TAB-03).
            if not _recalc_retry:
                recalculated = recalculate_file(file)
                if recalculated:
                    produced, cleanup = recalculated
                    try:
                        return source_rows(produced, sheet, _recalc_retry=True)
                    finally:
                        cleanup()
            raise ValueError(f"{file.name} {uncached} has no cached result. Open and save it in Excel, or provide the values.")
    else:
        raise ValueError(f"{file.name} is not a spreadsheet. Use CSV, TSV, XLSX, XLSM, or JSON from calculate or files_scan. Use read for Word, PDF, and text.")
    filled = lambda row: sum(value is not None and str(value).strip() != "" for value in row)
    # Column names are words. 求和.xlsx (20261202) was bare numbers: its "1" was skipped as a title and
    # "2 | 5" became the column names, so SUM left out 1, 2 and 5.
    worded = lambda row: any(isinstance(value, str) and value.strip() and not NUMBER.fullmatch(value.strip()) for value in row)
    if not any(filled(row) for row in values):
        raise ValueError(f"{file.name} {sheet or ''} has no rows")
    # The header is the first row about as full as the fullest of the first rows.
    widest = max(filled(row) for row in values[:10])
    start = next(index for index, row in enumerate(values[:10]) if filled(row) >= max(1, widest * 0.6))
    if worded(values[start]):
        header, first = values[start], start + 1
    else:
        # No header: the data starts below the last title or note line above it; columns are 列1, 列2.
        header, first = [], max((index + 1 for index, row in enumerate(values[:start]) if worded(row)), default=0)
    width = max(len(row) for row in values[min(start, first):])
    names, seen = [], {"_source"}
    for index in range(width):
        raw = header[index] if index < len(header) else None
        name = str(raw).strip().replace("\n", " ") if raw is not None and str(raw).strip() else f"列{index + 1}"
        unique, n = name, 2
        while unique.casefold() in seen:
            unique, n = f"{name}_{n}", n + 1
        seen.add(unique.casefold())
        names.append(unique)

    def text(value):
        # An empty cell is NULL whether it came from a workbook or a CSV, so `IS NULL` means the same;
        # a whitespace-only cell is empty too (TAB-01).
        if value is None or value == "" or (isinstance(value, str) and not value.strip()):
            return None
        return value.isoformat() if isinstance(value, (datetime, date)) else str(value)
    rows = []
    for index, row in enumerate(values[first:], first + 1):
        if not filled(row):
            continue
        cells = list(row) + [None] * (width - len(row))
        rows.append([text(v) for v in cells] + [f"{file.name}:{sheet or ''}:{index}"])
    return names + ["_source"], rows


class Connection:
    """A per-query context around a DuckDB connection: the workbook alias map and notes live and die
    with it instead of in module globals shared across calls (leak #12)."""

    def __init__(self, raw):
        self.raw = raw
        self.workbooks = {}
        self.notes = []

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def close(self):
        self.raw.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_tables(connection, data, base):
    """Every table in the data files, named as the model sees them in inspect: a workbook sheet by
    its sheet name (and by the file name when it is the only sheet), a CSV/TSV or calculate result
    by its file name. The 1.7B model mixed up declared source names, sheet names and file names in
    SQL (QA-01, HR-01), so there is nothing to declare. A table whose names are all shared with
    another file's table is called file_sheet."""
    planned = []
    for item in data:
        path = (base / item).resolve(strict=True)
        if path.suffix.lower() in (".xlsx", ".xlsm"):
            names = sheet_names(path)
            planned += [(path, name, [name] + ([path.stem, path.name] if len(names) == 1 else [])) for name in names]
        else:
            planned.append((path, None, [path.stem, path.name]))
    counts = {}
    for _, _, names in planned:
        for name in {n.casefold() for n in names}:
            counts[name] = counts.get(name, 0) + 1
    tables, provenance = {}, []
    connection.workbooks = {}
    for path, sheet, names in planned:
        if path.suffix.lower() == ".json":
            headers, rows, types = result_rows(path)
        else:
            try:
                headers, rows = source_rows(path, sheet)
            except ValueError as error:
                provenance.append({"file": path.name, "sheet": sheet, "problem": str(error)})
                continue
            types, rows = typed(headers, rows)
        # 绩效.xlsx whose one sheet is 绩效: the sheet and the file stem are one name, one table.
        unique, seen = [], set()
        for n in names:
            if counts[n.casefold()] == 1 and n.casefold() not in seen:
                seen.add(n.casefold())
                unique.append(n)
        name = unique[0] if unique else f"{path.stem}_{sheet}"
        if sheet is not None and len(names) == 1:
            for key in (path.name.casefold(), path.stem.casefold()):
                connection.workbooks.setdefault(key, []).append(name)
        connection.execute(f"CREATE TABLE {quote(name)} ({', '.join(quote(h) + ' ' + t for h, t in zip(headers, types))})")
        if rows:
            connection.executemany(f"INSERT INTO {quote(name)} VALUES ({','.join('?' for _ in headers)})", rows)
        for alias in unique[1:]:
            connection.execute(f"CREATE VIEW {quote(alias)} AS SELECT * FROM {quote(name)}")
        tables[name] = [f"{h} {t}" for h, t in zip(headers, types)]
        provenance.append({"table": name, "file": path.name, "sheet": sheet, "rows": len(rows)})
    return tables, provenance


NUMBER = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][-+]?\d+)?")


def typed(headers, rows):
    """Column types for source rows that arrive as text: a column whose every value is a plain
    number is a number, so SUM(完成量) and 完成量 < 计划量 work without CAST (QA-02: the first
    calculate failed and the model left for Python). Leading zeros (编号 001), percent signs,
    thousands separators and mixed columns stay text; the model decides what those mean."""
    types = []
    for index, header in enumerate(headers):
        values = [row[index] for row in rows if row[index] is not None]
        if header == "_source" or not values or not all(NUMBER.fullmatch(value) for value in values):
            types.append("VARCHAR")
        elif all("." not in value and "e" not in value.lower() for value in values):
            # 16+ digit IDs (bank/card/ID numbers) stay lossless text; Excel and DOUBLE lose digits.
            types.append("BIGINT" if all(len(value.lstrip("-")) <= 15 for value in values) else "VARCHAR")
        else:
            types.append("DOUBLE")
    cast = {"BIGINT": int, "DOUBLE": float}
    converted = [[cast[t](v) if v is not None and t in cast else v for v, t in zip(row, types)] for row in rows]
    return types, converted


TABLE_FILES = (".xlsx", ".xlsm", ".csv", ".tsv")
REFERENCE = re.compile(r"\b(?:FROM|JOIN)\s+(?:\"((?:[^\"]|\"\")+)\"|([^\s,;()\"]+))", re.I)
CTE = re.compile(r"(?:\bWITH|,)\s*(?:RECURSIVE\s+)?(?:\"((?:[^\"]|\"\")+)\"|([^\s,;()\"]+))\s+AS\s*\(", re.I)


FILE_REFERENCE = re.compile(r"(\b(?:FROM|JOIN)\s+)(?:'((?:[^']|'')+)'|\"((?:[^\"]|\"\")+)\"|([^\s,;()\"']*[/\\][^\s,;()\"']*))", re.I)


def file_references(query):
    """FROM 'inputs/图片登记.csv' or FROM inputs/台账.xlsx: a file path where a table belongs reads
    as that file's table (PC-02, 5090 round, was refused while the hint listed the same file).
    DuckDB would read a quoted path itself, which external access forbids; the name alone is a
    table the workspace already loads."""
    def table(match):
        single, double, bare = match.group(2), match.group(3), match.group(4)
        written = (single or "").replace("''", "'") or (double or "").replace('""', '"') or bare
        if double is not None and not re.search(r"[/\\]", written):
            return match.group(0)
        return match.group(1) + quote(re.split(r"[/\\]", written)[-1])
    return FILE_REFERENCE.sub(table, query)


def sql_text(text):
    """The SQL in a parameter: the ```sql blocks of a Markdown spec, or the text itself."""
    blocks = re.findall(r"```\s*sql\s*\n(.*?)\n\s*```", text, re.S | re.I)
    return file_references("\n".join(blocks) if blocks or "```" in text else text)


def table_names(file):
    """The names a file's tables are queried by (see load_tables): sheets, and the file name with or
    without its extension (QA-01 wrote FROM 区县事项.csv three times)."""
    if file.suffix.lower() in (".xlsx", ".xlsm"):
        names = sheet_names(file)
        return names + ([file.stem, file.name] if len(names) == 1 else [])
    return [file.stem, file.name]


def is_table_json(file):
    """A calculate result or files_scan list, the JSON files usable as tables."""
    try:
        if file.stat().st_size > 20_000_000:
            return False
        document = json.loads(file.read_text(encoding="utf-8"))
        return isinstance(document, dict) and ("sheets" in document or isinstance(document.get("files"), list))
    except (OSError, ValueError):
        return False


def discover(text, cwd, given=()):
    """The data files a query needs, found in the workspace by the table names it uses. The model
    writes FROM 工单 and is not asked to also list the file: `sql 块需要 data` was the most frequent
    skill error, and ET-02 dropped a correct query after it. Files it listed are kept."""
    # CTE names stay in: a CTE may be named like the table it reads, and names no file holds add nothing.
    wanted = {(a or b).replace('""', '"').casefold() for a, b in REFERENCE.findall(sql_text(text))}
    files = list(dict.fromkeys(given))
    for item in files:
        path = (cwd / item).resolve()
        if path.suffix.lower() in TABLE_FILES and path.exists():
            wanted -= {name.casefold() for name in table_names(path)}
        elif path.suffix.lower() == ".json":
            wanted.discard(path.stem.casefold())
    if not wanted:
        return files
    candidates = []
    for path in sorted(cwd.rglob("*")):
        relative = path.relative_to(cwd)
        if len(relative.parts) > 5 or any(part.startswith(".") for part in relative.parts):
            continue
        # A template folder holds forms to fill in, not the data a bare table name means (TAB-04).
        if len(relative.parts) > 1 and relative.parts[0] == "inputs" and relative.parts[1] == "模板":
            continue
        try:
            if path.suffix.lower() in TABLE_FILES:
                # A workbook's file name finds it even with several sheets: loaded, the query's
                # error then says which sheets it holds (OF-02, round 3, retried FROM 工单与交接.xlsx).
                names = {name.casefold() for name in table_names(path)} | {path.name.casefold(), path.stem.casefold()}
            elif path.suffix.lower() == ".json" and path.stem.casefold() in wanted and is_table_json(path):
                names = {path.stem.casefold(), path.name.casefold()}
            else:
                continue
        except Exception:
            continue
        candidates.append((relative.parts[0] == "output", len(relative.parts), relative.as_posix(), names))
    for name in sorted(wanted):
        found = sorted(c for c in candidates if name in c[3])
        if found and found[0][2] not in files:
            files.append(found[0][2])
    return files


def workbook_hint(wanted, sheets_by_file):
    """For a FROM that names a workbook with several sheets: which sheets it holds."""
    hints = []
    for name in wanted:
        sheets = sheets_by_file.get(name.casefold())
        if sheets:
            hints.append(f"{name} is a file with {len(sheets)} sheets: {', '.join(sheets)}. Use a worksheet name after FROM.")
    return "；".join(hints)


def missing_tables(text, base):
    """The refusal when a query's tables are in no workspace file: what exists instead."""
    wanted = sorted({a or b for a, b in REFERENCE.findall(sql_text(text))} - {a or b for a, b in CTE.findall(sql_text(text))})
    names, workbooks = [], {}
    for path in sorted(Path(base).rglob("*")):
        relative = path.relative_to(base)
        if len(relative.parts) > 1 and relative.parts[0] == "inputs" and relative.parts[1] == "模板":
            continue
        if len(relative.parts) <= 5 and not any(p.startswith(".") for p in relative.parts) and path.suffix.lower() in TABLE_FILES:
            try:
                tables = sheet_names(path) if path.suffix.lower() in (".xlsx", ".xlsm") else [path.stem]
            except Exception:
                continue
            names += [f"{name}（{relative.as_posix()}）" for name in tables]
            if len(tables) > 1:
                workbooks[path.name.casefold()] = workbooks[path.stem.casefold()] = tables
    hint = workbook_hint(wanted, workbooks)
    return ValueError(f"SQL tables {', '.join(wanted) or '(no FROM clause)'} were not found in the workspace. {hint + '. ' if hint else ''}Available tables: {', '.join(names[:30]) or 'no spreadsheet files'}")


def connect():
    return Connection(duckdb.connect(config={"enable_external_access": False, "autoinstall_known_extensions": False,
                                             "autoload_known_extensions": False, "python_enable_replacements": False}))


def query_rows(connection, tables, query):
    """Columns, types and Excel-ready rows of one SELECT; errors list every table and column."""
    try:
        headers, types, values = run_query(connection, query)
    except duckdb.Error as error:
        listing = "；".join(f"{quote(t)}({', '.join(c)})" for t, c in tables.items())
        hint = workbook_hint({a or b for a, b in REFERENCE.findall(query)}, getattr(connection, 'workbooks', {}))
        raise ValueError(f"{hint + chr(10) if hint else ''}{error}\nAvailable tables and columns: {listing}") from None
    fanned = joined_rows(connection, query, len(values))
    if fanned:
        # Facts about a query worth knowing before its rows go into a deliverable; the operation that
        # ran it returns them as `notes`. Nothing is refused for them. Kept per connection (no stale leak).
        getattr(connection, 'notes', []).append(fanned)
    return distinct(headers), types, [[excel_value(value) for value in row] for row in values]


def joined_rows(connection, query, count):
    """A join that returns more rows than any table it reads: OF-02 joined events to work orders
    ON w.工单号 IS NOT NULL and delivered every event twice, paired with the wrong order. Many rows
    per key can be intended, so this is a note with the counts, not an error."""
    if not re.search(r"\bJOIN\b", query, re.I):
        return None
    tables = {row[0].casefold(): row[0] for row in connection.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    sizes = [connection.execute(f"SELECT count(*) FROM {quote(tables[name.casefold()])}").fetchone()[0]
             for name in {(a or b).replace('""', '"') for a, b in REFERENCE.findall(query)} if name.casefold() in tables]
    if not sizes or count <= max(sizes):
        return None
    return f"The join returned {count} rows. Its largest input had {max(sizes)} rows. If a one-to-one join was intended, check that ON matches the keys on both sides."


def distinct(headers):
    """Result columns with repeated names numbered (金额, 金额_2): a join that selects the key from
    both tables is a normal query, and refusing it cost HR-01 and QA-01 five calls (20261120)."""
    seen, named = set(), []
    for header in headers:
        name, number = header, 1
        while name.casefold() in seen:
            number += 1
            name = f"{header}_{number}"
        seen.add(name.casefold())
        named.append(name)
    return named


def excel_value(value):
    if isinstance(value, Decimal):
        if not value.is_finite() or len(value.normalize().as_tuple().digits) > 15:
            raise ValueError("Result exceeds Excel precision. Use ROUND or CAST AS VARCHAR.")
        result = float(value)
        if Decimal(str(result)) != value:
            raise ValueError("Cannot write the result losslessly to Excel. Specify the precision.")
        return result
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Result contains NaN or Infinity (check division by zero). Use NULLIF or a WHERE filter.")
    if isinstance(value, int) and not isinstance(value, bool) and len(str(abs(value))) > 15:
        raise ValueError("Integer exceeds Excel precision. Use CAST AS VARCHAR.")
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError("Result cells must be scalar. Serialize nested values in SQL.")


def quoted_tables(connection, query):
    """The query with table names that cannot be bare (8月报送, 2026 台账) quoted where they follow
    FROM or JOIN. QA-02 wrote FROM 8月报送 five times, got a parser error each time and left for
    Python; the name was right, only the quotes were missing. Nothing else in the query changes."""
    names = [row[0] for row in connection.execute("SELECT table_name FROM information_schema.tables").fetchall()]
    for name in sorted(names, key=len, reverse=True):
        if re.fullmatch(r"[^\W\d]\w*", name):
            continue
        query = re.sub(r"(\b(?:FROM|JOIN)\s+)" + re.escape(name) + r"(?![\w\"])", lambda m: m.group(1) + quote(name), query, flags=re.I)
        # 8月事项.复核状态: the same name as a column qualifier (QA-01, round 3).
        query = re.sub(r"(?<![\w\"'.])" + re.escape(name) + r"(?=\s*\.\s*[\w\"])", quote(name), query)
    return query


LITERALS = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"")


def quoted_columns(connection, query):
    """Column names that cannot be bare (6月得分, 2024年金额, 相对temp-data路径) quoted wherever they
    stand outside quotes. HR-01 wrote SELECT 6月得分 three times and got a parser error each time;
    PC-01 (basic round 2) had 相对temp-data路径 read as a subtraction and left SQL for a script that
    grew to 74 GB. The names were right, only the quotes were missing. Text in quotes is never touched."""
    names = sorted({row[0] for row in connection.execute("SELECT column_name FROM information_schema.columns").fetchall()
                    if not re.fullmatch(r"[^\W\d]\w*", row[0]) and re.fullmatch(r"[^\s'\"]{2,}", row[0])
                    and re.search(r"\w", row[0]) and not row[0].isdigit()}, key=len, reverse=True)
    if not names:
        return query
    pattern = re.compile(r"(?<![\w\"'])(" + "|".join(map(re.escape, names)) + r")(?![\w\"'])")
    parts, last = [], 0
    for literal in LITERALS.finditer(query):
        parts += [pattern.sub(lambda m: quote(m.group(1)), query[last:literal.start()]), literal.group(0)]
        last = literal.end()
    return "".join(parts + [pattern.sub(lambda m: quote(m.group(1)), query[last:])])


def unshadowed(connection, query):
    """A CTE named like the table it reads (WITH 工单 AS (SELECT … FROM 工单)) reads that table:
    inside the CTE's own body the name is qualified as main."工单". DuckDB otherwise reports a
    circular reference; ET-02 left SQL for a script after it and lost 18 of 91 rows."""
    tables = {row[0].casefold(): row[0] for row in connection.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    for first, second in CTE.findall(query):
        name = (first or second).replace('""', '"')
        if name.casefold() not in tables:
            continue
        head = re.search(r"(?:\"" + re.escape(first.replace('"', '""')) + r"\"|\b" + re.escape(second or "\0") + r")\s+AS\s*\(", query, re.I) if first else re.search(r"\b" + re.escape(name) + r"\s+AS\s*\(", query, re.I)
        if not head:
            continue
        depth, end = 1, head.end()
        while end < len(query) and depth:
            depth += {"(": 1, ")": -1}.get(query[end], 0)
            end += 1
        body = re.sub(r"(\b(?:FROM|JOIN)\s+)(?:\"" + re.escape(name.replace('"', '""')) + r"\"|" + re.escape(name) + r"(?![\w\"]))",
                      lambda m: m.group(1) + "main." + quote(tables[name.casefold()]), query[head.end():end], flags=re.I)
        query = query[:head.end()] + body + query[end:]
    return query


def workbook_tables(connection, query):
    """FROM 售后工单台账.xlsx, a workbook with several sheets: the sheet holding the columns the query
    uses stands for it, when exactly one holds the most of them. ET-02 (round 5) wrote the file name
    six times and never acted on the hint naming the sheets. An even tie keeps the query, and the
    error then lists the sheets."""
    workbooks = getattr(connection, 'workbooks', {})
    words = {a or b for a, b in re.findall(r'"((?:[^"]|"")+)"|([^\W\d][\w]*)', query)}
    for first, second in REFERENCE.findall(query):
        written = (first or second).replace('""', '"')
        tables = workbooks.get(written.casefold())
        if not tables:
            continue
        coverage = []
        for table in tables:
            columns = {row[0] for row in connection.execute("SELECT column_name FROM information_schema.columns WHERE table_name = ?", [table]).fetchall()}
            coverage.append((len(words & columns), table))
        coverage.sort(reverse=True)
        if coverage[0][0] and (len(coverage) == 1 or coverage[0][0] > coverage[1][0]):
            spelled = f'"{first}"' if first else re.escape(second)
            query = re.sub(r"(\b(?:FROM|JOIN)\s+)" + (re.escape(spelled) if first else spelled) + r"(?![\w\"])", lambda m: m.group(1) + quote(coverage[0][1]), query, flags=re.I)
    return query


def run_query(connection, query):
    """The query's columns, types and rows. A query the model over-escaped (\\" for ") is read
    once more without the backslashes, since \\" is never valid DuckDB syntax outside a string."""
    query = quoted_columns(connection, unshadowed(connection, quoted_tables(connection, workbook_tables(connection, file_references(query)))))
    attempts = [query] + ([query.replace('\\"', '"')] if '\\"' in query else [])
    for index, text in enumerate(attempts):
        try:
            statements = connection.extract_statements(text)
            if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
                raise ValueError("Only one read-only SELECT or WITH query is allowed")
            relation = connection.sql(text)
            return relation.columns, [str(t) for t in relation.types], relation.fetchall()
        except duckdb.Error:
            if index == len(attempts) - 1:
                raise


def percent_formats(file, headers, sheet=None):
    """Percent number formats by column: 0.05 stored with format 0.00% is 5%, and the model must be
    told the scale (TAB-02)."""
    try:
        wb = load_workbook(file, data_only=False, read_only=True)
    except Exception:
        return {}
    try:
        ws = wb[sheet] if sheet and sheet in wb.sheetnames else wb[wb.sheetnames[0]]
        found = {}
        for row in ws.iter_rows():
            for cell in row:
                if cell.value is None:
                    continue
                fmt = cell.number_format or ""
                if "%" in fmt:
                    index = cell.column - 1
                    if 0 <= index < len(headers) - 1:
                        found.setdefault(headers[index], {"format": fmt, "scale": "0..1 (e.g. 0.05 = 5%)"})
        return found
    finally:
        wb.close()
