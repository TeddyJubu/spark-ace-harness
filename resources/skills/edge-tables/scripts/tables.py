"""Local relational calculation on explicitly authorized sources, using DuckDB."""
import json
from pathlib import Path
from tabular import REFERENCE, connect, load_tables, missing_tables, percent_formats, query_rows, result_rows, sheet_names, source_rows, typed


PAGE_CHARS = 8000


def fitting(rows, budget):
    """As many leading rows as fit in `budget` characters of JSON."""
    taken, used = [], 2
    for row in rows:
        used += len(json.dumps(row, ensure_ascii=False)) + 1
        if used > budget:
            break
        taken.append(row)
    return taken


def blanks(headers, rows, shown=5):
    """Blank cells by column, named by each row's first value: a null among sixty numbers is easy
    to miss, and SUM and AVG skip it without a word (HR-01 priced a raise on a missing score)."""
    found = {}
    for index, header in enumerate(headers):
        if header == "_source":
            continue
        keys = [str(row[0]) for row in rows if row[index] is None or (isinstance(row[index], str) and not row[index].strip())]
        if keys:
            found[header] = keys[:shown] + ([f"{len(keys)} rows total"] if len(keys) > shown else [])
    return found


def page(headers, rows, offset=0, limit=None):
    """A page of rows. Without a limit, every row that fits: a small table comes back whole, so
    seeing all of it never needs a script (QA-01 exported its tables with Python for that)."""
    if offset < 0 or offset > len(rows) or (limit is not None and not 1 <= limit <= 200):
        raise ValueError("Invalid pagination offset or row limit")
    selected = fitting(rows[offset:offset + (limit or len(rows))], PAGE_CHARS)
    if not selected and offset < len(rows):
        raise ValueError("A row exceeds 8000 characters. Select fewer columns in SQL or use SUBSTRING to split it.")
    end = offset + len(selected)
    result = {"columns": headers, "total": len(rows), "offset": offset,
              "next_offset": end if end < len(rows) else None, "rows": selected}
    if found := blanks(headers, rows):
        result["blank_cells"] = found
    return result


OVERVIEW_SHEETS, OVERVIEW_ROWS, OVERVIEW_CELL = 8, 3, 60


def sheet_overview(path, names):
    """Every sheet of a workbook in one call: columns, row count and rows of each, whole while
    they fit in one page of characters and the first rows after that."""
    shown, budget = [], PAGE_CHARS
    for name in names[:OVERVIEW_SHEETS]:
        try:
            headers, rows = source_rows(path, name)
            rows = typed(headers, rows)[1]
        except ValueError as error:
            shown.append({"sheet": name, "problem": str(error)})
            continue
        cut = [[cell[:OVERVIEW_CELL] if isinstance(cell, str) else cell for cell in row[:-1]] for row in rows]
        sample = fitting(cut, budget) if len(fitting(cut, budget)) == len(cut) else cut[:OVERVIEW_ROWS]
        budget -= len(json.dumps(sample, ensure_ascii=False))
        shown.append({"sheet": name, "columns": headers[:-1], "total": len(rows), "rows": sample})
        if found := blanks(headers, rows):
            shown[-1]["blank_cells"] = found
        if formats := percent_formats(path, headers, name):
            shown[-1]["column_formats"] = formats
    result = {"file": path.name, "sheet_count": len(names), "sheets": shown,
              "next": "Use worksheet names as SQL table names. To see more rows, call inspect with sheet and offset."}
    if len(names) > OVERVIEW_SHEETS:
        result["more_sheets"] = names[OVERVIEW_SHEETS:]
    return result


def inspect_file(file, base, sheet=None, offset=0, limit=None):
    """One table's columns, row count and a page of rows: a CSV/TSV, one workbook sheet, or a
    calculate result. A workbook with several sheets and no sheet named returns an overview."""
    path = (base / file).resolve(strict=True)
    if path.suffix.lower() == ".json":
        headers, rows, _ = result_rows(path)
        return page(headers, rows, offset, limit)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        names = sheet_names(path)
        if sheet is None and len(names) > 1:
            return sheet_overview(path, names)
        if sheet not in names:
            if sheet is not None and len(names) > 1:
                raise ValueError(f"{path.name} has no sheet {sheet!r}. Available sheets: {names[:20]}")
            sheet = names[0]
    headers, rows = source_rows(path, sheet)
    # Shown with the types SQL sees: 17 is a number to SUM, "017" is text.
    result = page(headers, typed(headers, rows)[1], offset, limit)
    if formats := percent_formats(path, headers, sheet):
        result["column_formats"] = formats
    return result


def calculate(data, query, base, *, basis="", output=None):
    # A query over no table (SELECT date_diff('day', DATE '2026-02-28', DATE '2026-09-12')) is a
    # calculation too: day counts and time zones are not worked out by hand.
    if not data and REFERENCE.search(query):
        raise missing_tables(query, base)
    data = data or []
    with connect() as connection:
        tables, provenance = load_tables(connection, data, base)
        headers, types, rows = query_rows(connection, tables, query)
        notes = list(connection.notes)
    # QA-01, QA-02 and HR-01 (20261120) computed the right rows, then typed them into a Markdown
    # table by hand and got them wrong; the result itself can be the sheet.
    reuse = [f"Reuse these rows in Excel by putting SELECT * FROM {Path(output).stem} in an excel SQL block."] if output and rows else []
    return {"basis": basis, "query": query, "sources": provenance, "types": types,
            "row_count": len(rows), "columns": headers, "notes": notes + reuse, "sheets": [
                {"name": "结果", "headers": headers, "rows": rows},
                {"name": "核对说明", "headers": ["类别", "说明"], "rows": [
                    ["统计依据", basis], ["查询", query],
                    *[["来源", json.dumps(source, ensure_ascii=False)] for source in provenance]]}]}


