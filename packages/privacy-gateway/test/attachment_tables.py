"""Recover sensitive field spans from attachment tables without rewriting text.

The detector uses column semantics, rather than guessing that every number is
money.  It also understands the two read-only spreadsheet dump formats used by
attachment recovery tools.  Python-looking dump cells are parsed as syntax;
calls (including datetime constructors) are never evaluated.
"""

from __future__ import annotations

import ast
import csv
import re
from dataclasses import dataclass

from privacy_gateway.models import Evidence, Finding


@dataclass(frozen=True)
class _Cell:
    value: str
    start: int
    end: int
    opaque: bool = False


@dataclass(frozen=True)
class _Row:
    cells: tuple[_Cell, ...] = ()
    section: str | None = None


_SECTION = re.compile(r"^(?:\[工作表\s*[:：].*\]|--\s*SHEET\s*:.*|={3,}.*)$", re.IGNORECASE)
_PIPE_ROW = re.compile(r"^\s*r\d+\s*\|", re.IGNORECASE)
_LIST_ROW = re.compile(r"^\s*\d+\s+(?P<value>\[.*\])\s*$")
_PLACEHOLDER = re.compile(r"(?:<[^<>\n]+:\d+>|\[\[PG_[^\n]*?\]\]|\{MASKED_[^{}\n]+\})")
_NUMBER = re.compile(
    r"(?:[￥¥$€£]\s*)?[+\-−]?(?:\d{1,3}(?:[,，]\d{3})+|\d+)"
    r"(?:\.\d+)?(?:[eE][+\-]?\d+)?\s*(?:人民币|美元|欧元|英镑|港元|日元|[亿万千百])?"
    r"\s*(?:元|圆)?"
)
_NEUTRAL = {
    "序号", "编号", "行号", "科目代码", "科目编码", "科目名称", "日期", "部门", "部门名称",
    "小组", "产品", "品名", "型号", "类别", "类型", "备注", "说明", "数量", "单位",
    "客户编码", "供应商编码", "职员编码", "部门编码", "项目编码", "存货编码",
    "凭证号", "摘要", "外币代码", "币别", "余额方向", "数量核算", "辅助核算",
    "是否必录", "外币核算", "期末调汇", "名称", "科目", "id", "date", "quantity",
    "notes", "description", "index", "product", "department", "unit", "汇率", "公式",
}
_PERSON = {
    "姓名", "联系人", "联系人姓名", "客户联系人", "人员姓名", "员工姓名", "职员名称",
    "职工姓名", "负责人", "经办人", "制单人", "审核人", "contactname", "contact_name",
}
_ORG = {"客户", "客户名称", "客户名", "供应商", "供应商名称", "单位名称", "customer", "client", "supplier", "vendor"}
_CONTACT = {"手机号", "手机", "电话", "联系电话", "邮箱", "电子邮箱", "电子邮件", "email", "e-mail", "phone", "mobile"}
_PAYROLL_FIELDS = {
    "基本工资", "岗位工资", "绩效工资", "补助", "补贴", "行程考核", "满勤工资", "业绩提成",
    "业务激励", "应发工资", "实发工资", "应计工资", "应扣费用", "社保", "公积金", "风险金",
    "个税", "所得税", "养老保险", "医疗保险", "失业保险", "工伤保险", "生育保险",
    "奖金", "扣款", "津贴", "加班费", "实发", "应发", "应扣", "应计",
}
_MONEY_WORDS = re.compile(
    r"金额|销售额|营业额|发生额|余额|收入|营收|成本|费用|利润|毛利|报价|单价|价格|价款|"
    r"工资|薪酬|奖金|补贴|补助|公积金|社保|个税|税额|税金|扣款|津贴|加班费|提成|"
    r"预算|应收|应付|实收|实付|借方本币|贷方本币|借方外币|贷方外币|本年累计|"
    r"(?:^|\b)(?:amount|revenue|income|cost|expense|price|salary|balance)(?:$|\b)", re.IGNORECASE,
)
_KPI = re.compile(r"(?:个人|员工|团队|小组|业务|引流|绩效|考核|销售)目标|kpi|绩效数量|业绩数量", re.IGNORECASE)
_KPI_EXCLUDED = re.compile(r"年份|年度|日期|时间|库存|存量|型号|版本|编号|代码")
_NOT_MONEY = re.compile(r"数量|汇率|比例|比率|占比|代码|编码|编号|序号|行号|核算|方向|公式|天数|工时|小时|人数|件数|次数|单数|率[%％]?")
_GROUP = re.compile(r"金额|余额|发生额|本年累计|工资|薪酬|应扣费用|收入|成本|费用")
_TOTALS = {"合计", "小计", "总计", "本月合计", "本年合计", "汇总", "累计"}


def _norm(value: str) -> str:
    return re.sub(r"[\s（）()\[\]【】:：/_\-]", "", value).lower()


def _trim_cell(value: str, start: int, *, decoded: str | None = None, opaque: bool = False) -> _Cell:
    left = len(value) - len(value.lstrip())
    right = len(value.rstrip())
    return _Cell(decoded if decoded is not None else value.strip(), start + left, start + right, opaque)


def _split_line(line: str, offset: int, delimiter: str, *, begin: int = 0) -> tuple[_Cell, ...]:
    cells = []
    cursor = begin
    for part in line[begin:].split(delimiter):
        cells.append(_trim_cell(part, offset + cursor))
        cursor += len(part) + len(delimiter)
    return tuple(cells)


def _csv_rows(text: str, delimiter: str) -> list[_Row]:
    """CSV scanner that retains the literal source span of each field."""
    rows: list[_Row] = []
    cells: list[_Cell] = []
    start = 0
    pos = 0
    quoted = False
    quote_start: int | None = None
    while pos <= len(text):
        char = text[pos] if pos < len(text) else None
        if char == '"':
            if quoted:
                if pos + 1 < len(text) and text[pos + 1] == '"':
                    pos += 2
                    continue
                quoted = False
            elif not text[start:pos].strip():
                quoted = True
                quote_start = pos
        if (char is None or char in (delimiter, "\r", "\n")) and not quoted:
            raw = text[start:pos]
            trimmed = raw.strip()
            if quote_start is not None and trimmed.startswith('"') and trimmed.endswith('"'):
                inner_start = start + raw.index('"') + 1
                inner_end = start + raw.rindex('"')
                cells.append(_Cell(text[inner_start:inner_end].replace('""', '"'), inner_start, inner_end))
            else:
                cells.append(_trim_cell(raw, start))
            quote_start = None
            if char != delimiter:
                rows.append(_Row(tuple(cells)))
                cells = []
                if char == "\r" and pos + 1 < len(text) and text[pos + 1] == "\n":
                    pos += 1
            start = pos + 1
        pos += 1
    # An unterminated quoted record is not a trustworthy table row.
    return rows


def _csv_separator(text: str, hint: str) -> str | None:
    """Use the reader's supported CSV dialects without discarding offsets."""
    try:
        return csv.Sniffer().sniff(text[:100_000], delimiters=",;\t|").delimiter
    except csv.Error:
        # Sniffer rejects some valid files with title/footer rows.  Fall back
        # only to supported separators; table header checks still decide
        # whether the resulting rows actually constitute a sensitive table.
        if hint in {"tsv", ".tsv", "text/tab-separated-values"}:
            return "\t" if "\t" in text else None
        first_lines = [line for line in text.splitlines()[:20] if line.strip()]
        for delimiter in ("\t", ";", "|", ","):
            if sum(delimiter in line for line in first_lines) >= 2:
                return delimiter
    return None


def delimited_cell_spans(
    text: str, *, format_hint: str | None = None,
) -> tuple[tuple[int, int], ...]:
    """Expose literal field contents for structure-preserving CSV/TSV writes.

    Includes headers and single-column narrative records.  Outer quotes and
    delimiters are excluded; embedded quoted newlines stay inside one field.
    This helper supplies boundaries only and does not classify sensitive data.
    """
    hint = (format_hint or "").lower().strip()
    delimiter = _csv_separator(text, hint)
    if delimiter is None:
        delimiter = "\t" if hint in {"tsv", ".tsv", "text/tab-separated-values"} else ","
    return tuple(
        (cell.start, cell.end)
        for row in _csv_rows(text, delimiter)
        for cell in row.cells
        if cell.start < cell.end
    )


def _ast_cells(expression: str, offset: int) -> tuple[_Cell, ...] | None:
    try:
        parsed = ast.parse(expression, mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return None
    if not isinstance(parsed, ast.List) or len(parsed.elts) > 1024:
        return None
    encoded = expression.encode("utf-8")

    def unicode_column(byte_column: int) -> int:
        return len(encoded[:byte_column].decode("utf-8"))

    cells = []
    for node in parsed.elts:
        start = unicode_column(node.col_offset)
        end = unicode_column(node.end_col_offset or node.col_offset)
        raw = expression[start:end]
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            match = re.match(r"(?i:[rub]*)('''|\"\"\"|'|\")", raw)
            if match:
                quote = match.group(1)
                inner_start = match.end()
                cells.append(_Cell(node.value, offset + start + inner_start, offset + end - len(quote)))
                continue
        if (isinstance(node, ast.Constant) and type(node.value) in (int, float)) or (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, (ast.USub, ast.UAdd))
            and isinstance(node.operand, ast.Constant)
            and type(node.operand.value) in (int, float)
        ):
            cells.append(_Cell(raw, offset + start, offset + end))
        else:
            # Do not recurse into or execute a cell expression.  In particular,
            # a datetime value must not shift the following column positions.
            cells.append(_Cell("", offset + start, offset + end, True))
    return tuple(cells)


def _rows(text: str, hint: str) -> list[_Row]:
    lines = text.splitlines(keepends=True)
    recovery = any(_SECTION.match(line.strip()) for line in lines)
    pipe = recovery and any(_PIPE_ROW.match(line) for line in lines)
    lists = recovery and any(_LIST_ROW.match(line.rstrip("\r\n")) for line in lines)
    tsv = any("\t" in line for line in lines)
    if not (pipe or lists or recovery):
        if hint not in {"csv", ".csv", "text/csv", "tsv", ".tsv", "text/tab-separated-values", ""} and not tsv:
            return []
        delimiter = _csv_separator(text, hint)
        return _csv_rows(text, delimiter) if delimiter is not None else []
    rows = []
    offset = 0
    for full_line in lines:
        line = full_line.rstrip("\r\n")
        if _SECTION.match(line.strip()):
            rows.append(_Row(section=line.strip()))
        elif pipe and (match := _PIPE_ROW.match(line)):
            rows.append(_Row(_split_line(line, offset, "|", begin=match.end())))
        elif lists and (match := _LIST_ROW.match(line)):
            cells = _ast_cells(match.group("value"), offset + match.start("value"))
            if cells is not None:
                rows.append(_Row(cells))
        elif tsv and "\t" in line:
            rows.append(_Row(_split_line(line, offset, "\t")))
        elif not line.strip():
            rows.append(_Row())
        elif line.strip() and not (pipe or lists):
            rows.append(_Row((_trim_cell(line, offset),)))
        offset += len(full_line)
    return rows


def _label(header: str, *, payroll: bool, finance: bool) -> str | None:
    value = _norm(header)
    kpi = bool(_KPI.search(value)) and not _KPI_EXCLUDED.search(value)
    if not value or (_NOT_MONEY.search(value) and not kpi):
        return None
    if value in _PERSON:
        return "person"
    if value in _ORG:
        return "organization"
    if value in _CONTACT:
        return "contact"
    if not _NOT_MONEY.search(value) and (_MONEY_WORDS.search(value) or value in _PAYROLL_FIELDS):
        return "amount"
    if value in {"借方", "贷方", "本币", "外币", "借", "贷"} and finance:
        return "amount"
    if payroll and value in {"其他", "小计", "合计", "行程考核", "业务激励", "风险金"}:
        return "amount"
    if kpi:
        return "sensitive_content"
    return None


def _headerish(value: str, *, payroll: bool, finance: bool) -> bool:
    normalized = _norm(value)
    return not normalized or normalized in _NEUTRAL or normalized in _TOTALS or bool(
        _label(value, payroll=payroll, finance=finance)
    ) or normalized in {"借方", "贷方", "其他", "小计", "合计"}


def _numeric(cell: _Cell) -> bool:
    return not cell.opaque and bool(_NUMBER.fullmatch(cell.value.strip()))


def _usable(cell: _Cell, label: str) -> bool:
    value = cell.value.strip()
    if cell.opaque or not value or value.startswith(("=", "+=")) or _PLACEHOLDER.search(value):
        return False
    if label in {"amount", "sensitive_content"}:
        return _numeric(cell)
    if _norm(value) in _TOTALS or value in {"无", "暂无", "不详", "未知", "-", "—", "/"}:
        return False
    if label == "person":
        return 2 <= len(value) <= 40 and not any(char.isdigit() for char in value)
    if label == "contact":
        return bool(re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value) or re.fullmatch(r"[+\d\s()（）\-]{7,32}", value))
    return 2 <= len(value) <= 160 and not _numeric(cell)


def parse_table_findings(text: str, *, format_hint: str | None = None) -> tuple[Finding, ...]:
    """Return source-position findings for explicit sensitive table columns.

    Blank cells, formulas, identifiers, exchange rates and ordinary quantity
    columns are never inferred to be monetary.  Headers are reset at each sheet.
    No values are expanded to every occurrence elsewhere in the attachment.
    """
    rows = _rows(text, (format_hint or "").lower().strip())
    if not rows:
        return ()
    schema: dict[int, tuple[str, str]] = {}
    payroll = finance = False
    in_header = False
    findings: dict[tuple[str, int, int], Finding] = {}
    for row in rows:
        if row.section is not None:
            schema = {}
            payroll = "工资" in row.section or "薪酬" in row.section
            finance = payroll or bool(re.search(r"余额|财务|会计|账务|凭证", row.section))
            in_header = False
            continue
        cells = row.cells
        nonempty = [cell for cell in cells if cell.value.strip() and not cell.opaque]
        if not nonempty:
            # A blank record is a table boundary.  Requiring a fresh header
            # prevents an adjacent unrelated table inheriting a salary column.
            schema = {}
            payroll = finance = False
            in_header = False
            continue
        unique = {cell.value.strip() for cell in nonempty}
        if len(unique) == 1 and not _numeric(nonempty[0]):
            title = nonempty[0].value
            if len(cells) == 1 or len(nonempty) > 1 or len(title) > 12:
                payroll = payroll or bool(re.search(r"工资|薪酬", title))
                finance = finance or payroll or bool(re.search(r"余额表|财务|会计|账务|销售记录", title))
                continue
        if len(cells) < 2:
            continue
        # Context may flow through consecutive header levels, but not from a
        # completed payroll table into a new stock/quantity table's subtotal.
        row_payroll = (payroll if in_header or not schema else False) or any(
            "工资" in _norm(c.value) or "薪酬" in c.value for c in nonempty
        )
        row_finance = (finance if in_header or not schema else False) or row_payroll or any(
            _MONEY_WORDS.search(_norm(c.value)) or _norm(c.value) in {"借方", "贷方"} for c in nonempty
        )
        labels = [_label(c.value, payroll=row_payroll, finance=row_finance) for c in cells]
        text_cells = [c for c in nonempty if not _numeric(c)]
        recognized = sum(_headerish(c.value, payroll=row_payroll, finance=row_finance) for c in text_cells)
        # A data row with a customer named "收入" must not become a new header.
        is_header = (
            not any(_numeric(c) for c in nonempty)
            and len(text_cells) >= 2
            and recognized >= max(2, (len(text_cells) * 2 + 2) // 3)
            and (
                any(labels)
                or (schema and recognized == len(text_cells))
                or (in_header and any(_norm(c.value) in {"借方", "贷方"} for c in text_cells))
            )
        )
        if is_header:
            if not in_header:
                schema = {}
            payroll, finance = row_payroll, row_finance
            previous_group: tuple[str, str] | None = None
            for column, (cell, label) in enumerate(zip(cells, labels)):
                header = cell.value.strip()
                if header:
                    previous_group = (label, header) if label and _GROUP.search(_norm(header)) else None
                    if label:
                        existing = schema.get(column)
                        full_header = f"{existing[1]} / {header}" if existing and existing[1] != header else header
                        schema[column] = (label, full_header)
                    elif not in_header or _norm(header) in _NEUTRAL or _NOT_MONEY.search(_norm(header)):
                        schema.pop(column, None)
                elif previous_group is not None and (not in_header or column not in schema):
                    schema[column] = previous_group
            in_header = True
            continue
        if not schema:
            continue
        in_header = False
        for column, (label, header) in schema.items():
            if column >= len(cells):
                continue
            cell = cells[column]
            if not _usable(cell, label) or cell.start >= cell.end:
                continue
            evidence = Evidence(
                detector="rules",
                detector_version="attachment-table-1",
                score=0.99,
                attributes={"source": "attachment_table", "header": header, "column": column + 1},
            )
            finding = Finding(label, cell.start, cell.end, (evidence,))
            if finding.validate_for(text):
                findings[(label, cell.start, cell.end)] = finding
    return tuple(sorted(findings.values(), key=lambda finding: (finding.start, finding.end, finding.label)))
