"""Batch attachment extraction and direct in-process redaction."""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import re
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime
from itertools import islice
from pathlib import Path
from uuid import uuid4

from privacy_gateway.amount_generalization import DEFAULT_AMOUNT_GENERALIZATION, render_model_text
from privacy_gateway.config import Settings
from privacy_gateway.models import (
    DetectionContext,
    DetectionResult,
    Evidence,
    Finding,
    PlannedFinding,
)
from privacy_gateway.redaction import ReplacementRegistry, TextTransformer
from privacy_gateway.runtime import build_service
from privacy_gateway.service import PrivacyRedactionService

try:
    from attachment_tables import delimited_cell_spans, parse_table_findings
except ModuleNotFoundError as exc:
    if exc.name != "attachment_tables":
        raise
    # External integrations often load this file by path without adding test/
    # to sys.path. Resolve the sibling from this file rather than the cwd.
    import importlib.util

    _table_spec = importlib.util.spec_from_file_location(
        "privacy_attachment_tables", Path(__file__).with_name("attachment_tables.py")
    )
    assert _table_spec is not None and _table_spec.loader is not None
    _table_module = importlib.util.module_from_spec(_table_spec)
    sys.modules[_table_spec.name] = _table_module
    _table_spec.loader.exec_module(_table_module)
    parse_table_findings = _table_module.parse_table_findings
    delimited_cell_spans = _table_module.delimited_cell_spans

_PLACEHOLDER_PATTERN = re.compile(r"^<([A-Z][A-Z0-9_]*):\d+>$")


# Header names are deliberately kept in this attachment adapter instead of in
# the core policy.  They provide the missing field context when a spreadsheet
# cell contains only a bare value (for example ``客户名称,华东客户A``).
_HEADER_ALIASES: dict[str, str] = {
    "客户": "customer_supplier",
    "客户名称": "customer_supplier",
    "客户名": "customer_supplier",
    "客户姓名": "customer_supplier",
    "已有客户参考": "customer_supplier",
    "客户参考": "customer_supplier",
    "供应商": "customer_supplier",
    "供应商名称": "customer_supplier",
    "供方": "customer_supplier",
    "甲方客户": "customer_supplier",
    "customer": "customer_supplier",
    "client": "customer_supplier",
    "vendor": "customer_supplier",
    "supplier": "customer_supplier",
    "联系人": "private_person",
    "联系人姓名": "private_person",
    "客户联系人": "private_person",
    "姓名": "private_person",
    "负责人": "private_person",
    "人员姓名": "private_person",
    "联系人名称": "private_person",
    "contact": "private_person",
    "contact_name": "private_person",
    "name": "private_person",
    "手机号": "private_phone",
    "手机": "private_phone",
    "联系电话": "private_phone",
    "电话": "private_phone",
    "mobile": "private_phone",
    "phone": "private_phone",
    "邮箱": "private_email",
    "电子邮箱": "private_email",
    "email": "private_email",
    "e-mail": "private_email",
    "收入": "unpublished_revenue",
    "营收": "unpublished_revenue",
    "营业收入": "unpublished_revenue",
    "收入金额": "unpublished_revenue",
    "revenue": "unpublished_revenue",
    "income": "unpublished_revenue",
    "成本": "price",
    "成本价": "price",
    "费用": "price",
    "cost": "price",
    "expense": "price",
    "合同金额": "contract_amount",
    "成交金额": "contract_amount",
    "交易金额": "contract_amount",
    "amount": "contract_amount",
    "contract_amount": "contract_amount",
    "金额": "contract_amount",
    "报价": "price",
    "报价区间": "price",
    "价格": "price",
    "price": "price",
    "quote": "price",
}

_HEADER_CONTEXT: dict[str, str] = {
    "customer_supplier": "客户名称",
    "private_person": "联系人",
    "private_phone": "手机号",
    "private_email": "邮箱",
    "unpublished_revenue": "收入",
    "price": "成本",
    "contract_amount": "合同金额",
}

_AMOUNT_HEADER_LABELS = {"unpublished_revenue", "price", "contract_amount"}
_HEADER_UNIT_SUFFIXES = (
    "人民币百万元", "人民币亿元", "人民币万元", "人民币千元", "人民币元",
    "百万元", "亿元", "万元", "千元", "人民币", "cny", "rmb", "元",
)
_NEUTRAL_HEADERS = {
    "编号", "序号", "事项", "内容", "备注", "说明", "标题", "月份", "日期",
    "城市", "地区", "区域", "渠道", "毛利", "利润", "净利润", "销售额",
    "预算", "总额", "合计", "数量", "单位", "部门", "岗位", "职务", "地址",
    "行业", "业务线", "产品", "型号", "状态", "类别", "类型", "汇总公式",
    "公式", "汇总", "合同名称", "项目名称", "项目", "文件名", "文件",
    "客户编号", "客户代码", "供应商编号",
    "id", "notes", "note", "remarks", "description", "month", "date", "city",
    "region", "channel", "quantity", "unit", "status", "type", "formula",
}
_NEUTRAL_AMOUNT_HEADERS = {"毛利", "利润", "净利润", "销售额", "预算", "总额", "合计"}


class AttachmentTextError(ValueError):
    """Raised when an attachment cannot be converted into text."""


def decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise AttachmentTextError("文本附件必须使用 UTF-8 或 GB18030 编码")


def extract_xlsx(path: Path) -> str:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise AttachmentTextError(
            "读取 .xlsx 需要额外安装 openpyxl：python -m pip install openpyxl"
        ) from exc

    try:
        workbook = load_workbook(path, read_only=True, data_only=False)
    except Exception as exc:
        raise AttachmentTextError(f"无法读取 Excel 附件：{type(exc).__name__}") from exc

    try:
        text, _ = _xlsx_text_and_cells(workbook)
    finally:
        workbook.close()
    return text


def _xlsx_text_and_cells(workbook):
    """Serialize once and retain each original cell's Unicode source range."""
    parts, cells = [], []
    offset = 0
    for worksheet in workbook.worksheets:
        rows = [row for row in worksheet.iter_rows() if any(
            cell.value is not None and str(cell.value) for cell in row
        )]
        if not rows:
            continue
        heading = ("\n\n" if parts else "") + f"[工作表: {worksheet.title}]\n"
        parts.append(heading)
        offset += len(heading)
        for row_number, row in enumerate(rows):
            if row_number:
                parts.append("\n")
                offset += 1
            for column, cell in enumerate(row):
                if column:
                    parts.append("\t")
                    offset += 1
                raw = "" if cell.value is None else str(cell.value)
                cells.append((cell, offset, offset + len(raw)))
                parts.append(raw)
                offset += len(raw)
    return "".join(parts), cells


class _TableContextOrchestrator:
    """Non-owning attachment composition; never mutates the shared service."""

    def __init__(self, delegate, context: tuple[Finding, ...]) -> None:
        self._delegate = delegate
        self._context = context

    async def detect(self, text, route, *, context: DetectionContext | None = None):
        if context is not None and context.excluded:
            return DetectionResult(())
        if any(not item.validate_for(text) for item in self._context):
            raise AttachmentTextError("表格敏感项位置与原文不匹配")
        if context is None:
            detection = await self._delegate.detect(text, route)
        else:
            detection = await self._delegate.detect(text, route, context=context)
        return DetectionResult((*detection.findings, *self._context), detection.failures)

    async def close(self):
        # The original service owns its detectors and closes them once.
        pass


def _attachment_service(service: PrivacyRedactionService, context: tuple[Finding, ...]):
    """Compose an independent request facade using the unchanged core class.

    The runtime currently exposes these dependencies only on its service
    instance. Borrow them read-only; only this request's orchestrator is local.
    Core methods, signatures and shared detector state remain unchanged.
    """
    return PrivacyRedactionService(
        policy=service._policy,
        orchestrator=_TableContextOrchestrator(service._orchestrator, context),
        transformer=service._transformer,
        audit=service._audit,
        max_request_chars=service._max_request_chars,
    )


async def redact_extracted_text(
    text: str,
    service,
    *,
    tenant: str,
    request_id: str | None = None,
    format_hint: str | None = None,
    amount_generalization=DEFAULT_AMOUNT_GENERALIZATION,
    detection_context: DetectionContext | None = None,
    legacy_table_rules: bool = False,
) -> dict[str, object]:
    """Scan unchanged source; semantic table columns are decided by the model.

    Legacy column-based masking is opt-in for callers retaining that policy.
    The trained-head path must not turn a header into a sensitivity decision.
    """
    context = parse_table_findings(text, format_hint=format_hint) if legacy_table_rules else ()
    attachment_service = _attachment_service(service, context) if context else service
    response = await attachment_service.redact(
        text, tenant=tenant, request_id=request_id or f"attachment-{uuid4().hex}",
        amount_generalization=amount_generalization,
        **({"context": detection_context} if detection_context is not None else {}),
    )
    body = response.body
    if format_hint and format_hint.lower().lstrip(".") in {"csv", "tsv"}:
        body = _preserve_delimited_layout(text, body, format_hint, amount_generalization)
    body["attachment_context"] = {
        "finding_count": len(context), "source_preserved": True,
        "legacy_table_rules": legacy_table_rules,
    }
    return body


def _preserve_delimited_layout(text, body, format_hint, generalization):
    """Keep CSV syntax when a detector returns a span across several cells.

    Only already-approved masks are clipped. No additional source characters
    become sensitive here, and the result is rendered by the core transformer.
    """
    cells = delimited_cell_spans(text, format_hint=format_hint)
    if not cells:
        return body
    payloads, changed = [], False
    for item in body.get("findings", []):
        if item["action"] != "mask":
            payloads.append(dict(item))
            continue
        pieces = [(max(a, item["start"]), min(b, item["end"])) for a, b in cells
                  if a < item["end"] and b > item["start"]]
        changed |= pieces != [(item["start"], item["end"])]
        payloads.extend({**item, "start": a, "end": b} for a, b in pieces)
    if not changed:
        return body
    _, segments = _redacted_segments(text, body)
    templates = {}
    for a, b, token, raw, masked in segments:
        if masked and (ordinals := list(re.finditer(r"\d+", token))):
            ordinal = ordinals[-1]
            templates[(a, b)] = token[:ordinal.start()] + "{ordinal}" + token[ordinal.end():]
    plans = []
    for item in payloads:
        source = next((f for f in body["findings"] if f["action"] == item["action"]
                       and f["start"] <= item["start"] and f["end"] >= item["end"]), item)
        evidence = tuple(Evidence(name, "attachment-projection-1") for name in item.get("detectors", []))
        plans.append(PlannedFinding(
            Finding(item["label"], item["start"], item["end"], evidence),
            item["action"], item["severity"], templates.get((source["start"], source["end"])),
        ))
    registry = ReplacementRegistry()
    transformed = TextTransformer().transform(text, plans, registry)
    result = {**body, "redacted_text": transformed.redacted_text,
              "replacement_map": transformed.replacement_map, "findings": payloads}
    result["summary"] = {**body.get("summary", {}), "finding_count": len(payloads),
                         "by_label": dict(Counter(f["label"] for f in payloads)),
                         "actions": dict(Counter(f["action"] for f in payloads))}
    if generalization is not None:
        # Preserve conservative fallback if the original core detected a mixed
        # entity/amount conflict. Splitting must never re-enable disclosure.
        conflict = body.get("amount_generalization", {}).get("excluded_conflict_count", 0)
        labels = {token: label for (label, _), token in registry.stable_masks.items()
                  if label == "amount" and not conflict}
        model_text, summary = render_model_text(
            transformed.redacted_text, transformed.replacement_map, labels, generalization,
        )
        result.update(model_text=model_text, amount_generalization={
            "significant_digits": generalization.significant_digits, **summary,
            "excluded_conflict_count": conflict,
        })
    return result


def extract_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise AttachmentTextError(
            "读取 .pdf 需要额外安装 pypdf：python -m pip install pypdf"
        ) from exc

    try:
        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except Exception as exc:
        raise AttachmentTextError(f"无法读取 PDF 附件：{type(exc).__name__}") from exc
    return "\n\n".join(page for page in pages if page)


def extract_docx(path: Path) -> str:
    """Extract paragraph text from DOCX without adding a project dependency."""
    import zipfile
    from xml.etree import ElementTree

    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    try:
        with zipfile.ZipFile(path) as archive:
            document = ElementTree.fromstring(archive.read("word/document.xml"))
    except Exception as exc:
        raise AttachmentTextError(f"无法读取 DOCX 附件：{type(exc).__name__}") from exc

    paragraphs: list[str] = []
    for paragraph in document.iter(f"{namespace}p"):
        text = "".join(node.text or "" for node in paragraph.iter(f"{namespace}t"))
        if text:
            paragraphs.append(text)
    return "\n".join(paragraphs)


def extract_text(path: Path) -> str:
    if not path.is_file():
        raise AttachmentTextError(f"附件不存在：{path}")
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".csv", ".tsv", ".json", ".xml", ".log", ".html"}:
        try:
            return decode_text(path.read_bytes())
        except OSError as exc:
            raise AttachmentTextError(f"无法读取附件：{type(exc).__name__}") from exc
    if suffix == ".xlsx":
        return extract_xlsx(path)
    if suffix == ".pdf":
        return extract_pdf(path)
    if suffix == ".docx":
        return extract_docx(path)
    raise AttachmentTextError(
        "支持的附件类型：.txt、.md、.csv、.tsv、.json、.xml、.log、.html、.xlsx、.pdf、.docx"
    )


def _normalize_header(value: object) -> str:
    """Normalize a tabular header without changing what is written back."""
    return re.sub(r"[\s_\-\u3000:：()（）\[\]【】]+", "", str(value or "").strip().lower())


_NORMALIZED_HEADER_ALIASES = {
    _normalize_header(alias): label for alias, label in _HEADER_ALIASES.items()
}


def _header_label(value: object) -> str | None:
    normalized = _normalize_header(value)
    exact = _NORMALIZED_HEADER_ALIASES.get(normalized)
    if exact is not None:
        return exact
    for suffix in _HEADER_UNIT_SUFFIXES:
        if normalized.endswith(suffix):
            label = _NORMALIZED_HEADER_ALIASES.get(normalized[: -len(suffix)])
            if label in _AMOUNT_HEADER_LABELS:
                return label
    return None


def _is_header_cell(value: object, label: str | None) -> bool:
    if value is None or (isinstance(value, str) and not value.strip()):
        return True
    if not isinstance(value, str):
        return False
    if label is not None:
        return True
    normalized = _normalize_header(value)
    return normalized in _NEUTRAL_HEADERS or any(
        normalized.endswith(suffix)
        and normalized[: -len(suffix)] in _NEUTRAL_AMOUNT_HEADERS
        for suffix in _HEADER_UNIT_SUFFIXES
    )


def _find_header_row(rows: list[list[object]]) -> tuple[int | None, list[str | None]]:
    """Recognize an early field row without treating later data as headers."""
    for index, row in enumerate(rows):
        labels = [_header_label(value) for value in row]
        if any(label is not None for label in labels) and all(
            _is_header_cell(value, label) for value, label in zip(row, labels)
        ):
            return index, labels
        # A title may occupy one cell before the actual table.  Once a row
        # contains multiple values, it is the table's first row; do not search
        # its data for something that happens to look like a field name.
        if sum(value is not None and bool(str(value).strip()) for value in row) > 1:
            break
    return None, []


def _header_context(label: str | None, header: object) -> str:
    """Return the semantic prefix used for a value-only table cell."""
    return _HEADER_CONTEXT.get(label or "", str(header or "").strip())


def _new_summary() -> tuple[Counter[str], Counter[str], set[str], list[dict[str, object]]]:
    return Counter(), Counter(), set(), []


def _add_body_summary(
    body: dict[str, object],
    by_label: Counter[str],
    actions: Counter[str],
    used_detectors: set[str],
    findings: list[dict[str, object]],
) -> None:
    summary = body.get("summary", {})
    if isinstance(summary, dict):
        by_label.update(summary.get("by_label", {}))
        actions.update(summary.get("actions", {}))
    used_detectors.update(_used_detectors(body))
    raw_findings = body.get("findings", [])
    if isinstance(raw_findings, list):
        findings.extend(item for item in raw_findings if isinstance(item, dict))


def _body_summary(
    by_label: Counter[str],
    actions: Counter[str],
    findings: list[dict[str, object]],
    used_detectors: set[str],
) -> dict[str, object]:
    return {
        "summary": {
            "finding_count": len(findings),
            "by_label": dict(sorted(by_label.items())),
            "actions": dict(sorted(actions.items())),
        },
        "findings": findings,
        "used_detectors": sorted(used_detectors),
    }


def _used_detectors(body: dict[str, object]) -> list[str]:
    findings = body.get("findings", [])
    return sorted(
        {
            detector
            for finding in findings
            if isinstance(finding, dict)
            for detector in finding.get("detectors", [])
        }
    )


class PlaceholderRemapper:
    """Keep placeholder numbering stable while processing cells independently."""

    def __init__(self, original_text: str = "") -> None:
        self._counters: defaultdict[str, int] = defaultdict(int)
        self._stable: dict[tuple[str, str], str] = {}
        self.mapping: dict[str, str] = {}
        self._original_text = original_text

    def remap(self, text: str, local_mapping: dict[str, str]) -> str:
        replacements: dict[str, str] = {}
        for local_placeholder, raw in local_mapping.items():
            match = _PLACEHOLDER_PATTERN.fullmatch(local_placeholder)
            if match is None:
                continue
            label = match.group(1)
            key = (label, raw)
            placeholder = self._stable.get(key)
            if placeholder is None:
                while True:
                    self._counters[label] += 1
                    placeholder = f"<{label}:{self._counters[label]}>"
                    if placeholder not in self._original_text and placeholder not in self.mapping:
                        break
                self._stable[key] = placeholder
                self.mapping[placeholder] = raw
            replacements[local_placeholder] = placeholder
        if not replacements:
            return text
        pattern = re.compile("|".join(re.escape(key) for key in replacements))
        return pattern.sub(lambda match: replacements[match.group()], text)


def _output_path(source: Path, output_dir: Path) -> tuple[Path, str]:
    suffix = source.suffix.lower()
    if suffix in {".pdf", ".docx"}:
        return output_dir / f"{source.name}.redacted.txt", "text_fallback"
    return output_dir / f"{source.stem}.redacted{source.suffix}", "same_format"


async def _redact_text_file(
    source: Path,
    output: Path,
    service,
    *,
    tenant: str,
) -> tuple[dict[str, object], dict[str, str]]:
    if source.suffix.lower() in {".csv", ".tsv"}:
        return await _redact_delimited_file(
            source,
            output,
            service,
            tenant=tenant,
        )
    text = extract_text(source)
    body = await redact_extracted_text(
        text, service, tenant=tenant, format_hint=source.suffix.lower(),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(str(body["redacted_text"]), encoding="utf-8")
    return body, dict(body.get("replacement_map", {}))


def _csv_dialect(text: str, suffix: str) -> csv.Dialect:
    if suffix == ".tsv":
        return csv.excel_tab
    try:
        return csv.Sniffer().sniff(text[:100_000], delimiters=",;\t|")
    except csv.Error:
        return csv.excel


def _csv_rows(text: str, suffix: str) -> tuple[list[list[str]], csv.Dialect]:
    dialect = _csv_dialect(text, suffix)
    try:
        rows = list(csv.reader(io.StringIO(text, newline=""), dialect=dialect, skipinitialspace=False))
    except csv.Error as exc:
        raise AttachmentTextError(f"无法解析表格附件：{type(exc).__name__}") from exc
    return rows, dialect


async def _redact_context_value(
    value: str,
    header: str,
    label: str | None,
    service,
    *,
    tenant: str,
    remapper: PlaceholderRemapper,
) -> tuple[str, dict[str, object]]:
    """Redact a bare cell while retaining its field meaning for detectors."""
    if not value:
        return value, {"summary": {}, "findings": []}
    context = _header_context(label, header)
    prefix = f"{context}：" if (label or header.strip()) else ""
    response = await service.redact(
        prefix + value if prefix else value,
        tenant=tenant,
        request_id=f"batch-{uuid4().hex}",
    )
    body = response.body
    redacted, replacement_map = _project_context_redaction(
        value, prefix, str(body["redacted_text"]), dict(body.get("replacement_map", {}))
    )
    body["replacement_map"] = replacement_map
    body["redacted_text"] = remapper.remap(
        redacted,
        replacement_map,
    )
    return str(body["redacted_text"]), body


def _project_context_redaction(
    value: str,
    prefix: str,
    redacted: str,
    replacement_map: dict[str, str],
) -> tuple[str, dict[str, str]]:
    """Keep only redacted spans belonging to the original cell value."""
    if replacement_map:
        pattern = re.compile(
            "(" + "|".join(re.escape(key) for key in sorted(replacement_map, key=len, reverse=True)) + ")"
        )
        parts = pattern.split(redacted)
    else:
        parts = [redacted]
    segments = [(part, replacement_map.get(part, part)) for part in parts if part]
    if "".join(raw for _, raw in segments) != prefix + value:
        raise AttachmentTextError("表格脱敏结果无法还原原始单元格输入")

    rendered: list[str] = []
    projected_map: dict[str, str] = {}
    stable: dict[tuple[str, str], str] = {}
    counters: defaultdict[str, int] = defaultdict(int)
    offset = 0
    for part, raw in segments:
        overlap_start = max(len(prefix) - offset, 0)
        offset += len(raw)
        if overlap_start >= len(raw):
            continue
        cell_raw = raw[overlap_start:]
        if part not in replacement_map:
            rendered.append(cell_raw)
            continue
        match = _PLACEHOLDER_PATTERN.fullmatch(part)
        if match is None:
            raise AttachmentTextError("表格脱敏结果包含不支持的占位符")
        label = match.group(1)
        key = (label, cell_raw)
        placeholder = stable.get(key)
        if placeholder is None:
            while True:
                counters[label] += 1
                placeholder = f"<{label}:{counters[label]}>"
                if placeholder not in value and placeholder not in projected_map:
                    break
            stable[key] = placeholder
            projected_map[placeholder] = cell_raw
        rendered.append(placeholder)
    return "".join(rendered), projected_map


async def _redact_delimited_file(
    source: Path,
    output: Path,
    service,
    *,
    tenant: str,
    legacy_table_rules: bool = False,
) -> tuple[dict[str, object], dict[str, str]]:
    """Scan once, keeping the original CSV quoting and source positions."""
    text = decode_text(source.read_bytes())
    body = await redact_extracted_text(
        text, service, tenant=tenant, format_hint=source.suffix.lower(),
        legacy_table_rules=legacy_table_rules,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(str(body["redacted_text"]), encoding="utf-8", newline="")
    return body, dict(body.get("replacement_map", {}))


def _redacted_segments(text, body):
    """Parse and verify the actual output once for all workbook cells."""
    mapping = dict(body.get("replacement_map", {}))
    redacted = str(body["redacted_text"])
    pattern = re.compile("(" + "|".join(
        re.escape(token) for token in sorted(mapping, key=len, reverse=True)
    ) + ")") if mapping else None
    parts = pattern.split(redacted) if pattern else [redacted]
    segments = [(part, mapping.get(part, part)) for part in parts if part]
    if "".join(raw for _, raw in segments) != text:
        raise AttachmentTextError("附件脱敏结果无法还原原文")
    offset, positioned = 0, []
    for part, raw in segments:
        positioned.append((offset, offset + len(raw), part, raw, part in mapping))
        offset += len(raw)
    return [item[0] for item in positioned], positioned


def _project_text_slice(text, body, start, end, *, segments=None):
    """Project actual document masks to one cell, including cross-cell masks."""
    starts, positioned = segments if segments is not None else _redacted_segments(text, body)
    rendered, local_map = [], {}
    index = max(0, bisect_right(starts, start) - 1)
    for offset, stop, part, raw, masked in islice(positioned, index, None):
        if offset >= end:
            break
        a, b = max(start, offset), min(end, offset + len(raw))
        if b > a:
            value = raw[a - offset:b - offset]
            if masked:
                label = _PLACEHOLDER_PATTERN.fullmatch(part)
                if label is None:
                    raise AttachmentTextError("表格脱敏结果包含不支持的占位符")
                token = f"<{label.group(1)}:{len(local_map) + 1}>"
                while token in text[start:end] or token in local_map:
                    token = f"<{label.group(1)}:{int(token.rsplit(':', 1)[1][:-1]) + 1}>"
                local_map[token] = value
                rendered.append(token)
            else:
                rendered.append(value)
    return "".join(rendered), local_map


async def _redact_xlsx(
    source: Path,
    output: Path,
    service,
    *,
    tenant: str,
    legacy_table_rules: bool = False,
) -> tuple[dict[str, object], dict[str, str]]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise AttachmentTextError(
            "回写 .xlsx 需要额外安装 openpyxl：python -m pip install openpyxl"
        ) from exc
    try:
        workbook = load_workbook(source, data_only=False, keep_links=True)
    except Exception as exc:
        raise AttachmentTextError(f"无法打开 Excel：{type(exc).__name__}") from exc

    try:
        text, cells = _xlsx_text_and_cells(workbook)
        body = await redact_extracted_text(
            text, service, tenant=tenant, format_hint=".xlsx",
            legacy_table_rules=legacy_table_rules,
        )
        remapper = PlaceholderRemapper(text)
        segments = _redacted_segments(text, body)
        for cell, start, end in cells:
            if start == end or cell.data_type == "f":
                continue
            value, mapping = _project_text_slice(text, body, start, end, segments=segments)
            value = remapper.remap(value, mapping)
            if value != text[start:end]:
                cell.value = value
        output.parent.mkdir(parents=True, exist_ok=True)
        workbook.save(output)
    finally:
        workbook.close()
    return body, dict(remapper.mapping)


async def process_batch(
    root: Path,
    *,
    dictionary_path: Path | None,
    tenant: str,
    case_filter: str | None = None,
) -> dict[str, object]:
    settings = Settings.load()
    service, configured_detectors = build_service(settings, dictionary_path=dictionary_path)
    started = datetime.now().astimezone()
    results: list[dict[str, object]] = []
    try:
        case_dirs = [path for path in sorted(root.iterdir()) if path.is_dir()]
        for case_dir in case_dirs:
            if case_filter and case_dir.name != case_filter:
                continue
            before_dir = case_dir / "before"
            if not before_dir.is_dir():
                continue
            output_dir = case_dir / "privacy_gateway"
            output_dir.mkdir(parents=True, exist_ok=True)
            sources = sorted(path for path in before_dir.rglob("*") if path.is_file())
            for source in sources:
                relative = source.relative_to(before_dir)
                file_output_dir = output_dir / relative.parent
                output, output_format = _output_path(source, file_output_dir)
                map_path = output.with_name(output.name + ".replacement_map.json")
                item: dict[str, object] = {
                    "case": case_dir.name,
                    "source": relative.as_posix(),
                    "output": output.relative_to(case_dir).as_posix(),
                    "output_format": output_format,
                    "replacement_map": map_path.relative_to(case_dir).as_posix(),
                }
                try:
                    if source.suffix.lower() == ".xlsx":
                        body, replacement_map = await _redact_xlsx(
                            source,
                            output,
                            service,
                            tenant=tenant,
                        )
                    else:
                        body, replacement_map = await _redact_text_file(
                            source,
                            output,
                            service,
                            tenant=tenant,
                        )
                    map_path.parent.mkdir(parents=True, exist_ok=True)
                    map_path.write_text(
                        json.dumps(
                            {
                                "source": relative.as_posix(),
                                "redacted_output": output.relative_to(case_dir).as_posix(),
                                "replacement_map": replacement_map,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    summary = body.get("summary", {})
                    item.update(
                        {
                            "status": "success",
                            "finding_count": summary.get("finding_count", 0),
                            "by_label": summary.get("by_label", {}),
                            "used_detectors": _used_detectors(body),
                        }
                    )
                except (AttachmentTextError, OSError, RuntimeError, TypeError, ValueError) as exc:
                    item.update({"status": "failed", "error": str(exc)[:500]})
                results.append(item)
    finally:
        await service.close()

    succeeded = sum(item["status"] == "success" for item in results)
    failed = len(results) - succeeded
    report = {
        "schema_version": 1,
        "started_at": started.isoformat(),
        "finished_at": datetime.now().astimezone().isoformat(),
        "root": str(root),
        "configured_detectors": sorted(configured_detectors),
        "tenant": tenant,
        "totals": {
            "files": len(results),
            "succeeded": succeeded,
            "failed": failed,
        },
        "files": results,
    }
    for case_dir in sorted(root.iterdir()):
        case_items = [item for item in results if item["case"] == case_dir.name]
        if not case_items:
            continue
        report_path = case_dir / "privacy_gateway" / "batch_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        case_report = dict(report)
        case_report["files"] = case_items
        case_report["totals"] = {
            "files": len(case_items),
            "succeeded": sum(item["status"] == "success" for item in case_items),
            "failed": sum(item["status"] == "failed" for item in case_items),
        }
        report_path.write_text(
            json.dumps(case_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return report


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Batch-convert attachments under attachments/*/before and redact them directly."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(r"examples/attachments"),
        help="Attachment root (default: %(default)s)",
    )
    parser.add_argument("--case", help="Only process one case directory")
    parser.add_argument("--tenant", default="default")
    parser.add_argument(
        "--dictionary",
        type=Path,
        default=project_root / "policies" / "dictionary.example.yaml",
        help="Dictionary YAML (default: policies/dictionary.example.yaml)",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = args.root.expanduser().resolve()
    dictionary = args.dictionary.expanduser().resolve() if args.dictionary else None
    if not root.is_dir():
        print(f"ERROR: 附件根目录不存在：{root}", file=sys.stderr)
        return 2
    try:
        report = asyncio.run(
            process_batch(
                root,
                dictionary_path=dictionary,
                tenant=args.tenant,
                case_filter=args.case,
            )
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    totals = report["totals"]
    print(
        f"完成：文件 {totals['files']} 个，成功 {totals['succeeded']} 个，"
        f"失败 {totals['failed']} 个；配置检测器={','.join(report['configured_detectors'])}"
    )
    return 0 if totals["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
