"""Redact and evaluate the annotated pii-bench-zh JSONL dataset."""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from privacy_gateway.config import Settings
from privacy_gateway.models import DetectionUnavailable
from privacy_gateway.runtime import build_service

DEFAULT_DATA_DIR = Path(r"data/pii-bench-zh")
DEFAULT_BATCH_CHARS = 1_200
TAXONOMY_VERSION = "coarse-v1"
EXCEL_CELL_LIMIT = 32_767
ILLEGAL_EXCEL_CHARS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")

EXPECTED_LABELS: dict[str, set[str]] = {
    "person": {"person"},
    "phone": {"contact"},
    "address": {"address"},
    "email": {"contact"},
    "id_number": {"identifier"},
    "bank_card": {"account"},
    "passport": {"identifier"},
    "license_plate": {"identifier"},
}


@dataclass(frozen=True)
class ExpectedEntity:
    text: str
    entity_type: str
    start: int
    end: int


@dataclass(frozen=True)
class DatasetRecord:
    record_id: str
    text: str
    source_file: str
    entities: tuple[ExpectedEntity, ...]


@dataclass(frozen=True)
class BatchRecord:
    record: DatasetRecord
    start: int
    end: int


@dataclass(frozen=True)
class TextBatch:
    records: tuple[BatchRecord, ...]
    text: str
    separator: str


def load_records(
    data_dir: Path,
    limit: int | None = None,
    source_file: Path | None = None,
) -> list[DatasetRecord]:
    records: list[DatasetRecord] = []
    seen_ids: set[str] = set()
    paths = [source_file] if source_file is not None else sorted(data_dir.glob("*.jsonl"))
    for path in paths:
        if path is None or not path.is_file():
            raise ValueError(f"Dataset file does not exist: {path}")
        if path.suffix.lower() != ".jsonl":
            raise ValueError(f"Dataset file must use .jsonl: {path}")
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            record_id = str(row["id"])
            text = row["text"]
            if not isinstance(text, str):
                raise TypeError(f"text is not a string at {path}:{line_number}")
            if record_id in seen_ids:
                raise ValueError(f"Duplicate id: {record_id}")
            seen_ids.add(record_id)
            entities: list[ExpectedEntity] = []
            for entity in row.get("entities", []):
                expected = ExpectedEntity(
                    text=str(entity["text"]),
                    entity_type=str(entity["type"]),
                    start=int(entity["start"]),
                    end=int(entity["end"]),
                )
                if text[expected.start : expected.end] != expected.text:
                    raise ValueError(f"Invalid entity offset at {path}:{line_number}")
                entities.append(expected)
            records.append(
                DatasetRecord(
                    record_id=record_id,
                    text=text,
                    source_file=path.name,
                    entities=tuple(entities),
                )
            )
            if limit is not None and len(records) >= limit:
                return records
    return records


def build_batches(records: list[DatasetRecord], max_chars: int) -> list[TextBatch]:
    if max_chars < 100:
        raise ValueError("batch_chars must be at least 100")
    batches: list[TextBatch] = []
    current: list[DatasetRecord] = []
    current_chars = 0

    def flush() -> None:
        nonlocal current, current_chars
        if not current:
            return
        separator = f"\n␞PII_RECORD_BOUNDARY_{len(batches):06d}␞\n"
        parts: list[str] = []
        positions: list[BatchRecord] = []
        cursor = 0
        for index, record in enumerate(current):
            if index:
                parts.append(separator)
                cursor += len(separator)
            start = cursor
            parts.append(record.text)
            cursor += len(record.text)
            positions.append(BatchRecord(record, start, cursor))
        batches.append(TextBatch(tuple(positions), "".join(parts), separator))
        current = []
        current_chars = 0

    for record in records:
        projected = current_chars + len(record.text) + (40 if current else 0)
        if current and projected > max_chars:
            flush()
        current.append(record)
        current_chars += len(record.text) + (40 if len(current) > 1 else 0)
    flush()
    return batches


def load_checkpoint(path: Path) -> dict[str, dict[str, object]]:
    results: dict[str, dict[str, object]] = {}
    if not path.is_file():
        return results
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid checkpoint JSON at line {line_number}") from exc
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            results[item["id"]] = item
    return results


def append_checkpoint(path: Path, item: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file_handle:
        file_handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def pending_records(
    records: list[DatasetRecord],
    prior: dict[str, dict[str, object]],
) -> list[DatasetRecord]:
    """Retry missing and failed rows while preserving successful checkpoint results."""
    return [
        record
        for record in records
        if prior.get(record.record_id, {}).get("status") != "success"
        or prior.get(record.record_id, {}).get("taxonomy_version") != TAXONOMY_VERSION
    ]


def compact_checkpoint(path: Path, results: dict[str, dict[str, object]]) -> None:
    """Keep one latest result per ID after a completed processing pass."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as file_handle:
        for item in results.values():
            file_handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    temporary_path.replace(path)


def _record_result(
    batch_record: BatchRecord,
    redacted_text: str,
    findings: list[dict[str, object]],
    *,
    elapsed_ms: int,
    configured_detectors: set[str],
) -> dict[str, object]:
    local_findings = []
    for finding in findings:
        start = int(finding["start"])
        end = int(finding["end"])
        if batch_record.start <= start and end <= batch_record.end:
            local = dict(finding)
            local["start"] = start - batch_record.start
            local["end"] = end - batch_record.start
            local_findings.append(local)
    by_label = Counter(
        str(finding["label"])
        for finding in local_findings
        if finding.get("action") == "mask"
    )
    used_detectors = sorted(
        {
            detector
            for finding in local_findings
            for detector in finding.get("detectors", [])
            if isinstance(detector, str)
        }
    )
    record = batch_record.record
    return {
        "id": record.record_id,
        "source_file": record.source_file,
        "original_text": record.text,
        "redacted_text": redacted_text,
        "entities": [asdict(entity) for entity in record.entities],
        "findings": local_findings,
        "summary": {
            "finding_count": len(local_findings),
            "by_label": dict(sorted(by_label.items())),
        },
        "detectors": used_detectors,
        "configured_detectors": sorted(configured_detectors),
        "status": "success",
        "taxonomy_version": TAXONOMY_VERSION,
        "changed": redacted_text != record.text,
        "elapsed_ms": elapsed_ms,
    }


async def redact_batch(
    service: Any,
    batch: TextBatch,
    configured_detectors: set[str],
) -> list[dict[str, object]]:
    started = perf_counter()
    response = await service.redact(
        batch.text,
        tenant="default",
        request_id=f"pii-bench-{uuid4().hex}",
    )
    body = response.body
    redacted_parts = str(body["redacted_text"]).split(batch.separator)
    if len(redacted_parts) != len(batch.records):
        raise ValueError("Record boundary was changed during redaction")
    findings = [item for item in body.get("findings", []) if isinstance(item, dict)]
    elapsed_ms = int((perf_counter() - started) * 1000)
    return [
        _record_result(
            batch_record,
            redacted_parts[index],
            findings,
            elapsed_ms=elapsed_ms,
            configured_detectors=configured_detectors,
        )
        for index, batch_record in enumerate(batch.records)
    ]


async def redact_batch_with_retry(
    service: Any,
    batch: TextBatch,
    configured_detectors: set[str],
    *,
    retry_delays: tuple[float, ...] = (5.0, 15.0, 30.0, 60.0),
) -> list[dict[str, object]]:
    """Retry transient detector outages without creating a single-record request storm."""
    for attempt in range(len(retry_delays) + 1):
        try:
            return await redact_batch(service, batch, configured_detectors)
        except DetectionUnavailable:
            if attempt == len(retry_delays):
                raise
            await asyncio.sleep(retry_delays[attempt])
    raise AssertionError("unreachable")


def failed_result(record: DatasetRecord, exc: Exception) -> dict[str, object]:
    details = getattr(exc, "details", None)
    return {
        "id": record.record_id,
        "source_file": record.source_file,
        "original_text": record.text,
        "redacted_text": "",
        "entities": [asdict(entity) for entity in record.entities],
        "findings": [],
        "status": "failed",
        "taxonomy_version": TAXONOMY_VERSION,
        "changed": False,
        "error_type": type(exc).__name__,
        "error": str(exc)[:500],
        "error_details": details if isinstance(details, dict) else {},
    }


async def process_batch_with_fallback(
    service: Any,
    batch: TextBatch,
    configured_detectors: set[str],
) -> list[dict[str, object]]:
    try:
        return await redact_batch_with_retry(service, batch, configured_detectors)
    except DetectionUnavailable as exc:
        return [failed_result(batch_record.record, exc) for batch_record in batch.records]
    except Exception:  # noqa: BLE001
        results = []
        for batch_record in batch.records:
            single = build_batches([batch_record.record], max(len(batch_record.record.text), 100))[0]
            try:
                results.extend(
                    await redact_batch_with_retry(service, single, configured_detectors)
                )
            except Exception as exc:  # noqa: BLE001
                results.append(failed_result(batch_record.record, exc))
        return results


async def process_records(
    records: list[DatasetRecord],
    *,
    checkpoint_path: Path,
    dictionary_path: Path | None,
    workers: int,
    batch_chars: int,
    resume: bool,
) -> dict[str, dict[str, object]]:
    prior = load_checkpoint(checkpoint_path) if resume else {}
    if not resume and checkpoint_path.exists():
        checkpoint_path.unlink()
    pending = pending_records(records, prior)
    if not pending:
        return prior

    settings = Settings.load()
    service, configured_detectors = build_service(settings, dictionary_path=dictionary_path)
    batches = build_batches(pending, batch_chars)
    completed = 0

    async def run_batch(batch: TextBatch) -> list[dict[str, object]]:
        return await process_batch_with_fallback(service, batch, configured_detectors)

    try:
        for start in range(0, len(batches), workers):
            group = batches[start : start + workers]
            for batch_results in await asyncio.gather(*(run_batch(batch) for batch in group)):
                for item in batch_results:
                    prior[str(item["id"])] = item
                    append_checkpoint(checkpoint_path, item)
                    completed += 1
            failures = sum(value.get("status") == "failed" for value in prior.values())
            print(
                f"进度 {completed}/{len(pending)}；批次 {min(start + workers, len(batches))}/"
                f"{len(batches)}；失败 {failures}",
                file=sys.stderr,
                flush=True,
            )
    finally:
        await service.close()
    compact_checkpoint(checkpoint_path, prior)
    return prior


def excel_safe(value: object) -> str:
    text = ILLEGAL_EXCEL_CHARS.sub("", str(value))
    if len(text) <= EXCEL_CELL_LIMIT:
        return text
    marker = "\n[内容超过 Excel 单元格限制，已截断]"
    return text[: EXCEL_CELL_LIMIT - len(marker)] + marker


def write_excel(path: Path, records: list[DatasetRecord], results: dict[str, dict[str, object]]) -> None:
    try:
        from openpyxl import Workbook
    except ImportError as exc:
        raise RuntimeError("生成 Excel 需要安装 openpyxl") from exc
    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("脱敏结果")
    sheet.append(["id", "原始输入", "脱敏结果"])
    for record in records:
        result = results.get(record.record_id, {})
        sheet.append(
            [
                excel_safe(record.record_id),
                excel_safe(record.text),
                excel_safe(result.get("redacted_text", "")),
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def overlaps(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return left[0] < right[1] and right[0] < left[1]


def evaluate_record(item: dict[str, object]) -> dict[str, object]:
    expected = [entity for entity in item.get("entities", []) if isinstance(entity, dict)]
    predictions = [
        finding
        for finding in item.get("findings", [])
        if isinstance(finding, dict) and finding.get("action") == "mask"
    ]
    used_predictions: set[int] = set()
    strict_tp = 0
    exact_span_wrong_label = 0
    boundary_covered = 0
    missed = 0
    per_type: Counter[tuple[str, str]] = Counter()
    misses: list[dict[str, object]] = []

    for entity in expected:
        expected_span = (int(entity["start"]), int(entity["end"]))
        compatible = EXPECTED_LABELS.get(str(entity["entity_type"]), set())
        exact = [
            (index, finding)
            for index, finding in enumerate(predictions)
            if index not in used_predictions
            and (int(finding["start"]), int(finding["end"])) == expected_span
        ]
        strict = next(
            (
                (index, finding)
                for index, finding in exact
                if str(finding.get("label")) in compatible
            ),
            None,
        )
        entity_type = str(entity["entity_type"])
        if strict is not None:
            used_predictions.add(strict[0])
            strict_tp += 1
            per_type[(entity_type, "correct")] += 1
            continue
        if exact:
            used_predictions.add(exact[0][0])
            exact_span_wrong_label += 1
            per_type[(entity_type, "wrong_label")] += 1
            continue
        overlap = next(
            (
                (index, finding)
                for index, finding in enumerate(predictions)
                if index not in used_predictions
                and overlaps(
                    expected_span,
                    (int(finding["start"]), int(finding["end"])),
                )
            ),
            None,
        )
        if overlap is not None:
            used_predictions.add(overlap[0])
            boundary_covered += 1
            per_type[(entity_type, "boundary")] += 1
            continue
        missed += 1
        per_type[(entity_type, "missed")] += 1
        misses.append(entity)

    false_positives = [
        finding for index, finding in enumerate(predictions) if index not in used_predictions
    ]
    return {
        "expected": len(expected),
        "predicted": len(predictions),
        "strict_tp": strict_tp,
        "wrong_label": exact_span_wrong_label,
        "boundary": boundary_covered,
        "missed": missed,
        "false_positive": len(false_positives),
        "fully_correct": strict_tp == len(expected) and not false_positives,
        "per_type": {f"{key[0]}::{key[1]}": value for key, value in per_type.items()},
        "misses": misses,
        "false_positives": false_positives,
    }


def ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def build_metrics(
    records: list[DatasetRecord], results: dict[str, dict[str, object]]
) -> dict[str, object]:
    success = [
        results[record.record_id]
        for record in records
        if record.record_id in results and results[record.record_id].get("status") == "success"
    ]
    failures = [
        results[record.record_id]
        for record in records
        if record.record_id in results and results[record.record_id].get("status") == "failed"
    ]
    totals: Counter[str] = Counter()
    per_type: Counter[tuple[str, str]] = Counter()
    per_source: dict[str, Counter[str]] = defaultdict(Counter)
    missed_samples: list[dict[str, object]] = []
    false_positive_samples: list[dict[str, object]] = []
    labels: Counter[str] = Counter()
    detectors: Counter[str] = Counter()

    failed_ids = {str(item.get("id")) for item in failures}
    for record in records:
        per_source[record.source_file]["records"] += 1
        per_source[record.source_file]["expected"] += len(record.entities)
        if record.record_id not in failed_ids:
            continue
        totals["expected"] += len(record.entities)
        totals["missed"] += len(record.entities)
        for entity in record.entities:
            per_type[(entity.entity_type, "missed")] += 1

    for item in success:
        evaluation = evaluate_record(item)
        totals.update(
            {
                key: int(evaluation[key])
                for key in (
                    "expected",
                    "predicted",
                    "strict_tp",
                    "wrong_label",
                    "boundary",
                    "missed",
                    "false_positive",
                )
            }
        )
        totals["fully_correct_records"] += int(bool(evaluation["fully_correct"]))
        for key, value in evaluation["per_type"].items():
            entity_type, status = key.split("::", 1)
            per_type[(entity_type, status)] += int(value)
        source = str(item.get("source_file"))
        per_source[source]["strict_tp"] += int(evaluation["strict_tp"])
        per_source[source]["false_positive"] += int(evaluation["false_positive"])
        if len(missed_samples) < 100:
            missed_samples.extend(
                {
                    "id": item.get("id"),
                    "type": entity.get("entity_type"),
                    "text": entity.get("text"),
                    "original": str(item.get("original_text", ""))[:180],
                }
                for entity in evaluation["misses"][: 100 - len(missed_samples)]
            )
        if len(false_positive_samples) < 100:
            false_positive_samples.extend(
                {
                    "id": item.get("id"),
                    "label": finding.get("label"),
                    "text": str(item.get("original_text", ""))[
                        int(finding["start"]) : int(finding["end"])
                    ],
                    "original": str(item.get("original_text", ""))[:180],
                }
                for finding in evaluation["false_positives"][
                    : 100 - len(false_positive_samples)
                ]
            )
        summary = item.get("summary", {})
        if isinstance(summary, dict):
            labels.update(summary.get("by_label", {}))
        detectors.update(item.get("detectors", []))

    precision = ratio(totals["strict_tp"], totals["predicted"])
    recall = ratio(totals["strict_tp"], totals["expected"])
    f1 = ratio(2 * precision * recall, precision + recall)
    protection_recall = ratio(
        totals["strict_tp"] + totals["wrong_label"] + totals["boundary"],
        totals["expected"],
    )
    type_rows = []
    for entity_type in sorted({key[0] for key in per_type}):
        correct = per_type[(entity_type, "correct")]
        wrong = per_type[(entity_type, "wrong_label")]
        boundary = per_type[(entity_type, "boundary")]
        missed = per_type[(entity_type, "missed")]
        expected = correct + wrong + boundary + missed
        type_rows.append(
            {
                "type": entity_type,
                "expected": expected,
                "correct": correct,
                "wrong_label": wrong,
                "boundary": boundary,
                "missed": missed,
                "strict_recall": ratio(correct, expected),
                "protection_recall": ratio(correct + wrong + boundary, expected),
            }
        )
    source_rows = [
        {
            "source": source,
            "records": values["records"],
            "expected": values["expected"],
            "correct": values["strict_tp"],
            "strict_recall": ratio(values["strict_tp"], values["expected"]),
            "false_positive": values["false_positive"],
        }
        for source, values in sorted(per_source.items())
    ]
    return {
        "generated_at": datetime.now().astimezone().isoformat(),
        "records": len(records),
        "succeeded": len(success),
        "failed": len(failures),
        "fully_correct_records": totals["fully_correct_records"],
        "expected_entities": totals["expected"],
        "predicted_entities": totals["predicted"],
        "strict_true_positive": totals["strict_tp"],
        "wrong_label": totals["wrong_label"],
        "boundary": totals["boundary"],
        "missed": totals["missed"],
        "false_positive": totals["false_positive"],
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "protection_recall": protection_recall,
        "by_expected_type": type_rows,
        "by_source": source_rows,
        "by_predicted_label": dict(labels.most_common()),
        "by_detector": dict(detectors.most_common()),
        "missed_samples": missed_samples,
        "false_positive_samples": false_positive_samples,
        "failures": [
            {
                "id": item.get("id"),
                "error_type": item.get("error_type"),
                "error": item.get("error"),
                "error_details": item.get("error_details", {}),
            }
            for item in failures
        ],
    }


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def percent(value: object) -> str:
    return f"{float(value) * 100:.1f}%"


def write_report(path: Path, metrics: dict[str, object], excel_path: Path) -> None:
    type_rows = "".join(
        f"<tr><td>{esc(item['type'])}</td><td>{item['expected']}</td>"
        f"<td>{item['correct']}</td><td>{item['wrong_label']}</td>"
        f"<td>{item['boundary']}</td><td>{item['missed']}</td>"
        f"<td>{percent(item['strict_recall'])}</td>"
        f"<td>{percent(item['protection_recall'])}</td></tr>"
        for item in metrics["by_expected_type"]
    )
    source_rows = "".join(
        f"<tr><td>{esc(item['source'])}</td><td>{item['records']}</td>"
        f"<td>{item['expected']}</td><td>{item['correct']}</td>"
        f"<td>{percent(item['strict_recall'])}</td><td>{item['false_positive']}</td></tr>"
        for item in metrics["by_source"]
    )
    label_rows = "".join(
        f"<tr><td>{esc(label)}</td><td>{count}</td></tr>"
        for label, count in metrics["by_predicted_label"].items()
    )
    missed_rows = "".join(
        f"<tr><td>{esc(item['id'])}</td><td>{esc(item['type'])}</td>"
        f"<td>{esc(item['text'])}</td><td>{esc(item['original'])}</td></tr>"
        for item in metrics["missed_samples"][:50]
    ) or "<tr><td colspan='4'>无漏报样本</td></tr>"
    fp_rows = "".join(
        f"<tr><td>{esc(item['id'])}</td><td>{esc(item['label'])}</td>"
        f"<td>{esc(item['text'])}</td><td>{esc(item['original'])}</td></tr>"
        for item in metrics["false_positive_samples"][:50]
    ) or "<tr><td colspan='4'>无误报样本</td></tr>"
    failure_rows = "".join(
        f"<tr><td>{esc(item['id'])}</td><td>{esc(item['error_type'])}</td>"
        f"<td>{esc(item['error'])}</td></tr>"
        for item in metrics["failures"]
    ) or "<tr><td colspan='3'>无失败记录</td></tr>"
    generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    content = f"""<!doctype html>
<html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>pii-bench-zh 脱敏效果评估</title><style>
:root{{--bg:#f3f6f5;--paper:#fff;--ink:#192925;--muted:#65736f;--line:#d5dedb;--accent:#126758;--amber:#a26600;--red:#a43830}}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI","Microsoft YaHei",sans-serif;line-height:1.65}}header{{padding:44px max(20px,calc((100vw - 1120px)/2));color:#fff;background:#153f37;border-bottom:5px solid #d0a13a}}h1{{margin:0;font:700 2.35rem Georgia,"Microsoft YaHei",serif}}header p{{color:#d5ebe5}}.layout{{max-width:1120px;margin:auto;padding:26px 20px;display:grid;grid-template-columns:220px minmax(0,1fr);gap:22px}}nav{{position:sticky;top:16px;align-self:start;padding:16px;background:#fff;border:1px solid var(--line);border-radius:8px}}nav a{{display:block;padding:4px 0;color:var(--muted);text-decoration:none}}section{{margin-bottom:18px;padding:22px;background:#fff;border:1px solid var(--line);border-radius:8px}}h2{{margin:0 0 14px;color:#17463e}}.metrics{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}}.metric{{padding:14px;border:1px solid var(--line);border-radius:7px;background:#fafcfb}}.metric b{{display:block;color:var(--accent);font-size:1.55rem}}.callout{{padding:13px 15px;border-left:4px solid var(--amber);background:#fff5dd}}table{{width:100%;border-collapse:collapse;font-size:.87rem}}th,td{{padding:8px;border:1px solid var(--line);text-align:left;vertical-align:top}}th{{background:#eaf1ef}}.scroll{{overflow:auto}}code{{padding:1px 4px;background:#e8efec;border-radius:3px}}footer{{padding:22px;text-align:center;color:var(--muted)}}
@media(max-width:760px){{.layout{{display:block}}nav{{position:static;margin-bottom:16px}}.metrics{{grid-template-columns:1fr 1fr}}}}@media print{{body{{background:#fff}}nav{{display:none}}.layout{{display:block;max-width:none}}}}
</style></head><body><header><h1>pii-bench-zh 脱敏效果评估</h1><p>基于人工实体标注的位置级 Precision、Recall 与 F1</p></header><div class='layout'><nav><strong>目录</strong><a href='#summary'>总体指标</a><a href='#types'>分类效果</a><a href='#sources'>数据文件</a><a href='#labels'>预测标签</a><a href='#misses'>漏报样本</a><a href='#false-positive'>误报样本</a><a href='#failures'>失败记录</a><a href='#method'>评估口径</a></nav><main>
<section id='summary'><h2>总体指标</h2><div class='metrics'><div class='metric'><b>{percent(metrics['precision'])}</b>严格精确率</div><div class='metric'><b>{percent(metrics['recall'])}</b>严格召回率</div><div class='metric'><b>{percent(metrics['f1'])}</b>严格 F1</div><div class='metric'><b>{percent(metrics['protection_recall'])}</b>保护覆盖率</div><div class='metric'><b>{metrics['fully_correct_records']}</b>完全正确记录</div></div><p>记录 {metrics['records']} 条，成功 {metrics['succeeded']} 条，失败 {metrics['failed']} 条；人工标注实体 {metrics['expected_entities']} 个，预测敏感片段 {metrics['predicted_entities']} 个。</p><p>正确 {metrics['strict_true_positive']}，标签错误 {metrics['wrong_label']}，边界覆盖 {metrics['boundary']}，漏报 {metrics['missed']}，额外预测 {metrics['false_positive']}。Excel：<code>{esc(excel_path)}</code></p></section>
<section id='types'><h2>按实体类型</h2><div class='scroll'><table><thead><tr><th>类型</th><th>标注数</th><th>严格正确</th><th>标签错误</th><th>边界覆盖</th><th>漏报</th><th>严格召回</th><th>保护覆盖</th></tr></thead><tbody>{type_rows}</tbody></table></div></section>
<section id='sources'><h2>按数据文件</h2><div class='scroll'><table><thead><tr><th>来源</th><th>记录数</th><th>标注数</th><th>正确</th><th>严格召回</th><th>额外预测</th></tr></thead><tbody>{source_rows}</tbody></table></div></section>
<section id='labels'><h2>预测标签分布</h2><div class='scroll'><table><thead><tr><th>标签</th><th>次数</th></tr></thead><tbody>{label_rows}</tbody></table></div></section>
<section id='misses'><h2>漏报抽样</h2><div class='scroll'><table><thead><tr><th>ID</th><th>类型</th><th>漏报内容</th><th>原文片段</th></tr></thead><tbody>{missed_rows}</tbody></table></div></section>
<section id='false-positive'><h2>误报抽样</h2><div class='scroll'><table><thead><tr><th>ID</th><th>实际标签</th><th>额外内容</th><th>原文片段</th></tr></thead><tbody>{fp_rows}</tbody></table></div></section>
<section id='failures'><h2>失败记录</h2><div class='scroll'><table><thead><tr><th>ID</th><th>错误类型</th><th>错误信息</th></tr></thead><tbody>{failure_rows}</tbody></table></div></section>
<section id='method'><h2>评估口径</h2><div class='callout'>严格正确要求起止位置完全一致，并且标签语义兼容。保护覆盖率还包括标签错误和有重叠但边界不完全一致的结果，用于衡量敏感原值是否至少被遮挡。</div><p>银行卡使用 account；身份证、护照和车牌使用 identifier；姓名使用 person；地址使用 address；邮箱和电话使用 contact。</p></section>
</main></div><footer>生成时间：{esc(generated)}</footer></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Redact and evaluate the annotated pii-bench-zh dataset."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--source-file", type=Path, help="Only process one JSONL dataset file")
    parser.add_argument(
        "--output-dir", type=Path, help="Default: <data-dir parent>/privacy_gateway_results"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-chars", type=int, default=DEFAULT_BATCH_CHARS)
    parser.add_argument(
        "--dictionary",
        type=Path,
        default=project_root / "policies" / "dictionary.example.yaml",
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    source_file = args.source_file.expanduser().resolve() if args.source_file else None
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else data_dir.parent / "privacy_gateway_results"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "pii_bench_zh_checkpoint.jsonl"
    excel_path = output_dir / "pii_bench_zh_redaction_results.xlsx"
    report_path = output_dir / "pii_bench_zh_evaluation.html"
    metrics_path = output_dir / "pii_bench_zh_evaluation.json"
    try:
        records = load_records(data_dir, args.limit, source_file)
        if not records:
            raise ValueError("No dataset records found")
        if args.workers < 1:
            raise ValueError("workers must be at least 1")
        if args.report_only:
            results = load_checkpoint(checkpoint)
        else:
            dictionary = args.dictionary.expanduser().resolve() if args.dictionary else None
            results = asyncio.run(
                process_records(
                    records,
                    checkpoint_path=checkpoint,
                    dictionary_path=dictionary,
                    workers=args.workers,
                    batch_chars=args.batch_chars,
                    resume=not args.no_resume,
                )
            )
        write_excel(excel_path, records, results)
        metrics = build_metrics(records, results)
        metrics_path.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_report(report_path, metrics, excel_path)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"记录：{len(records)}；成功：{metrics['succeeded']}；失败：{metrics['failed']}")
    print(f"Excel：{excel_path}")
    print(f"报告：{report_path}")
    print(f"检查点：{checkpoint}")
    return 0 if metrics["succeeded"] == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
