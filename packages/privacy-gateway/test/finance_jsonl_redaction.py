"""Batch-redact finance JSONL records with the in-process privacy service."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from privacy_gateway.config import Settings
from privacy_gateway.models import DetectionUnavailable
from privacy_gateway.redaction import restore_placeholders
from privacy_gateway.runtime import build_service

DEFAULT_INPUT = Path(r"data/finance_test_1000.jsonl")
TAXONOMY_VERSION = "coarse-v1"
EXCEL_CELL_LIMIT = 32_767
ILLEGAL_EXCEL_CHARS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")


@dataclass(frozen=True)
class Record:
    record_id: str
    text: str
    metadata: dict[str, object]


@dataclass(frozen=True)
class BatchRecord:
    record: Record
    start: int
    end: int


@dataclass(frozen=True)
class TextBatch:
    records: tuple[BatchRecord, ...]
    text: str
    separator: str


def load_records(path: Path) -> list[Record]:
    records = []
    seen = set()
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict) or not isinstance(item.get("input"), str):
            raise ValueError(f"Invalid record at line {index + 1}")
        sample_id = item.get("sample_id", index + 1)
        record_id = f"finance_{int(sample_id):06d}"
        if record_id in seen:
            raise ValueError(f"Duplicate record id: {record_id}")
        seen.add(record_id)
        records.append(Record(record_id, item["input"], dict(item)))
    return records


def build_batches(records: list[Record], max_chars: int) -> list[TextBatch]:
    if max_chars < 100:
        raise ValueError("batch_chars must be at least 100")
    batches = []
    current: list[Record] = []
    current_chars = 0

    def flush() -> None:
        nonlocal current, current_chars
        if not current:
            return
        separator = f"\n⟦FINANCE_RECORD_BOUNDARY_{len(batches):06d}⟧\n"
        parts = []
        positions = []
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
        projected = current_chars + len(record.text) + (42 if current else 0)
        if current and projected > max_chars:
            flush()
        current.append(record)
        current_chars += len(record.text) + (42 if len(current) > 1 else 0)
    flush()
    return batches


def load_checkpoint(path: Path) -> dict[str, dict[str, object]]:
    results = {}
    if not path.is_file():
        return results
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid checkpoint at line {line_number}") from exc
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            results[item["id"]] = item
    return results


def append_checkpoint(path: Path, item: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def compact_checkpoint(path: Path, results: dict[str, dict[str, object]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for item in results.values():
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    temporary.replace(path)


def pending_records(
    records: list[Record], results: dict[str, dict[str, object]]
) -> list[Record]:
    return [
        record
        for record in records
        if results.get(record.record_id, {}).get("status") != "success"
        or results.get(record.record_id, {}).get("taxonomy_version") != TAXONOMY_VERSION
    ]


def local_findings(
    findings: list[dict[str, object]], batch_record: BatchRecord
) -> list[dict[str, object]]:
    result = []
    for finding in findings:
        try:
            start, end = int(finding["start"]), int(finding["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if batch_record.start <= start and end <= batch_record.end:
            local = dict(finding)
            local["start"] = start - batch_record.start
            local["end"] = end - batch_record.start
            result.append(local)
    return result


async def redact_batch(service: Any, batch: TextBatch) -> list[dict[str, object]]:
    started = perf_counter()
    response = await service.redact(
        batch.text,
        tenant="default",
        request_id=f"finance-batch-{uuid4().hex}",
    )
    body = response.body
    redacted_parts = str(body["redacted_text"]).split(batch.separator)
    model_parts = str(body.get("model_text", body["redacted_text"])).split(batch.separator)
    if len(redacted_parts) != len(batch.records) or len(model_parts) != len(batch.records):
        raise ValueError("Record boundary changed during redaction")
    findings = [item for item in body.get("findings", []) if isinstance(item, dict)]
    replacement_map = {
        str(token): str(value)
        for token, value in dict(body.get("replacement_map", {})).items()
    }
    elapsed_ms = int((perf_counter() - started) * 1000)
    results = []
    for index, batch_record in enumerate(batch.records):
        redacted = redacted_parts[index]
        local_map = {
            token: value for token, value in replacement_map.items() if token in redacted
        }
        per_record_findings = local_findings(findings, batch_record)
        results.append(
            {
                "id": batch_record.record.record_id,
                "metadata": batch_record.record.metadata,
                "text": batch_record.record.text,
                "status": "success",
                "taxonomy_version": TAXONOMY_VERSION,
                "redacted_text": redacted,
                "model_text": model_parts[index],
                "replacement_map": local_map,
                "restoration_ok": restore_placeholders(redacted, local_map)
                == batch_record.record.text,
                "findings": per_record_findings,
                "summary": {
                    "finding_count": len(per_record_findings),
                    "by_label": dict(
                        sorted(Counter(str(item["label"]) for item in per_record_findings).items())
                    ),
                },
                "elapsed_ms": elapsed_ms,
            }
        )
    return results


async def redact_with_retry(
    service: Any,
    batch: TextBatch,
    retry_delays: tuple[float, ...] = (5.0, 15.0, 30.0, 60.0),
) -> list[dict[str, object]]:
    for attempt in range(len(retry_delays) + 1):
        try:
            return await redact_batch(service, batch)
        except DetectionUnavailable:
            if attempt == len(retry_delays):
                raise
            await asyncio.sleep(retry_delays[attempt])
    raise AssertionError("unreachable")


def failed_results(batch: TextBatch, exc: Exception) -> list[dict[str, object]]:
    details = getattr(exc, "details", None)
    return [
        {
            "id": item.record.record_id,
            "metadata": item.record.metadata,
            "text": item.record.text,
            "status": "failed",
            "taxonomy_version": TAXONOMY_VERSION,
            "redacted_text": "",
            "model_text": "",
            "replacement_map": {},
            "restoration_ok": False,
            "findings": [],
            "summary": {"finding_count": 0, "by_label": {}},
            "error_type": type(exc).__name__,
            "error": str(exc)[:500],
            "error_details": details if isinstance(details, dict) else {},
        }
        for item in batch.records
    ]


async def process(
    records: list[Record],
    checkpoint: Path,
    *,
    workers: int,
    batch_chars: int,
) -> dict[str, dict[str, object]]:
    results = load_checkpoint(checkpoint)
    pending = pending_records(records, results)
    if not pending:
        return results
    service, _ = build_service(Settings.load())
    batches = build_batches(pending, batch_chars)
    completed = 0
    try:
        for start in range(0, len(batches), workers):
            group = batches[start : start + workers]

            async def run(batch: TextBatch) -> list[dict[str, object]]:
                try:
                    return await redact_with_retry(service, batch)
                except Exception as exc:  # noqa: BLE001
                    return failed_results(batch, exc)

            for batch_results in await asyncio.gather(*(run(batch) for batch in group)):
                for item in batch_results:
                    results[str(item["id"])] = item
                    append_checkpoint(checkpoint, item)
                    completed += 1
            failures = sum(item.get("status") == "failed" for item in results.values())
            print(
                f"进度 {completed}/{len(pending)}；批次 {min(start + workers, len(batches))}/"
                f"{len(batches)}；失败 {failures}",
                file=sys.stderr,
                flush=True,
            )
    finally:
        await service.close()
    compact_checkpoint(checkpoint, results)
    return results


def excel_safe(value: object) -> str:
    text = ILLEGAL_EXCEL_CHARS.sub("", str(value))
    return text if len(text) <= EXCEL_CELL_LIMIT else text[:EXCEL_CELL_LIMIT]


def write_outputs(
    output_dir: Path,
    records: list[Record],
    results: dict[str, dict[str, object]],
) -> dict[str, object]:
    from openpyxl import Workbook

    output_dir.mkdir(parents=True, exist_ok=True)
    records_dir = output_dir / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    combined_path = output_dir / "finance_redaction_results.jsonl"
    excel_path = output_dir / "finance_redaction_results.xlsx"
    labels = Counter()
    statuses = Counter()
    restoration_failures = 0
    with combined_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            item = results.get(record.record_id, {})
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            (records_dir / f"{record.record_id}.json").write_text(
                json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            statuses[str(item.get("status", "missing"))] += 1
            labels.update(item.get("summary", {}).get("by_label", {}))
            restoration_failures += item.get("status") == "success" and not item.get(
                "restoration_ok"
            )

    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("脱敏结果")
    sheet.append(["id", "原始输入", "脱敏结果", "模型输入", "replacement_map", "状态"])
    for record in records:
        item = results.get(record.record_id, {})
        sheet.append(
            [
                record.record_id,
                excel_safe(record.text),
                excel_safe(item.get("redacted_text", "")),
                excel_safe(item.get("model_text", "")),
                excel_safe(json.dumps(item.get("replacement_map", {}), ensure_ascii=False)),
                item.get("status", "missing"),
            ]
        )
    workbook.save(excel_path)
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "taxonomy_version": TAXONOMY_VERSION,
        "records": len(records),
        "status": dict(statuses),
        "restoration_failures": restoration_failures,
        "by_label": dict(labels.most_common()),
        "combined_jsonl": str(combined_path),
        "excel": str(excel_path),
        "records_dir": str(records_dir),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-chars", type=int, default=1200)
    args = parser.parse_args()
    input_path = args.input.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else input_path.parent / "privacy_gateway_finance_results"
    )
    records = load_records(input_path)
    checkpoint = output_dir / "finance_redaction_checkpoint.jsonl"
    results = asyncio.run(
        process(records, checkpoint, workers=args.workers, batch_chars=args.batch_chars)
    )
    summary = write_outputs(output_dir, records, results)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"].get("success") == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
