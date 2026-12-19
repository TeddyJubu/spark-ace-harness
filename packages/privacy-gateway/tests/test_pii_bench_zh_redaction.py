from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from privacy_gateway.models import DetectionUnavailable


def load_script():
    path = Path(__file__).parents[1] / "test" / "pii_bench_zh_redaction.py"
    spec = importlib.util.spec_from_file_location("pii_bench_zh_redaction", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_load_records_validates_entities(tmp_path: Path) -> None:
    script = load_script()
    path = tmp_path / "sample.jsonl"
    row = {
        "id": "one",
        "text": "联系人张三，电话13800138000",
        "entities": [
            {"text": "张三", "type": "person", "start": 3, "end": 5},
            {"text": "13800138000", "type": "phone", "start": 8, "end": 19},
        ],
    }
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    records = script.load_records(tmp_path)
    assert records[0].record_id == "one"
    assert [entity.entity_type for entity in records[0].entities] == ["person", "phone"]


def test_load_records_can_select_one_source_file(tmp_path: Path) -> None:
    script = load_script()
    selected = tmp_path / "selected.jsonl"
    ignored = tmp_path / "ignored.jsonl"
    selected.write_text(
        json.dumps({"id": "selected", "text": "text", "entities": []}) + "\n",
        encoding="utf-8",
    )
    ignored.write_text(
        json.dumps({"id": "ignored", "text": "text", "entities": []}) + "\n",
        encoding="utf-8",
    )
    records = script.load_records(tmp_path, source_file=selected)
    assert [record.record_id for record in records] == ["selected"]


def test_batches_preserve_record_positions() -> None:
    script = load_script()
    records = [
        script.DatasetRecord("a", "联系人张三", "a.jsonl", ()),
        script.DatasetRecord("b", "邮箱a@b.com", "a.jsonl", ()),
    ]
    batch = script.build_batches(records, 1_000)[0]
    assert batch.text[batch.records[0].start : batch.records[0].end] == "联系人张三"
    assert batch.text[batch.records[1].start : batch.records[1].end] == "邮箱a@b.com"
    assert len(batch.text.split(batch.separator)) == 2


def test_entity_metrics_distinguish_labels_boundaries_and_false_positives() -> None:
    script = load_script()
    item = {
        "entities": [
            {"text": "张三", "entity_type": "person", "start": 0, "end": 2},
            {"text": "13800138000", "entity_type": "phone", "start": 3, "end": 14},
            {"text": "a@b.com", "entity_type": "email", "start": 15, "end": 22},
        ],
        "findings": [
            {"label": "person", "start": 0, "end": 2, "action": "mask"},
            {"label": "identifier", "start": 3, "end": 14, "action": "mask"},
            {"label": "contact", "start": 15, "end": 21, "action": "mask"},
            {"label": "date", "start": 23, "end": 33, "action": "mask"},
        ],
    }
    result = script.evaluate_record(item)
    assert result["strict_tp"] == 1
    assert result["wrong_label"] == 1
    assert result["boundary"] == 1
    assert result["false_positive"] == 1


def test_failed_records_count_as_missed_entities() -> None:
    script = load_script()
    record = script.DatasetRecord(
        "failed",
        "张三",
        "sample.jsonl",
        (script.ExpectedEntity("张三", "person", 0, 2),),
    )
    metrics = script.build_metrics(
        [record],
        {
            "failed": {
                "id": "failed",
                "status": "failed",
                "error_type": "TimeoutError",
                "error": "timeout",
            }
        },
    )
    assert metrics["expected_entities"] == 1
    assert metrics["missed"] == 1
    assert metrics["recall"] == 0


def test_pending_records_retries_failures_and_skips_successes() -> None:
    script = load_script()
    records = [
        script.DatasetRecord("success", "a", "sample.jsonl", ()),
        script.DatasetRecord("failed", "b", "sample.jsonl", ()),
        script.DatasetRecord("missing", "c", "sample.jsonl", ()),
    ]
    prior = {
        "success": {
            "id": "success",
            "status": "success",
            "taxonomy_version": script.TAXONOMY_VERSION,
        },
        "failed": {"id": "failed", "status": "failed"},
    }
    assert [item.record_id for item in script.pending_records(records, prior)] == [
        "failed",
        "missing",
    ]


def test_pending_records_retries_old_taxonomy_checkpoint() -> None:
    script = load_script()
    record = script.DatasetRecord("old", "a", "sample.jsonl", ())
    prior = {"old": {"id": "old", "status": "success"}}
    assert script.pending_records([record], prior) == [record]


def test_compact_checkpoint_keeps_latest_result_per_id(tmp_path: Path) -> None:
    script = load_script()
    checkpoint = tmp_path / "checkpoint.jsonl"
    results = {
        "one": {"id": "one", "status": "success"},
        "two": {"id": "two", "status": "failed"},
    }
    script.compact_checkpoint(checkpoint, results)
    rows = [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines()]
    assert rows == list(results.values())


@pytest.mark.asyncio
async def test_redact_batch_retries_detector_outage(monkeypatch) -> None:
    script = load_script()
    record = script.DatasetRecord("one", "text", "sample.jsonl", ())
    batch = script.build_batches([record], 100)[0]
    attempts = 0

    async def fake_redact_batch(service, current_batch, configured_detectors):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise DetectionUnavailable("temporary outage")
        return [{"id": current_batch.records[0].record.record_id, "status": "success"}]

    monkeypatch.setattr(script, "redact_batch", fake_redact_batch)
    result = await script.redact_batch_with_retry(
        object(), batch, {"local_llm"}, retry_delays=(0,)
    )
    assert attempts == 2
    assert result[0]["status"] == "success"
