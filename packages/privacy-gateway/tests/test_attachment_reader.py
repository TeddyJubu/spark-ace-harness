from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def load_reader():
    path = Path(__file__).parents[1] / "test" / "attachment_reader.py"
    spec = importlib.util.spec_from_file_location("attachment_reader", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_decode_text_supports_utf8_and_gb18030() -> None:
    reader = load_reader()
    assert reader.decode_text("联系人张三".encode()) == "联系人张三"
    assert reader.decode_text("联系人张三".encode("gb18030")) == "联系人张三"


def test_extract_text_reads_markdown(tmp_path: Path) -> None:
    reader = load_reader()
    source = tmp_path / "客户.md"
    source.write_text("联系人张三，邮箱test.user@example.com", encoding="utf-8")
    assert reader.extract_text(source) == source.read_text(encoding="utf-8")


def test_extract_text_rejects_unsupported_extension(tmp_path: Path) -> None:
    reader = load_reader()
    source = tmp_path / "客户.pptx"
    source.write_bytes(b"pptx")
    try:
        reader.extract_text(source)
    except reader.AttachmentTextError as exc:
        assert "支持的附件类型" in str(exc)
    else:
        raise AssertionError("unsupported extension should fail")


def rules_only_service():
    from privacy_gateway.audit import AuditLogger
    from privacy_gateway.detectors import DetectorOrchestrator
    from privacy_gateway.detectors.rules import RulesDetector
    from privacy_gateway.policy import PolicyEngine, load_policy
    from privacy_gateway.redaction import TextTransformer
    from privacy_gateway.service import PrivacyRedactionService

    root = Path(__file__).parents[1]
    document = load_policy(root / "policies/default.yaml")
    document.routes[0].detectors["local_llm"].enabled = False
    policy = PolicyEngine(document)
    return PrivacyRedactionService(
        policy=policy, orchestrator=DetectorOrchestrator({"rules": RulesDetector()}, policy),
        transformer=TextTransformer(), audit=AuditLogger(),
    )


@pytest.mark.asyncio
async def test_csv_batch_masks_once_with_global_offsets_and_preserves_original_quoting(tmp_path):
    from privacy_gateway.redaction import restore_placeholders

    reader = load_reader()
    source, output = tmp_path / "sales.csv", tmp_path / "safe.csv"
    text = '部门,销售额,数量\r\n市场部,"128,000",3\r\n客服部,0,12\r\n'
    source.write_bytes(text.encode("utf-8"))
    body, mapping = await reader._redact_delimited_file(
        source, output, rules_only_service(), tenant="default", legacy_table_rules=True,
    )
    redacted = output.read_bytes().decode("utf-8")
    assert restore_placeholders(redacted, mapping) == text
    assert '市场部,"<AMOUNT:1>",3\r\n' in redacted
    assert "客服部,<AMOUNT:2>,12\r\n" in redacted
    assert body["attachment_context"]["source_preserved"]
    assert {text[f['start']:f['end']] for f in body["findings"] if f["action"] == "mask"} == {"128,000", "0"}


@pytest.mark.asyncio
async def test_xlsx_writeback_keeps_formulas_types_layout_and_reversible_cells(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from privacy_gateway.redaction import restore_placeholders

    reader = load_reader()
    source, output = tmp_path / "payroll.xlsx", tmp_path / "safe.xlsx"
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(["序号", "姓名", "基本工资", "绩效工资", "实发工资"])
    sheet.append([1, "张三", 8500, 0, "=SUM(C2:D2)"])
    sheet.column_dimensions["C"].width = 24
    workbook.save(source)
    workbook.close()
    body, mapping = await reader._redact_xlsx(
        source, output, rules_only_service(), tenant="default", legacy_table_rules=True,
    )
    saved = openpyxl.load_workbook(output)
    try:
        sheet = saved.active
        assert sheet["A2"].value == 1 and sheet["A2"].data_type == "n"
        assert sheet["E2"].value == "=SUM(C2:D2)" and sheet["E2"].data_type == "f"
        assert sheet.column_dimensions["C"].width == 24
        assert restore_placeholders(sheet["B2"].value, mapping) == "张三"
        assert restore_placeholders(sheet["C2"].value, mapping) == "8500"
        assert restore_placeholders(sheet["D2"].value, mapping) == "0"
        assert body["amount_generalization"]["generalized_count"] == 2
    finally:
        saved.close()


@pytest.mark.asyncio
async def test_cross_cell_model_span_cannot_remove_csv_columns_or_quotes(tmp_path):
    import csv
    import io

    from privacy_gateway.models import DetectionResult, Evidence, Finding
    from privacy_gateway.redaction import restore_placeholders

    reader = load_reader()
    text = '姓名,电话,备注\r\n"张三",13800000000,"说明,附注"\r\n'
    start = text.index("张三")
    end = text.index("13800000000") + len("13800000000")
    class CrossCellDetector:
        async def detect(self, source, route):
            assert source == text
            return DetectionResult((Finding("contact", start, end, (Evidence("local_llm", "test", 0.99),)),))
    service = rules_only_service()
    service._orchestrator = CrossCellDetector()
    source, output = tmp_path / "contacts.csv", tmp_path / "safe.csv"
    source.write_bytes(text.encode("utf-8"))
    body, mapping = await reader._redact_delimited_file(source, output, service, tenant="default")
    redacted = output.read_bytes().decode("utf-8")
    rows = list(csv.reader(io.StringIO(redacted)))
    assert [len(row) for row in rows] == [3, 3]
    assert rows[1][0].startswith("<") and rows[1][1].startswith("<")
    assert rows[1][2] == "说明,附注"
    assert restore_placeholders(redacted, mapping) == text
    assert body["redacted_text"] == redacted
    assert body["model_text"] == redacted


@pytest.mark.asyncio
async def test_attachment_context_obeys_existing_policy_allow():
    reader = load_reader()
    service = rules_only_service()
    service._policy.document.routes[0].categories["amount"].action = "allow"
    text = "部门\t工资\n客服部\t8500\n"
    body = await reader.redact_extracted_text(text, service, tenant="default", legacy_table_rules=True)
    assert body["redacted_text"] == text
    assert body["replacement_map"] == {}
    assert body["summary"]["actions"] == {"allow": 1}


@pytest.mark.asyncio
async def test_attachment_forwards_detection_context_and_preserves_system_exclusion():
    from privacy_gateway.models import DetectionContext, DetectionResult

    reader = load_reader()
    service = rules_only_service()
    received = []

    class ContextOrchestrator:
        async def detect(self, text, route, *, context=None):
            received.append(context)
            return DetectionResult(())

    service._orchestrator = ContextOrchestrator()
    text = "部门\t工资\n客服部\t8500\n"
    context = DetectionContext(title="内部工资表", table_headers=("部门", "工资"))
    body = await reader.redact_extracted_text(
        text, service, tenant="default", detection_context=context, legacy_table_rules=True,
    )
    assert received == [context]
    assert "8500" not in body["redacted_text"]
    excluded = await reader.redact_extracted_text(
        text, service, tenant="default",
        detection_context=DetectionContext(field_path="system_prompt"),
    )
    assert received == [context]
    assert excluded["redacted_text"] == text
    assert excluded["replacement_map"] == {}


@pytest.mark.asyncio
async def test_attachment_requests_cannot_change_shared_service_or_each_others_context():
    import asyncio

    from privacy_gateway.models import DetectionResult

    reader = load_reader()
    service = rules_only_service()
    class InterleavedOrchestrator:
        def __init__(self):
            self.calls = []
            self.closes = 0

        async def detect(self, text, route):
            self.calls.append(text)
            await asyncio.sleep(0)
            return DetectionResult(())

        async def close(self):
            self.closes += 1
    original_orchestrator = InterleavedOrchestrator()
    service._orchestrator = original_orchestrator
    texts = ["部门\t工资\n客服部\t8500\n", "部门\t工资\n技术部\t9200\n"]
    bodies = await asyncio.gather(*(reader.redact_extracted_text(
        text, service, tenant="default", request_id=f"concurrent-{i}", legacy_table_rules=True,
    ) for i, text in enumerate(texts)))
    assert [body["replacement_map"] for body in bodies] == [
        {"<AMOUNT:1>": "8500"}, {"<AMOUNT:1>": "9200"},
    ]
    assert service._orchestrator is original_orchestrator
    assert original_orchestrator.calls == texts
    assert original_orchestrator.closes == 0
    # An ordinary core call still has only its own original detectors.
    ordinary = await service.redact(texts[0], tenant="default", request_id="ordinary")
    assert ordinary.body["replacement_map"] == {}
    assert ordinary.body["redacted_text"] == texts[0]
    await service.close()
    assert original_orchestrator.closes == 1


@pytest.mark.asyncio
async def test_table_context_does_not_bypass_required_detector_failure():
    from privacy_gateway.models import DetectionUnavailable

    reader = load_reader()
    service = rules_only_service()
    class UnavailableOrchestrator:
        async def detect(self, text, route):
            raise DetectionUnavailable("Required detector failed")
    service._orchestrator = UnavailableOrchestrator()
    with pytest.raises(DetectionUnavailable):
        await reader.redact_extracted_text(
            "部门\t工资\n客服部\t8500\n", service, tenant="default", legacy_table_rules=True,
        )


@pytest.mark.asyncio
async def test_default_attachment_path_does_not_mask_semantic_columns_without_model():
    reader = load_reader()
    text = "客户名称,姓名,合同金额,日期\n星海咨询有限公司,张三,8500,2026-12-14\n"
    body = await reader.redact_extracted_text(
        text, rules_only_service(), tenant="default", format_hint=".csv",
    )
    assert body["redacted_text"] == text
    assert body["replacement_map"] == {}
    assert body["attachment_context"] == {
        "finding_count": 0, "source_preserved": True, "legacy_table_rules": False,
    }
