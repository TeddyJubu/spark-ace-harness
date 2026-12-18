from __future__ import annotations

from pathlib import Path

import pytest

from privacy_gateway.audit import AuditLogger
from privacy_gateway.detectors import DetectorOrchestrator
from privacy_gateway.detectors.rules import RulesDetector
from privacy_gateway.models import DetectionContext, Evidence, Finding
from privacy_gateway.policy import PolicyEngine, load_policy
from privacy_gateway.redaction import TextTransformer
from privacy_gateway.service import PrivacyRedactionService

POLICY_PATH = Path(__file__).parents[1] / "policies" / "default.yaml"
RULES_PATH = Path(__file__).parents[1] / "policies" / "rules.zh.yaml"


def build_service(
    semantic_entities: list[tuple[str, str]] | None = None,
) -> PrivacyRedactionService:
    class StubSemanticDetector:
        async def detect(
            self, text: str, *, context: DetectionContext | None = None,
        ) -> list[Finding]:
            return [
                Finding(label, start, start + len(value), (
                    Evidence("local_llm", "test", 1.0, {"context_sensitive": True}),
                ))
                for value, label in semantic_entities or []
                if (start := text.find(value)) >= 0
            ]

    document = load_policy(POLICY_PATH)
    document.routes[0].detectors["local_llm"].enabled = semantic_entities is not None
    policy = PolicyEngine(document)
    detectors = {"rules": RulesDetector.from_yaml(RULES_PATH)}
    if semantic_entities is not None:
        detectors["local_llm"] = StubSemanticDetector()
    return PrivacyRedactionService(
        policy=policy,
        orchestrator=DetectorOrchestrator(detectors, policy),
        transformer=TextTransformer(),
        audit=AuditLogger(),
    )


@pytest.mark.asyncio
async def test_service_returns_redacted_text_and_structured_findings() -> None:
    result = await build_service([
        ("alice@example.com", "private_email"), ("128万元", "contract_amount"),
    ]).redact(
        "联系 alice@example.com，合同金额人民币128万元。",
        tenant="demo",
        request_id="r1",
    )
    assert result.body["redacted_text"] == ("联系 <CONTACT:1>，合同金额人民币<AMOUNT:1>。")
    assert result.body["replacement_map"] == {
        "<CONTACT:1>": "alice@example.com",
        "<AMOUNT:1>": "128万元",
    }
    assert result.body["summary"]["finding_count"] == 2
    assert result.body["summary"]["actions"] == {"mask": 2}
    assert {item["label"] for item in result.body["findings"]} == {
        "contact",
        "amount",
    }
    source_labels = {
        item["label"]: item.get("source_labels", [])
        for item in result.body["findings"]
    }
    assert source_labels == {
        "contact": ["private_email"],
        "amount": ["contract_amount"],
    }


@pytest.mark.asyncio
async def test_service_masks_secret_instead_of_blocking() -> None:
    result = await build_service().redact(
        "api_key=abcdefghijklmnop123456",
        tenant="demo",
        request_id="r2",
    )
    assert result.body["redacted_text"] == "api_key=<SECRET:1>"
    assert result.body["replacement_map"] == {"<SECRET:1>": "abcdefghijklmnop123456"}
    assert result.body["summary"]["actions"] == {"mask": 1}


@pytest.mark.asyncio
async def test_service_preserves_contract_context_around_percentages() -> None:
    result = await build_service([
        ("30%", "payment_percentage"), ("60%", "payment_percentage"),
        ("10%", "liability_percentage"),
    ]).redact(
        "付款条款：支付30%，验收后支付60%。违约责任上限为合同总额的10%。",
        tenant="demo",
        request_id="r3",
    )
    assert result.body["redacted_text"] == (
        "付款条款：支付<RATIO:1>，验收后支付<RATIO:2>。"
        "违约责任上限为合同总额的<RATIO:3>。"
    )
    assert result.body["replacement_map"] == {
        "<RATIO:1>": "30%",
        "<RATIO:2>": "60%",
        "<RATIO:3>": "10%",
    }


@pytest.mark.asyncio
async def test_service_preserves_contract_party_roles() -> None:
    result = await build_service([
        ("外贸渠道客户R", "contract_party"), ("测试服务有限公司", "contract_party"),
    ]).redact(
        "甲方：外贸渠道客户R\n乙方：测试服务有限公司",
        tenant="demo",
        request_id="r4",
    )
    assert result.body["redacted_text"] == ("甲方：<ORGANIZATION:1>\n乙方：<ORGANIZATION:2>")
    assert result.body["replacement_map"] == {
        "<ORGANIZATION:1>": "外贸渠道客户R",
        "<ORGANIZATION:2>": "测试服务有限公司",
    }


@pytest.mark.asyncio
async def test_service_preserves_job_title_and_masks_person_name() -> None:
    result = await build_service([
        ("李芳", "private_person"), ("finance@example.com", "private_email"),
    ]).redact(
        "如有疑问，请联系财务专员李芳，邮箱finance@example.com。",
        tenant="demo",
        request_id="r5",
    )
    assert result.body["redacted_text"] == ("如有疑问，请联系财务专员<PERSON:1>，邮箱<CONTACT:1>。")
    assert result.body["replacement_map"] == {
        "<PERSON:1>": "李芳",
        "<CONTACT:1>": "finance@example.com",
    }


@pytest.mark.asyncio
async def test_service_prefers_contextual_tax_and_identity_labels() -> None:
    result = await build_service().redact(
        "证件号：11010119900101001X，纳税识别号：91TEST000000000001。",
        tenant="demo",
        request_id="r6",
    )
    assert result.body["redacted_text"] == (
        "证件号：<IDENTIFIER:1>，纳税识别号：<IDENTIFIER:2>。"
    )
