from __future__ import annotations

from pathlib import Path

import pytest

from privacy_gateway.detectors import DetectorOrchestrator
from privacy_gateway.models import DetectionContext, Evidence, Finding
from privacy_gateway.policy import PolicyEngine, load_policy


@pytest.mark.asyncio
async def test_orchestrator_propagates_repeated_entities_but_skips_road_prefix() -> None:
    class DictionarySeed:
        async def detect(
            self, text: str, *, context: DetectionContext | None = None,
        ) -> list[Finding]:
            # Seed one confirmed private name; the orchestrator expands repeats.
            start = text.index("张三")
            return [Finding("private_person", start, start + 2, (
                Evidence("dictionary", "test", 1.0),
            ))]

    root = Path(__file__).parents[1]
    document = load_policy(root / "policies" / "default.yaml")
    document.routes[0].detectors["local_llm"].enabled = False
    document.routes[0].detectors["rules"].enabled = False
    document.routes[0].detectors["dictionary"].enabled = True
    policy = PolicyEngine(document)
    orchestrator = DetectorOrchestrator(
        {"dictionary": DictionarySeed()},
        policy,
    )
    text = "申请人张三提交材料，张三再次确认，地址位于张三路88号。"
    result = await orchestrator.detect(text, document.routes[0])
    people = [finding for finding in result.findings if finding.label == "private_person"]
    assert [text[item.start : item.end] for item in people] == ["张三", "张三"]
    assert any(e.attributes.get("propagated_exact_match") for e in people[1].evidences)


@pytest.mark.asyncio
async def test_orchestrator_propagates_org_alias_without_matching_inside_full_name() -> None:
    class DictionarySeeds:
        async def detect(
            self, text: str, *, context: DetectionContext | None = None,
        ) -> list[Finding]:
            name = "示例云帆A001科技有限公司"
            alias = "云帆A001"
            seeds = [(name, text.index(name)), (alias, text.index(alias, text.index("下称")))]
            return [
                Finding("organization_name", start, start + len(value), (
                    Evidence("dictionary", "test", 1.0),
                ))
                for value, start in seeds
            ]

    root = Path(__file__).parents[1]
    document = load_policy(root / "policies" / "default.yaml")
    document.routes[0].detectors["local_llm"].enabled = False
    document.routes[0].detectors["rules"].enabled = False
    document.routes[0].detectors["dictionary"].enabled = True
    policy = PolicyEngine(document)
    orchestrator = DetectorOrchestrator(
        {"dictionary": DictionarySeeds()},
        policy,
    )
    text = (
        "公司：示例云帆A001科技有限公司，下称云帆A001。"
        "云帆A001与示例云帆A001科技有限公司为同一公司。"
    )
    result = await orchestrator.detect(text, document.routes[0])
    organizations = [
        text[finding.start : finding.end]
        for finding in result.findings
        if finding.label == "organization_name"
    ]
    assert organizations == [
        "示例云帆A001科技有限公司",
        "云帆A001",
        "云帆A001",
        "示例云帆A001科技有限公司",
    ]
    assert sum(
        any(e.attributes.get("propagated_exact_match") for e in finding.evidences)
        for finding in result.findings
    ) == 2
