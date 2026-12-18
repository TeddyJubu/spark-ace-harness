from __future__ import annotations

from itertools import permutations
from pathlib import Path

import pytest

from privacy_gateway.detectors.rules import RulesDetector
from privacy_gateway.models import Evidence, Finding, PlannedFinding
from privacy_gateway.redaction import (
    TextTransformer,
    coalesce_planned_findings,
    restore_placeholders,
)


def plan(
    text: str,
    value: str,
    label: str,
    source: str = "local_llm",
    **attributes: object,
) -> PlannedFinding:
    start = text.index(value)
    return PlannedFinding(
        Finding(
            label,
            start,
            start + len(value),
            (Evidence(source, "1", None, attributes),),
        ),
        "mask",
        "critical" if label in {"secret", "account"} else "high",
    )


def spans(items: list[PlannedFinding]) -> set[tuple[str, int, int]]:
    return {
        (item.finding.label, item.finding.start, item.finding.end)
        for item in items
        if item.action == "mask"
    }


def covered(items: list[PlannedFinding]) -> set[int]:
    return {
        index
        for item in items
        if item.action == "mask"
        for index in range(item.finding.start, item.finding.end)
    }


def assert_round_trip(text: str, items: list[PlannedFinding]) -> None:
    transformed = TextTransformer().transform(text, items)
    assert restore_placeholders(
        transformed.redacted_text, transformed.replacement_map,
    ) == text


@pytest.mark.parametrize(
    "names, separator",
    [
        (["澄岳科技有限公司", "远汀银行"], "和"),
        (["澄岳科技有限公司", "远汀银行", "沐川研究院"], "、"),
    ],
)
def test_approximate_rule_preserves_independent_organization_anchors(
    names: list[str], separator: str,
) -> None:
    text = "参与机构为" + separator.join(names) + "签署合作备忘录"
    broad = plan(
        text, text, "organization", "rules", boundary_kind="approximate",
    )
    anchors = [plan(text, name, "organization") for name in names]
    original = [broad, *anchors]

    merged = coalesce_planned_findings(original, text=text)

    assert spans(anchors).issubset(spans(merged))
    assert covered(original).issubset(covered(merged))
    assert_round_trip(text, merged)


def test_approximate_rule_preserves_mixed_entity_types() -> None:
    text = "澄岳科技有限公司向远汀银行支付人民币28500元，流水号TX-742091"
    broad = plan(
        text, text, "organization", "rules", boundary_kind="approximate",
    )
    anchors = [
        plan(text, "澄岳科技有限公司", "organization"),
        plan(text, "远汀银行", "organization"),
        plan(text, "人民币28500元", "amount"),
        plan(text, "TX-742091", "identifier"),
    ]

    merged = coalesce_planned_findings([broad, *anchors], text=text)

    assert spans(anchors).issubset(spans(merged))
    assert covered([broad]).issubset(covered(merged))
    assert_round_trip(text, merged)


def test_unknown_third_organization_remains_protected_when_splitting() -> None:
    text = "澄岳科技有限公司、沐川研究院、远汀银行共同参与"
    broad = plan(
        text, text, "organization", "rules", boundary_kind="approximate",
    )
    anchors = [
        plan(text, "澄岳科技有限公司", "organization"),
        plan(text, "远汀银行", "organization"),
    ]

    merged = coalesce_planned_findings([broad, *anchors], text=text)

    assert spans(anchors).issubset(spans(merged))
    assert covered([broad]).issubset(covered(merged))
    transformed = TextTransformer().transform(text, merged)
    assert "沐川研究院" not in transformed.redacted_text
    assert_round_trip(text, merged)


def test_approximate_rule_with_one_anchor_is_not_blindly_shortened() -> None:
    text = "澄岳科技有限公司与其他内部机构"
    broad = plan(
        text, text, "organization", "rules", boundary_kind="approximate",
    )
    anchor = plan(text, "澄岳科技有限公司", "organization")

    merged = coalesce_planned_findings([broad, anchor], text=text)

    assert covered([broad]).issubset(covered(merged))
    assert_round_trip(text, merged)


def test_approximate_rule_without_anchors_is_unchanged() -> None:
    text = "相关主体为澄岳科技有限公司"
    original = [plan(
        text, text, "organization", "rules", boundary_kind="approximate",
    )]

    assert coalesce_planned_findings(original, text=text) == original


def test_overlapping_model_anchors_do_not_expose_tail_after_splitting() -> None:
    text = "澄岳科技有限公司登记ZX-2357-AR"
    original = [
        plan(text, text, "organization", "rules", boundary_kind="approximate"),
        plan(text, "澄岳科技有限公司", "organization"),
        plan(text, "ZX-2357", "identifier"),
        plan(text, "2357-AR", "identifier"),
    ]

    for ordered in permutations(original):
        merged = coalesce_planned_findings(list(ordered), text=text)
        assert covered(original).issubset(covered(merged))
        transformed = TextTransformer().transform(text, merged)
        assert "-AR" not in transformed.redacted_text
        assert_round_trip(text, merged)


def test_conflicting_nested_model_anchors_keep_broad_rule_coverage() -> None:
    text = "澄岳科技有限公司登记编号RQ-52873-内部"
    original = [
        plan(text, text, "organization", "rules", boundary_kind="approximate"),
        plan(text, "澄岳科技有限公司", "organization"),
        plan(text, "RQ-52873-内部", "identifier"),
        plan(text, "RQ-52873", "account", "dictionary"),
    ]

    merged = coalesce_planned_findings(original, text=text)

    assert covered(original).issubset(covered(merged))
    assert_round_trip(text, merged)


def test_splitting_is_order_independent_and_idempotent() -> None:
    text = "澄岳科技有限公司和远汀银行使用编号RQ-52873"
    original = [
        plan(text, text, "organization", "rules", boundary_kind="approximate"),
        plan(text, "澄岳科技有限公司", "organization"),
        plan(text, "远汀银行", "organization"),
        plan(text, "RQ-52873", "identifier"),
    ]
    expected = spans(coalesce_planned_findings(original, text=text))

    for ordered in permutations(original):
        merged = coalesce_planned_findings(list(ordered), text=text)
        assert spans(merged) == expected
        assert covered(original).issubset(covered(merged))
        assert spans(coalesce_planned_findings(merged, text=text)) == expected
        assert_round_trip(text, merged)


@pytest.mark.parametrize("container_label", ["identifier", "account"])
@pytest.mark.parametrize("same_span", [False, True])
def test_unvalidated_phone_does_not_relabel_complete_model_container(
    container_label: str, same_span: bool,
) -> None:
    text = "证件或账号：451028 19940716 3627"
    value = "451028 19940716 3627"
    phone_value = value if same_span else "19940716 3627"
    container = plan(text, value, container_label)
    phone = plan(
        text, phone_value, "contact", "rules",
        source_label="private_phone", rule="international_phone",
    )

    merged = coalesce_planned_findings([container, phone], text=text)

    assert spans(merged) == spans([container])
    assert covered([container, phone]).issubset(covered(merged))
    assert_round_trip(text, merged)


def test_phone_alone_is_still_protected() -> None:
    text = "电话：13824567890"
    phone = plan(
        text, "13824567890", "contact", "rules",
        source_label="private_phone", rule="china_mobile",
    )

    assert coalesce_planned_findings([phone], text=text) == [phone]


def test_checksum_account_rule_keeps_type_against_model_identifier() -> None:
    text = "账号：4111111111111111"
    account = plan(
        text, "4111111111111111", "account", "rules",
        checksum_valid=True, source_label="bank_card", rule="bank_card",
    )
    mistaken = plan(text, "4111111111111111", "identifier")

    merged = coalesce_planned_findings([account, mistaken], text=text)

    assert spans(merged) == spans([account])
    assert_round_trip(text, merged)


def test_dictionary_type_keeps_priority_against_model_container() -> None:
    text = "内部登记号：771234567890"
    trusted = plan(text, "771234567890", "contact", "dictionary")
    guessed = plan(text, "771234567890", "identifier")

    merged = coalesce_planned_findings([trusted, guessed], text=text)

    assert spans(merged) == spans([trusted])


def test_dictionary_complete_name_is_not_split_by_model_parts() -> None:
    text = "澄岳科技有限公司远汀银行联合实验室"
    trusted = plan(text, text, "organization", "dictionary")
    parts = [
        plan(text, "澄岳科技有限公司", "organization"),
        plan(text, "远汀银行", "organization"),
    ]

    merged = coalesce_planned_findings([trusted, *parts], text=text)

    assert spans(merged) == spans([trusted])
    assert_round_trip(text, merged)


def test_secret_rule_is_not_weakened_by_model_identifier() -> None:
    text = "凭据：sk-trialkeyabcdefghij1234567890"
    value = "sk-trialkeyabcdefghij1234567890"
    secret = plan(text, value, "secret", "rules", rule="openai_style_key")
    mistaken = plan(text, value, "identifier")

    merged = coalesce_planned_findings([secret, mistaken], text=text)

    assert spans(merged) == spans([secret])
    assert_round_trip(text, merged)


def test_complete_monetary_range_is_not_shortened_by_model_parts() -> None:
    text = "报价人民币12.50万元至20.00万元"
    complete = plan(
        text, "人民币12.50万元至20.00万元", "amount", "rules",
        source_label="financial_amount",
    )
    parts = [
        plan(text, "12.50万元", "amount"),
        plan(text, "20.00万元", "amount"),
    ]

    merged = coalesce_planned_findings([complete, *parts], text=text)

    assert spans(merged) == spans([complete])
    assert_round_trip(text, merged)


def test_complete_address_is_not_shortened_by_model_parts() -> None:
    text = "送达地址：青宁市南岚区云溪路27号澄岳大厦8层"
    complete = plan(
        text, "青宁市南岚区云溪路27号澄岳大厦8层", "address", "rules",
        source_label="private_address",
    )
    parts = [
        plan(text, "青宁市南岚区", "address"),
        plan(text, "澄岳大厦", "address"),
    ]

    merged = coalesce_planned_findings([complete, *parts], text=text)

    assert spans(merged) == spans([complete])
    assert_round_trip(text, merged)


def test_true_partial_overlap_keeps_union_protected() -> None:
    text = "abcdefghi"
    original = [
        plan(text, "abcde", "identifier"),
        plan(text, "defghi", "contact", "rules", rule="custom_rule"),
    ]

    merged = coalesce_planned_findings(original, text=text)

    assert covered(merged) == set(range(len(text)))
    assert_round_trip(text, merged)


@pytest.mark.parametrize("label", ["person", "organization", "identifier", "account", "date"])
def test_same_type_partial_overlaps_keep_both_exclusive_tails(label: str) -> None:
    text = "AB13824567890CD"
    original = [
        plan(text, "AB13824567890", label),
        plan(text, "567890CD", label, "rules"),
    ]

    for ordered in permutations(original):
        merged = coalesce_planned_findings(list(ordered), text=text)
        assert covered(merged) == set(range(len(text)))
        assert_round_trip(text, merged)


def test_phone_type_resolution_cannot_expose_later_identifier_tail() -> None:
    text = "AB13824567890CD"
    original = [
        plan(text, "AB13824567890", "identifier"),
        plan(text, "13824567890", "contact", "rules", source_label="private_phone"),
        plan(text, "567890CD", "identifier"),
    ]

    merged = coalesce_planned_findings(original, text=text)

    assert covered(merged) == set(range(len(text)))
    assert_round_trip(text, merged)


def test_rejected_phone_evidence_cannot_shorten_later_nested_identifier() -> None:
    text = "13824567890CD"
    original = [
        plan(text, "13824567890", "identifier"),
        plan(text, "13824567890", "contact", "rules", source_label="private_phone"),
        plan(text, text, "identifier"),
    ]

    for ordered in permutations(original):
        merged = coalesce_planned_findings(list(ordered), text=text)
        assert covered(merged) == set(range(len(text)))
        assert spans(merged) == spans([original[-1]])
        assert_round_trip(text, merged)


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["被告人", "原告人", "被上诉人", "被申请人", "法定代表人"])
async def test_person_role_does_not_bypass_contextual_model_judgment(role: str) -> None:
    text = f"{role}沈予安，提交材料。"
    detector = RulesDetector.from_yaml(
        Path(__file__).parents[1] / "policies" / "rules.zh.yaml",
    )

    findings = await detector.detect(text)
    names = [
        text[finding.start:finding.end]
        for finding in findings
        if finding.label in {"person", "private_person", "legal_participant"}
    ]

    assert names == []
