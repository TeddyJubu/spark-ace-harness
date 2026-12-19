from __future__ import annotations

from privacy_gateway.models import Evidence, Finding, PlannedFinding
from privacy_gateway.redaction import (
    TextTransformer,
    coalesce_planned_findings,
    restore_placeholders,
)


def test_mask_replaces_from_right_and_preserves_offsets() -> None:
    text = "Alice: alice@example.com"
    evidence = (Evidence("rules", "1", 0.99),)
    planned = [
        PlannedFinding(
            Finding("private_person", 0, 5, evidence),
            "mask",
            "medium",
            "<PERSON:{ordinal}>",
        ),
        PlannedFinding(
            Finding("private_email", 7, len(text), evidence),
            "mask",
            "medium",
            "<EMAIL:{ordinal}>",
        ),
    ]
    result = TextTransformer().transform(text, planned)
    assert result.redacted_text == "<PERSON:1>: <EMAIL:1>"
    assert result.replacement_map == {
        "<PERSON:1>": "Alice",
        "<EMAIL:1>": "alice@example.com",
    }
    assert restore_placeholders(result.redacted_text, result.replacement_map) == text


def test_overlapping_spans_are_unioned_to_avoid_partial_leak() -> None:
    evidence = (Evidence("a", "1"),)
    planned = [
        PlannedFinding(Finding("one", 0, 4, evidence), "mask", "medium"),
        PlannedFinding(Finding("two", 2, 6, evidence), "mask", "high"),
    ]
    coalesced = coalesce_planned_findings(planned)
    assert len(coalesced) == 1
    assert {evidence.detector for evidence in coalesced[0].finding.evidences} == {"a"}
    assert TextTransformer().transform("abcdef", coalesced).redacted_text == "<TWO:1>"


def test_rule_boundary_wins_over_broader_model_boundary_for_same_label() -> None:
    text = "登录账号：admin"
    planned = [
        PlannedFinding(
            Finding("login_account", 0, len(text), (Evidence("local_llm", "1"),)),
            "mask",
            "high",
            "<LOGIN_ACCOUNT:{ordinal}>",
        ),
        PlannedFinding(
            Finding("login_account", 5, 10, (Evidence("rules", "1"),)),
            "mask",
            "high",
            "<LOGIN_ACCOUNT:{ordinal}>",
        ),
    ]
    coalesced = coalesce_planned_findings(planned)
    assert (coalesced[0].finding.start, coalesced[0].finding.end) == (5, 10)
    assert (
        TextTransformer().transform(text, coalesced).redacted_text == "登录账号：<LOGIN_ACCOUNT:1>"
    )


def test_secret_is_replaced_with_typed_placeholder() -> None:
    item = PlannedFinding(
        Finding("secret", 0, 6, (Evidence("rules", "1"),)),
        "mask",
        "critical",
        "<SECRET:{ordinal}>",
    )
    assert TextTransformer().transform("secret", [item]).redacted_text == "<SECRET:1>"


def test_same_business_entity_gets_stable_placeholder() -> None:
    text = "供应商甲与供应商甲续签"
    evidence = (Evidence("local_llm", "1"),)
    planned = [
        PlannedFinding(
            Finding("customer_supplier", 0, 4, evidence),
            "mask",
            "high",
            "<BUSINESS_PARTY:{ordinal}>",
        ),
        PlannedFinding(
            Finding("customer_supplier", 5, 9, evidence),
            "mask",
            "high",
            "<BUSINESS_PARTY:{ordinal}>",
        ),
    ]
    result = TextTransformer().transform(text, planned)
    assert result.redacted_text == ("<BUSINESS_PARTY:1>与<BUSINESS_PARTY:1>续签")
    assert result.replacement_map == {"<BUSINESS_PARTY:1>": "供应商甲"}


def test_money_is_replaced_with_typed_placeholder() -> None:
    text = "合同金额128万元"
    item = PlannedFinding(
        Finding("contract_amount", 0, len(text), (Evidence("rules", "1"),)),
        "mask",
        "high",
        "<CONTRACT_AMOUNT:{ordinal}>",
    )
    assert TextTransformer().transform(text, [item]).redacted_text == "<CONTRACT_AMOUNT:1>"


def test_restore_ignores_unknown_placeholders() -> None:
    mapping = {"<PERSON:1>": "张三"}
    assert restore_placeholders("<PERSON:1> 与 <PERSON:999>", mapping) == ("张三 与 <PERSON:999>")
