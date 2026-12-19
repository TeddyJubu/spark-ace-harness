from pathlib import Path

import yaml

from privacy_gateway.models import Evidence, Finding
from privacy_gateway.taxonomy import (
    CONTROL_LABELS,
    LABEL_FAMILIES,
    SENSITIVE_LABELS,
    normalize_finding,
    normalize_label,
)


def test_sensitive_taxonomy_has_ten_coarse_labels() -> None:
    assert len(SENSITIVE_LABELS) == 10
    assert set(SENSITIVE_LABELS) == {
        "person",
        "organization",
        "contact",
        "address",
        "identifier",
        "account",
        "secret",
        "amount",
        "ratio",
        "date",
    }


def test_all_fine_labels_map_to_a_coarse_label() -> None:
    assert len(LABEL_FAMILIES) == 36
    assert set(LABEL_FAMILIES.values()).issubset(SENSITIVE_LABELS)


def test_builtin_rule_labels_stay_within_current_taxonomy() -> None:
    path = Path(__file__).parents[1] / "policies/rules.zh.yaml"
    rules = yaml.safe_load(path.read_text(encoding="utf-8"))["rules"]
    supported = set(SENSITIVE_LABELS) | CONTROL_LABELS
    assert {
        rule["name"]: rule["label"]
        for rule in rules
        if normalize_label(rule["label"]) not in supported
    } == {}


def test_retired_content_aliases_are_not_reclassified_as_amount() -> None:
    for label in (
        "personal_attribute", "health_information", "biometric_information",
        "financial_statement", "restricted_material", "business_confidential",
        "transaction_detail", "contract_term", "private_communication",
        "combined_identifiable",
    ):
        assert label not in LABEL_FAMILIES


def test_normalized_finding_retains_source_label_for_audit() -> None:
    finding = Finding(
        "salary",
        0,
        6,
        (Evidence("rules", "1", 0.9),),
    )
    normalized = normalize_finding(finding)
    assert normalized.label == "amount"
    assert normalized.evidences[0].attributes["source_label"] == "salary"
