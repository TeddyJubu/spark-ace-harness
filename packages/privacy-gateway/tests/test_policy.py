from pathlib import Path

import pytest
from pydantic import ValidationError

from privacy_gateway.models import Evidence, Finding
from privacy_gateway.policy import PolicyDocument, PolicyEngine, load_policy

POLICY_PATH = Path(__file__).parents[1] / "policies" / "default.yaml"


def test_default_policy_masks_secrets_and_email() -> None:
    engine = PolicyEngine(load_policy(POLICY_PATH))
    route = engine.route_for("demo")
    secret = Finding("secret", 0, 10, (Evidence("rules", "1", 0.99),))
    email = Finding("private_email", 20, 30, (Evidence("rules", "1", 0.99),))
    assert engine.plan(secret, route).action == "mask"
    assert engine.plan(secret, route).placeholder_template == "<SECRET:{ordinal}>"
    assert engine.plan(email, route).action == "mask"


def test_unknown_detected_category_is_masked() -> None:
    engine = PolicyEngine(load_policy(POLICY_PATH))
    route = engine.route_for("demo")
    finding = Finding("new_sensitive_type", 0, 1, (Evidence("future", "1"),))
    assert engine.plan(finding, route).action == "mask"


def test_trusted_public_dictionary_span_overrides_contained_detection() -> None:
    engine = PolicyEngine(load_policy(POLICY_PATH))
    route = engine.route_for("demo")
    public = Finding(
        "public_information",
        0,
        16,
        (Evidence("dictionary", "1", 1.0, {"provenance": "official"}),),
    )
    mistaken_secret = Finding("secret", 2, 10, (Evidence("local_llm", "1"),))
    planned = engine.plan_all([public, mistaken_secret], route)
    assert [item.finding.label for item in planned] == ["public_information"]


@pytest.mark.parametrize("label", ["secret", "account_number", "government_id"])
def test_public_dictionary_cannot_override_always_sensitive_rule(label: str) -> None:
    engine = PolicyEngine(load_policy(POLICY_PATH))
    route = engine.route_for("demo")
    public = Finding("public_information", 0, 30, (Evidence("dictionary", "1"),))
    hard_finding = Finding(
        label, 2, 20, (Evidence("rules", "2", 0.99, {"always_sensitive": True}),),
    )
    planned = engine.plan_all([public, hard_finding], route)
    assert len(planned) == 2
    assert planned[1].action == "mask"


def test_business_amount_uses_typed_placeholder() -> None:
    engine = PolicyEngine(load_policy(POLICY_PATH))
    route = engine.route_for("demo")
    finding = Finding("contract_amount", 0, 10, (Evidence("rules", "1"),))
    plan = engine.plan(finding, route)
    assert plan.action == "mask"
    assert plan.finding.label == "amount"
    assert plan.placeholder_template == "<AMOUNT:{ordinal}>"


def test_policy_rejects_unknown_detector_source() -> None:
    with pytest.raises(ValidationError, match="unknown accept_sources"):
        PolicyDocument.model_validate(
            {
                "version": "test",
                "routes": [
                    {
                        "id": "default",
                        "detectors": {"rules": {"enabled": True}},
                        "categories": {
                            "secret": {
                                "action": "mask",
                                "accept_sources": ["rule_typo"],
                            }
                        },
                    }
                ],
            }
        )


def test_policy_rejects_removed_generalize_action() -> None:
    with pytest.raises(ValidationError, match="allow.*mask"):
        PolicyDocument.model_validate(
            {
                "version": "test",
                "routes": [
                    {
                        "id": "default",
                        "detectors": {"rules": {"enabled": True}},
                        "categories": {"amount": {"action": "generalize"}},
                    }
                ],
            }
        )


def test_policy_requires_unique_mask_placeholder() -> None:
    with pytest.raises(ValidationError, match="must include.*ordinal"):
        PolicyDocument.model_validate(
            {
                "version": "test",
                "routes": [
                    {
                        "id": "default",
                        "detectors": {"rules": {"enabled": True}},
                        "categories": {
                            "person": {
                                "action": "mask",
                                "placeholder": "<PERSON>",
                            }
                        },
                    }
                ],
            }
        )
