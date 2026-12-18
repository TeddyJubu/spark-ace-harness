from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import yaml

from privacy_gateway.amount_generalization import has_monetary_generalization_basis
from privacy_gateway.config import Settings
from privacy_gateway.detectors.local_llm import LocalLLMDetector
from privacy_gateway.prompts import DEFAULT_SYSTEM_PROMPT
from privacy_gateway.redaction import restore_placeholders
from privacy_gateway.runtime import build_service
from privacy_gateway.taxonomy import SENSITIVE_LABELS


def settings_for(tmp_path: Path, protocol: str) -> Settings:
    policy = yaml.safe_load(
        (Path(__file__).parents[1] / "policies/default.yaml").read_text(encoding="utf-8")
    )
    assert set(policy["routes"][0]["categories"]) - {"public_information", "job_title"} == set(
        SENSITIVE_LABELS
    )
    policy["routes"][0]["detectors"]["rules"]["enabled"] = False
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(yaml.safe_dump(policy), encoding="utf-8")
    return Settings(
        config_path=tmp_path / "settings.yaml", policy_path=policy_path, custom_rules_path=None,
        local_llm_base_url="http://local/v1", local_llm_api_key=None, local_llm_model="test",
        audit_hmac_key=None, max_request_chars=200_000,
        local_llm_response_protocol=protocol,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["entity_list", "findings"])
async def test_service_keeps_model_returned_nonmonetary_values_masked_and_only_generalizes_money(
    tmp_path: Path, monkeypatch, protocol: str,
) -> None:
    text = "持仓12000股；库存850吨；订单48台；持仓数量：7；收入：860000；报价123456元。"
    values = ["12000股", "850吨", "48台", "7", "860000", "123456元"]
    expected = [{"text": value, "label": "amount"} for value in values]

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert "你只能提取以下十类具体实体" in payload["messages"][0]["content"]
        if protocol == "entity_list":
            content = expected
            assert payload["messages"][1]["content"] == text
        else:
            content = {"findings": [dict(item, confidence=0.95) for item in expected]}
        return httpx.Response(200, json={"choices": [{"message": {
            "content": json.dumps(content, ensure_ascii=False),
        }}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client)
    service, _ = build_service(settings_for(tmp_path, protocol))
    try:
        body = (await service.redact(text, tenant="test", request_id="quantity")).body
    finally:
        await service.close()
    assert list(body["replacement_map"].values()) == values
    assert {item["label"] for item in body["findings"]} == {"amount"}
    assert restore_placeholders(body["redacted_text"], body["replacement_map"]) == text
    for token, value in body["replacement_map"].items():
        assert (token in body["model_text"]) == (value in values[:4])
    assert "收入：约90万" in body["model_text"]
    assert "报价约10万元" in body["model_text"]
    assert body["amount_generalization"]["generalized_count"] == 2
    assert body["amount_generalization"]["excluded_nonmonetary_count"] == 4


@pytest.mark.asyncio
async def test_shared_bare_value_stays_masked_if_any_occurrence_has_no_money_basis(
    tmp_path: Path, monkeypatch,
) -> None:
    text = "收入：123456；持仓数量：123456。"
    content = json.dumps([{"text": "123456", "label": "amount"}])
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(
        200, json={"choices": [{"message": {"content": content}}]},
    )))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client)
    service, _ = build_service(settings_for(tmp_path, "entity_list"))
    try:
        body = (await service.redact(text, tenant="test", request_id="shared")).body
    finally:
        await service.close()
    assert body["model_text"] == body["redacted_text"]
    assert body["replacement_map"] == {"<AMOUNT:1>": "123456"}
    assert body["amount_generalization"]["generalized_count"] == 0
    assert restore_placeholders(body["redacted_text"], body["replacement_map"]) == text


def test_explicit_monetary_source_supports_bare_values_without_approximating_units() -> None:
    assert has_monetary_generalization_basis("860000", 0, 6, monetary_source=True)
    assert not has_monetary_generalization_basis("860000", 0, 6)
    assert not has_monetary_generalization_basis("12000股", 0, 6, monetary_source=True)
    assert has_monetary_generalization_basis("860000", 0, 6, monetary_field="基本工资")
    assert not has_monetary_generalization_basis("860000", 0, 6, monetary_field="持仓数量")
    assert has_monetary_generalization_basis("45美元", 0, 4)


@pytest.mark.asyncio
async def test_legacy_protocol_does_not_revive_retired_category_with_custom_allowed_labels() -> None:
    detector = LocalLLMDetector(
        base_url="http://local/v1", model="test", response_protocol="findings",
        allowed_labels=["sensitive_content", "person"],
    )
    assert detector._parse_findings("伤情记录", 0, [{
        "text": "伤情记录", "label": "sensitive_content", "confidence": 0.99,
    }]) == []
    await detector.aclose()


def test_prompt_explicitly_separates_quantity_and_ratio_and_excludes_rmb_prefix() -> None:
    assert "amount 提取明确金额、业务数量" in DEFAULT_SYSTEM_PROMPT
    assert "业务数量包括实际统计人数、产量" in DEFAULT_SYSTEM_PROMPT
    assert "你只能提取以下十类具体实体" in DEFAULT_SYSTEM_PROMPT
    assert "金额前的币种名称（如人民币、港币、美元、日元）" in DEFAULT_SYSTEM_PROMPT
    assert "ratio 提取非公开的业务比例" in DEFAULT_SYSTEM_PROMPT
    assert "sensitive_content：" not in DEFAULT_SYSTEM_PROMPT
