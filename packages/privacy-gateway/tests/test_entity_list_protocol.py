from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
import yaml

from privacy_gateway.config import Settings
from privacy_gateway.detectors.local_llm import LocalLLMDetector, _recover_literal_offsets
from privacy_gateway.models import DetectionUnavailable
from privacy_gateway.prompts import DEFAULT_SYSTEM_PROMPT
from privacy_gateway.redaction import restore_placeholders
from privacy_gateway.runtime import build_service


def response(content: object) -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]},
    )


@pytest.mark.asyncio
async def test_entity_list_uses_literal_prompt_raw_input_and_no_confidence() -> None:
    prompt = '输出契约 {"keys": ["text", "label"]}；保留 {unchanged}。'
    text = "核查林川的记录，林川已回复。"

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["messages"] == [
            {"role": "system", "content": prompt},
            {"role": "user", "content": text},
        ]
        assert "response_format" not in payload
        return response([{"text": "林川", "label": "person"}])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        detector = LocalLLMDetector(
            base_url="http://local/v1", model="finetuned", client=client,
            response_protocol="entity_list", system_prompt="\n" + prompt + "\n",
            input_protocol="text",
        )
        findings = await detector.detect(text)
    assert [(f.start, f.end, f.label) for f in findings] == [(2, 4, "person"), (8, 10, "person")]
    assert all(e.score is None for f in findings for e in f.evidences)
    assert all(e.attributes["confidence_available"] is False for f in findings for e in f.evidences)
    assert all(e.attributes["response_protocol"] == "entity_list" for f in findings for e in f.evidences)


@pytest.mark.asyncio
async def test_default_empty_success_has_no_supplemental_review() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return response([])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        detector = LocalLLMDetector(
            base_url="http://local/v1", model="finetuned", client=client,
        )
        # This input would trigger the old supplemental source/name scan.
        assert await detector.detect("来源：澄溪科技；记者方宁表示需要核实。") == []
    assert calls == 1


@pytest.mark.asyncio
async def test_entity_list_valid_disabled_label_does_not_discard_enabled_entities() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return response([
            {"text": "澄溪科技", "label": "organization"},
            {"text": "林川", "label": "person"},
        ])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        detector = LocalLLMDetector(
            base_url="http://local/v1", model="finetuned", client=client,
            response_protocol="entity_list", system_prompt="按统一类别返回实体列表。",
            allowed_labels={"person"},
        )
        findings = await detector.detect("澄溪科技由林川处理交接。")
    assert [(f.label, f.start, f.end) for f in findings] == [("person", 5, 7)]
    assert calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [
    {"findings": []},
    ["person"],
    [{"text": "林川", "label": "unknown"}],
    [{"text": "林川", "label": "sensitive_content"}],
    [{"text": "林川", "label": "person", "confidence": 0.99}],
    [{"text": "林川", "label": "person", "start": 0}],
    [{"text": 123, "label": "person"}],
    [{"text": "林川", "label": True}],
    [{"text": " ", "label": "person"}],
    [{"text": "不在原文中", "label": "person"}],
])
async def test_entity_list_rejects_invalid_contract(content: object) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return response(content)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        detector = LocalLLMDetector(
            base_url="http://local/v1", model="finetuned", client=client,
            response_protocol="entity_list", system_prompt="只返回实体列表。",
        )
        with pytest.raises(DetectionUnavailable):
            await detector.detect("林川提交记录。")
    assert calls == 2


@pytest.mark.asyncio
async def test_entity_list_preserves_model_types_without_legacy_semantic_filters(monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("Legacy semantic/review processing must not run")

    monkeypatch.setattr("privacy_gateway.detectors.local_llm._correct_coarse_label", forbidden)
    monkeypatch.setattr("privacy_gateway.detectors.local_llm._valid_coarse_value", forbidden)
    values = [
        {"text": "860000", "label": "amount"},
        {"text": "18:39", "label": "date"},
        {"text": "33.89倍", "label": "ratio"},
        {"text": "0", "label": "ratio"},
    ]
    text = "收入860000，约定18:39交接，估值33.89倍，浮动费率0。"

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response(values))) as client:
        detector = LocalLLMDetector(
            base_url="http://local/v1", model="finetuned", client=client,
            response_protocol="entity_list", system_prompt="只返回实体列表。",
        )
        findings = await detector.detect(text)
    assert [(text[f.start:f.end], f.label) for f in findings] == [
        (item["text"], item["label"]) for item in values
    ]


@pytest.mark.asyncio
async def test_entity_list_literal_repeats_skip_placeholders_and_ascii_substrings() -> None:
    text = "林川 <PERSON:1> [[PG_林川]] {MASKED_林川} 林川；ABX AB；10 0 A0。"
    values = [
        {"text": "林川", "label": "person"},
        {"text": "PERSON", "label": "identifier"},
        {"text": "AB", "label": "identifier"},
        {"text": "0", "label": "ratio"},
        {"text": "林川", "label": "person"},
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response(values))) as client:
        detector = LocalLLMDetector(
            base_url="http://local/v1", model="finetuned", client=client,
            response_protocol="entity_list", system_prompt="只返回实体列表。",
        )
        findings = await detector.detect(text)
    assert [(text[f.start:f.end], f.start) for f in findings] == [
        ("林川", 0), ("林川", text.index(" 林川；") + 1),
        ("AB", text.index(" AB；") + 1), ("0", text.index(" 0 ") + 1),
    ]
    assert _recover_literal_offsets("0", "0") == []
    assert _recover_literal_offsets("0", "0", allow_single_character=True) == [(0, 1)]


@pytest.mark.asyncio
async def test_entity_list_chunks_restore_global_offsets() -> None:
    text = "普通记录。" * 12 + "\n林川完成交接。" + "后续记录。" * 12
    chunks = []

    def handler(request: httpx.Request) -> httpx.Response:
        chunk = json.loads(request.content)["messages"][1]["content"]
        chunks.append(chunk)
        return response([{"text": "林川", "label": "person"}] if "林川" in chunk else [])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        detector = LocalLLMDetector(
            base_url="http://local/v1", model="finetuned", client=client,
            response_protocol="entity_list", system_prompt="只返回实体列表。", max_chunk_chars=40,
        )
        findings = await detector.detect(text)
    assert len(chunks) > 1
    assert len(findings) == 1
    assert {(f.start, f.end, f.label) for f in findings} == {
        (text.index("林川"), text.index("林川") + 2, "person")
    }


def test_entity_list_constructor_uses_canonical_training_prompt_by_default() -> None:
    detector = LocalLLMDetector(base_url="http://local/v1", model="finetuned")
    assert detector._response_protocol == "entity_list"
    assert detector._system_prompt == DEFAULT_SYSTEM_PROMPT
    assert detector._prompt_sha256 == hashlib.sha256(
        DEFAULT_SYSTEM_PROMPT.encode("utf-8"),
    ).hexdigest()
    assert detector._input_protocol == "text"


@pytest.mark.parametrize("prompt", ["", "  \n  "])
def test_entity_list_constructor_rejects_explicitly_empty_prompt(prompt: str) -> None:
    with pytest.raises(ValueError, match="system_prompt"):
        LocalLLMDetector(base_url="http://local/v1", model="finetuned", system_prompt=prompt)


def test_entity_list_constructor_rejects_unsupported_protocol() -> None:
    with pytest.raises(ValueError, match="response_protocol"):
        LocalLLMDetector(base_url="http://local/v1", model="finetuned", response_protocol="invalid")


def entity_settings(tmp_path: Path, *, min_score=None, accept_sources=None) -> Settings:
    category = {"action": "mask"}
    if min_score is not None:
        category["min_score"] = min_score
    if accept_sources is not None:
        category["accept_sources"] = accept_sources
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(yaml.safe_dump({
        "version": "test", "routes": [{
            "id": "fine-tuned-route", "detectors": {"local_llm": {"enabled": True}},
            "categories": {"person": category},
        }],
    }), encoding="utf-8")
    prompt_path = tmp_path / "shared_prompt.txt"
    prompt_path.write_text('只输出实体列表；格式字段为 {"text", "label"}。', encoding="utf-8")
    return Settings(
        config_path=tmp_path / "settings.yaml", policy_path=policy_path, custom_rules_path=None,
        local_llm_base_url="http://local/v1", local_llm_api_key=None, local_llm_model="finetuned",
        audit_hmac_key=None, max_request_chars=200_000,
        local_llm_response_protocol="entity_list", local_llm_prompt_path=prompt_path,
    )


def test_entity_list_runtime_rejects_min_score_without_fabricating_confidence(tmp_path: Path) -> None:
    settings = entity_settings(tmp_path, min_score=0.8)
    with pytest.raises(ValueError, match="fine-tuned-route.*person.*no confidence"):
        build_service(settings)


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol,accept_sources", [
    ("findings", None),
    ("entity_list", ["rules"]),
])
async def test_min_score_compatibility_for_legacy_or_other_sources(
    tmp_path: Path, protocol: str, accept_sources: list[str] | None,
) -> None:
    settings = replace(
        entity_settings(tmp_path, min_score=0.8, accept_sources=accept_sources),
        local_llm_response_protocol=protocol,
    )
    service, _ = build_service(settings)
    await service.close()


@pytest.mark.asyncio
async def test_entity_list_runtime_defaults_to_packaged_prompt(tmp_path: Path) -> None:
    settings = replace(entity_settings(tmp_path), local_llm_prompt_path=None)
    service, detectors = build_service(settings)
    assert "local_llm" in detectors
    await service.close()


@pytest.mark.asyncio
async def test_default_runtime_masks_generalizes_and_restores_array_results(
    tmp_path: Path, monkeypatch,
) -> None:
    settings = replace(entity_settings(tmp_path), local_llm_prompt_path=None)
    policy = yaml.safe_load(settings.policy_path.read_text(encoding="utf-8"))
    policy["routes"][0]["categories"]["amount"] = {"action": "mask"}
    settings.policy_path.write_text(yaml.safe_dump(policy), encoding="utf-8")
    text = "林川确认报价123456元，林川已签字。"
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        calls.append(payload)
        assert payload["messages"] == [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
        return response([
            {"text": "林川", "label": "person"},
            {"text": "123456元", "label": "amount"},
        ])

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client)
    service, _ = build_service(settings)
    try:
        body = (await service.redact(text, tenant="default", request_id="array-integration")).body
    finally:
        await service.close()

    assert len(calls) == 1
    assert len(body["findings"]) == 3
    assert set(body["replacement_map"].values()) == {"林川", "123456元"}
    assert "林川" not in body["redacted_text"]
    assert "123456" not in body["redacted_text"]
    assert "123456" not in body["model_text"]
    assert body["model_text"] != body["redacted_text"]
    assert restore_placeholders(body["redacted_text"], body["replacement_map"]) == text


@pytest.mark.parametrize("prompt_value", ["", "  \n  ", b"\xff\xfe\xfa"])
def test_entity_list_runtime_requires_readable_nonempty_utf8_prompt(
    tmp_path: Path, prompt_value: str | bytes,
) -> None:
    settings = entity_settings(tmp_path)
    if isinstance(prompt_value, bytes):
        settings.local_llm_prompt_path.write_bytes(prompt_value)
    else:
        settings.local_llm_prompt_path.write_text(prompt_value, encoding="utf-8")
    with pytest.raises(ValueError, match="prompt_path"):
        build_service(settings)


def test_entity_list_runtime_rejects_missing_prompt_file(tmp_path: Path) -> None:
    settings = entity_settings(tmp_path)
    settings.local_llm_prompt_path.unlink()
    with pytest.raises(ValueError, match="readable UTF-8"):
        build_service(settings)


def test_entity_list_config_resolves_prompt_relative_to_selected_config(
    tmp_path: Path, monkeypatch,
) -> None:
    config_path = tmp_path / "settings.yaml"
    config_path.write_text(
        "local_llm:\n  response_protocol: entity_list\n  prompt_path: prompts/shared.txt\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PRIVACY_GATEWAY_CONFIG_PATH", str(config_path))
    settings = Settings.load()
    assert settings.local_llm_response_protocol == "entity_list"
    assert settings.local_llm_prompt_path == tmp_path / "prompts" / "shared.txt"
    monkeypatch.setenv("PRIVACY_GATEWAY_LOCAL_LLM_PROMPT_PATH", "other.txt")
    assert Settings.load().local_llm_prompt_path == tmp_path / "other.txt"


def test_entity_list_environment_override_from_head_default_without_prompt(
    tmp_path: Path, monkeypatch,
) -> None:
    config_path = tmp_path / "settings.yaml"
    config_path.write_text("local_llm:\n  model: test\n", encoding="utf-8")
    monkeypatch.setenv("PRIVACY_GATEWAY_CONFIG_PATH", str(config_path))
    assert Settings.load().local_llm_response_protocol == "entity_spans"
    assert Settings.load().local_llm_prompt_path is None
    monkeypatch.setenv("PRIVACY_GATEWAY_LOCAL_LLM_RESPONSE_PROTOCOL", "entity_list")
    assert Settings.load().local_llm_response_protocol == "entity_list"
    monkeypatch.setenv("PRIVACY_GATEWAY_LOCAL_LLM_RESPONSE_PROTOCOL", "findings")
    assert Settings.load().local_llm_response_protocol == "findings"
    monkeypatch.setenv("PRIVACY_GATEWAY_LOCAL_LLM_RESPONSE_PROTOCOL", "unsupported")
    with pytest.raises(ValueError, match="response_protocol"):
        Settings.load()
