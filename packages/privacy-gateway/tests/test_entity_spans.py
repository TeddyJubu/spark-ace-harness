from __future__ import annotations

import json
import re
from dataclasses import replace

import httpx
import pytest
import yaml

from privacy_gateway.config import LocalLLMConfig, Settings
from privacy_gateway.detectors.local_llm import LocalLLMDetector, _iter_chunks
from privacy_gateway.detectors.orchestrator import DetectorOrchestrator
from privacy_gateway.models import DetectionContext, DetectionUnavailable
from privacy_gateway.policy import PolicyDocument, PolicyEngine
from privacy_gateway.runtime import build_service

MODEL = "spark-x2.6-1.7b-joint-head-2500"


def detector(client: httpx.AsyncClient, **kwargs) -> LocalLLMDetector:
    return LocalLLMDetector(
        base_url="http://internal/v1", model=MODEL, client=client,
        response_protocol="entity_spans", input_protocol="text", **kwargs,
    )


def response(request: httpx.Request, entities: list[dict], **extra) -> httpx.Response:
    payload = json.loads(request.content)
    return httpx.Response(200, json={
        "model": MODEL, "request_id": payload["request_id"], "entities": entities,
        "processing_seconds": .01, **extra,
    })


def policy_payload(min_score: float | None = None) -> dict:
    category = {"action": "mask"}
    if min_score is not None:
        category["min_score"] = min_score
    return {
        "version": "span-test", "failure_mode": "closed",
        "routes": [{"id": "test", "tenant": "*", "detectors": {
            "local_llm": {"enabled": True, "timeout_ms": 1000},
        }, "categories": {"person": category}}],
    }


@pytest.mark.asyncio
async def test_spans_keep_only_returned_occurrence_raw_unicode_boundary_and_no_client_prompt() -> None:
    text = "甲😀同名，乙😀同名"
    start = text.rfind("😀同名")

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://internal/v1/entities"
        assert request.headers["authorization"] == "Bearer test-key"
        payload = json.loads(request.content)
        assert set(payload) == {"text", "request_id"} and payload["text"] == text
        assert re.fullmatch(r"[a-f0-9]{32}", payload["request_id"])
        return response(request, [{"start": start, "end": len(text), "label": "person",
                                   "text": text[start:]}])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        item = detector(client, api_key="test-key", system_prompt="not sent")
        findings = await item.detect(text)
    assert [(f.start, f.end, f.label) for f in findings] == [(start, len(text), "person")]
    evidence = findings[0].evidences[0]
    assert evidence.score is None and evidence.attributes["context_sensitive"] is True
    assert evidence.attributes["recovered_offsets"] is False
    assert evidence.attributes["prompt_owner"] == "server_fixed"
    assert "prompt_sha256" not in evidence.attributes


@pytest.mark.asyncio
async def test_spans_do_not_propagate_private_occurrence_to_public_same_value() -> None:
    text = "公开资料写明甲乙，内部联系人甲乙"
    start = text.rfind("甲乙")
    def handler(request):
        return response(request, [{"start": start, "end": start + 2,
                                   "label": "person", "text": "甲乙"}])
    policy = PolicyEngine(PolicyDocument.model_validate(policy_payload()))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        orchestrator = DetectorOrchestrator({"local_llm": detector(client)}, policy)
        output = await orchestrator.detect(text, policy.route_for("default"))
    assert [(f.start, f.end) for f in output.findings] == [(start, start + 2)]


@pytest.mark.asyncio
async def test_spans_preserve_single_chars_and_ascii_substrings_without_coarse_filters() -> None:
    text = "XABY  值 "
    entities = [{"start": 1, "end": 2, "label": "person", "text": "A"},
                {"start": 4, "end": 8, "label": "secret", "text": "  值 "}]
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: response(r, entities))) as client:
        findings = await detector(client).detect(text)
    assert [(f.start, f.end, f.label) for f in findings] == [(1, 2, "person"), (4, 8, "secret")]


@pytest.mark.asyncio
async def test_chunk_offsets_and_duplicate_overlapping_chunk_reports_are_deduplicated() -> None:
    text = "甲" * 16 + "张三" + "乙" * 20
    chunks = _iter_chunks(text, 20)
    assert sum("张三" in chunk for _, chunk in chunks) == 2
    def handler(request):
        chunk = json.loads(request.content)["text"]
        found = chunk.find("张三")
        return response(request, [] if found < 0 else [{
            "start": found, "end": found + 2, "label": "person", "text": "张三",
        }])
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        findings = await detector(client, max_chunk_chars=20).detect(text)
    assert [(f.start, f.end) for f in findings] == [(16, 18)]
    assert len(findings[0].evidences) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("context", [
    DetectionContext(context_before="before"), DetectionContext(context_after="after"),
    DetectionContext(message_role="user"), DetectionContext(table_headers=("amount",)),
    DetectionContext(source_verified=False), DetectionContext(title="title"),
])
async def test_nonempty_context_is_rejected_without_a_request(context) -> None:
    def forbidden(_):raise AssertionError("Context must not be silently dropped")
    async with httpx.AsyncClient(transport=httpx.MockTransport(forbidden)) as client:
        with pytest.raises(DetectionUnavailable, match="contextual metadata"):
            await detector(client).detect("text", context=context)


@pytest.mark.asyncio
async def test_empty_context_is_allowed_and_system_context_is_excluded_before_network() -> None:
    calls = []
    def handler(request):
        calls.append(request);return response(request, [])
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        item = detector(client)
        assert await item.detect("normal", context=DetectionContext()) == []
        assert await item.detect("excluded", context=DetectionContext(message_role="system")) == []
        assert await item.detect("excluded", context=DetectionContext(field_path="system_prompt")) == []
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [
    {"start": True, "end": 2, "label": "person", "text": "ab"},
    {"start": -1, "end": 2, "label": "person", "text": "ab"},
    {"start": 0, "end": 3, "label": "person", "text": "ab"},
    {"start": 0, "end": 2, "label": "person", "text": "wrong"},
    {"start": 0, "end": 2, "label": "unknown", "text": "ab"},
    {"start": 0, "end": 2, "label": "person", "text": "ab", "confidence": 1},
])
async def test_invalid_span_rejects_whole_response_without_retry_or_partial_acceptance(bad) -> None:
    calls = []
    def handler(request):
        calls.append(request)
        return response(request, [{"start": 2, "end": 3, "label": "person", "text": "c"}, bad])
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(DetectionUnavailable):await detector(client).detect("abc")
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["model", "request_id", "entities", "duplicate", "overlap"])
async def test_identity_schema_duplicates_and_overlaps_fail_closed(kind) -> None:
    def handler(request):
        entities = [{"start": 0, "end": 2, "label": "person", "text": "ab"}]
        extra = {}
        if kind == "model":extra["model"] = "another-model"
        elif kind == "request_id":extra["request_id"] = "not-matching"
        elif kind == "entities":return response(request, {})
        elif kind == "duplicate":entities *= 2
        else:entities.append({"start": 1, "end": 3, "label": "secret", "text": "bc"})
        return response(request, entities, **extra)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(DetectionUnavailable):await detector(client).detect("abc")


@pytest.mark.asyncio
@pytest.mark.parametrize("first_status", [429, 500, 503])
async def test_transient_http_failure_retries_at_most_twice_with_same_request_id(first_status) -> None:
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(first_status) if len(requests) == 1 else response(request, [])
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await detector(client).detect("text") == []
    assert len(requests) == 2
    assert json.loads(requests[0].content) == json.loads(requests[1].content)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403, 422])
async def test_nonretryable_http_status_only_calls_once(status) -> None:
    calls = []
    def handler(request):calls.append(request);return httpx.Response(status)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(DetectionUnavailable):await detector(client).detect("text")
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_network_failure_is_bounded_to_two_attempts() -> None:
    calls = []
    def handler(request):
        calls.append(request);raise httpx.ConnectError("private exception", request=request)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(DetectionUnavailable, match="request failed"):
            await detector(client).detect("text")
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_owned_lan_client_disables_environment_proxy(monkeypatch) -> None:
    original = httpx.AsyncClient
    options = []
    def factory(**kwargs):
        options.append(kwargs)
        return original(transport=httpx.MockTransport(lambda r: response(r, [])), **kwargs)
    monkeypatch.setattr(httpx, "AsyncClient", factory)
    item = LocalLLMDetector(base_url="http://internal/v1", model=MODEL,
                            response_protocol="entity_spans", input_protocol="text")
    try:assert await item.detect("text") == []
    finally:await item.aclose()
    assert options == [{"timeout": 8.0, "trust_env": False}]


def test_entity_spans_defaults_to_text_and_rejects_explicit_context_protocol() -> None:
    assert LocalLLMConfig.model_validate({"response_protocol": "entity_spans"}).response_protocol == "entity_spans"
    with pytest.raises(ValueError, match="explicit input_protocol=text"):
        LocalLLMDetector(base_url="http://internal/v1", model=MODEL,
                         response_protocol="entity_spans", input_protocol="context")


@pytest.mark.asyncio
async def test_default_head_chunks_match_training_and_send_no_context_fields() -> None:
    received = []
    def handler(request):
        payload = json.loads(request.content)
        assert set(payload) == {"text", "request_id"}
        received.append(payload["text"])
        return response(request, [])
    text = "甲" * 4100
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        item = LocalLLMDetector(base_url="http://internal/v1", model=MODEL, client=client,
                                response_protocol="entity_spans")
        assert await item.detect(text) == []
    assert [len(chunk) for chunk in received] == [2000, 2000, 500]
    assert received == [text[0:2000], text[1800:3800], text[3600:4100]]


def test_settings_explicit_isolated_config_accepts_span_protocol(tmp_path, monkeypatch) -> None:
    p = tmp_path / "settings.yaml"
    p.write_text(yaml.safe_dump({"local_llm": {"response_protocol": "entity_spans",
                                              "input_protocol": "text", "model": MODEL}}), "utf8")
    monkeypatch.setenv("PRIVACY_GATEWAY_CONFIG_PATH", str(p))
    settings = Settings.load()
    assert settings.local_llm_response_protocol == "entity_spans"
    assert settings.local_llm_input_protocol == "text"


def test_runtime_rejects_score_threshold_and_does_not_load_unused_local_prompt(tmp_path) -> None:
    p = tmp_path / "policy.yaml"
    p.write_text(yaml.safe_dump(policy_payload(min_score=.5)), "utf8")
    settings = Settings(config_path=tmp_path / "settings.yaml", policy_path=p,
                        custom_rules_path=None, local_llm_base_url="http://internal/v1",
                        local_llm_api_key=None, local_llm_model=MODEL, audit_hmac_key=None,
                        max_request_chars=1000, local_llm_response_protocol="entity_spans",
                        local_llm_input_protocol="text", local_llm_prompt_path=tmp_path / "absent.txt")
    with pytest.raises(ValueError, match="entity_spans provides no confidence"):
        build_service(settings)
    p.write_text(yaml.safe_dump(policy_payload()), "utf8")
    service, enabled = build_service(replace(settings))
    assert enabled == {"local_llm"}
    assert service is not None
