from __future__ import annotations

import json

import httpx
import pytest

from privacy_gateway.detectors.local_llm import LocalLLMDetector
from privacy_gateway.prompts import DEFAULT_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_local_llm_output_offsets_are_validated() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        request_payload = json.loads(request.content)
        assert request_payload["temperature"] == 0
        assert request_payload["enable_thinking"] is False
        system_prompt = request_payload["messages"][0]["content"]
        assert system_prompt == DEFAULT_SYSTEM_PROMPT
        assert request_payload["messages"][1]["content"] == "患者张三今日复诊"
        assert "response_format" not in request_payload
        content = json.dumps(
            [{"label": "person", "text": "张三"}],
            ensure_ascii=False,
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    detector = LocalLLMDetector(base_url="http://local/v1", model="test", client=client)
    findings = await detector.detect("患者张三今日复诊")
    assert [(item.start, item.end, item.label) for item in findings] == [(2, 4, "person")]
    assert findings[0].evidences[0].score is None
    await client.aclose()


@pytest.mark.asyncio
async def test_local_llm_chunks_long_text_and_restores_global_offsets() -> None:
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        chunk = payload["messages"][1]["content"]
        calls.append(chunk)
        findings = []
        if "张三" in chunk:
            findings.append(
                {
                    "label": "person",
                    "text": "张三",
                }
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps(findings, ensure_ascii=False)}}
                ]
            },
        )

    text = "第一段内容。" * 8 + "\n张三提交申请。" + "第二段内容。" * 8
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    detector = LocalLLMDetector(
        base_url="http://local/v1",
        model="test",
        client=client,
        max_chunk_chars=40,
    )
    findings = await detector.detect(text)
    assert len(calls) > 1
    assert [(text[item.start : item.end], item.label) for item in findings] == [
        ("张三", "person")
    ]
    await client.aclose()


@pytest.mark.asyncio
async def test_local_llm_locates_every_repeated_value_without_model_offsets() -> None:
    async def handler(_: httpx.Request) -> httpx.Response:
        content = json.dumps(
            [{"label": "organization", "text": "恒力集团"}],
            ensure_ascii=False,
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    detector = LocalLLMDetector(base_url="http://local/v1", model="test", client=client)
    text = "恒力集团发布公告，恒力集团完成增持。"
    findings = await detector.detect(text)
    assert [text[item.start : item.end] for item in findings] == ["恒力集团", "恒力集团"]
    await client.aclose()


@pytest.mark.asyncio
async def test_local_llm_retries_once_after_invalid_json() -> None:
    attempts = 0

    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        content = (
            "not-json"
            if attempts == 1
            else json.dumps([], ensure_ascii=False)
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    detector = LocalLLMDetector(base_url="http://local/v1", model="test", client=client)
    assert await detector.detect("无敏感信息") == []
    assert attempts == 2
    await client.aclose()


@pytest.mark.asyncio
async def test_explicit_findings_protocol_keeps_compatible_output_without_review() -> None:
    calls = 0
    text = "来源：澄溪科技；记者方宁表示需要核实。"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        payload = json.loads(request.content)
        prompt = payload["messages"][0]["content"]
        assert "findings" in prompt
        assert "confidence" in prompt
        assert "amount 提取明确金额、业务数量" in prompt
        assert "所计对象、金额前的币种名称" in prompt
        assert "sensitive_content：" not in prompt
        assert "实际用于遮盖的匿名值、掩码、仅尾号、占位符" in prompt
        assert "只返回 JSON 数组" not in prompt
        assert '没有符合条件的实体时返回 {"findings":[]}。' in prompt
        assert "## 金融示例" not in prompt
        assert "局部补漏" not in prompt
        assert payload["response_format"] == {"type": "json_object"}
        assert json.loads(payload["messages"][1]["content"]) == {
            "operation": "classify", "text": text,
        }
        content = json.dumps({
            "findings": [{"label": "person", "text": "方宁", "confidence": 0.96}],
        }, ensure_ascii=False)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        detector = LocalLLMDetector(
            base_url="http://local/v1", model="legacy", client=client,
            response_protocol="findings",
            input_protocol="text",
        )
        findings = await detector.detect(text)
    assert calls == 1
    assert [(text[f.start:f.end], f.label) for f in findings] == [("方宁", "person")]
    assert findings[0].evidences[0].score == 0.96
