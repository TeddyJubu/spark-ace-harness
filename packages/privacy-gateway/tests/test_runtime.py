from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from privacy_gateway.config import Settings
from privacy_gateway.runtime import build_service


def direct_settings(policy_path: Path) -> Settings:
    root = Path(__file__).parents[1]
    return Settings(
        config_path=root / "config" / "settings.yaml",
        policy_path=policy_path,
        custom_rules_path=root / "policies" / "rules.zh.yaml",
        local_llm_base_url=None,
        local_llm_api_key=None,
        local_llm_model="test",
        audit_hmac_key=None,
        max_request_chars=200_000,
    )


@pytest.mark.asyncio
async def test_runtime_builds_direct_rules_and_dictionary_service(tmp_path: Path) -> None:
    source_policy = Path(__file__).parents[1] / "policies" / "default.yaml"
    payload = yaml.safe_load(source_policy.read_text(encoding="utf-8"))
    payload["routes"][0]["detectors"]["local_llm"]["enabled"] = False
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")

    service, detectors = build_service(
        direct_settings(policy_path),
        dictionary_path=Path(__file__).parents[1] / "policies" / "dictionary.example.yaml",
    )
    try:
        result = await service.redact(
            "内部核心客户；科大讯飞，api_key=abcdefghijklmnop123456，"
            "公开客服邮箱test.user@example.com",
            tenant="default",
            request_id="runtime-test",
        )
    finally:
        await service.close()

    assert detectors == {"rules", "dictionary"}
    assert result.body["redacted_text"] == (
        "内部核心客户；<ORGANIZATION:1>，api_key=<SECRET:1>，"
        "公开客服邮箱test.user@example.com"
    )
    assert result.body["replacement_map"] == {
        "<ORGANIZATION:1>": "科大讯飞",
        "<SECRET:1>": "abcdefghijklmnop123456",
    }
