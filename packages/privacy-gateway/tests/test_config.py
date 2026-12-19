from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

from privacy_gateway.config import RuntimeConfig, Settings, _merge_config
from privacy_gateway.prompts import DEFAULT_SYSTEM_PROMPT


def test_nested_local_config_overrides_only_selected_values() -> None:
    merged = _merge_config(
        {"local_llm": {"model": "base"}, "limits": {"max_request_chars": 200_000}},
        {"local_llm": {"model": "override"}},
    )
    assert merged == {
        "local_llm": {"model": "override"},
        "limits": {"max_request_chars": 200_000},
    }


def test_yaml_config_loads_and_environment_overrides(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "settings.yaml"
    config_path.write_text(
        """local_llm:
  base_url: http://127.0.0.1:11434/v1
  model: qwen-test
limits:
  max_request_chars: 1234
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("PRIVACY_GATEWAY_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("PRIVACY_GATEWAY_LOCAL_LLM_MODEL", "qwen-env")

    settings = Settings.load()

    assert settings.config_path == config_path
    assert settings.local_llm_base_url == "http://127.0.0.1:11434/v1"
    assert settings.local_llm_model == "qwen-env"
    assert settings.max_request_chars == 1234
    assert settings.local_llm_response_protocol == "entity_spans"
    assert settings.local_llm_prompt_path is None


def test_bundled_default_config_matches_runtime_schema() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "settings.yaml"
    config = RuntimeConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    assert config.local_llm.response_protocol == "entity_spans"
    assert config.local_llm.input_protocol == "text"
    assert config.local_llm.prompt_path is None
    assert config.local_llm.max_chunk_chars == 2000
    assert config.local_llm.chunk_overlap_chars == 200
    assert config.local_llm.context_window_chars == 0
    assert config.local_llm.model == "spark-x2.6-1.7b-joint-head-replay65-850"
    assert config.local_llm.base_url is None


def test_empty_runtime_config_matches_bundled_head_contract() -> None:
    config = RuntimeConfig()
    assert config.local_llm.response_protocol == "entity_spans"
    assert config.local_llm.input_protocol == "text"
    assert config.local_llm.max_chunk_chars == 2000
    assert config.local_llm.chunk_overlap_chars == 200
    assert config.local_llm.context_window_chars == 0


def test_packaged_prompt_matches_the_registered_training_prompt() -> None:
    assert hashlib.sha256(DEFAULT_SYSTEM_PROMPT.encode("utf-8")).hexdigest() == (
        "49c5efa6df278289d9f8f4b63a6ee37889853f09e17715ad9b1e7f4e5bd89db0"
    )
    assert "context_before" not in DEFAULT_SYSTEM_PROMPT
    assert "context_after" not in DEFAULT_SYSTEM_PROMPT
