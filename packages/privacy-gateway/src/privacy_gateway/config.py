from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_MAX_CHUNK_CHARS = 2000
DEFAULT_CHUNK_OVERLAP_CHARS = 200


class LocalLLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal['api', 'embedded'] = 'api'
    base_model_path: str | None = None
    model_package_path: str | None = None
    engine: Literal['torch', 'llama_cpp'] = 'torch'
    native_runtime: str | None = None
    tokenizer_path: str | None = None
    prefix_cache: bool = True
    warmup: bool = False
    device: str = 'auto'
    cpu_threads: int = Field(default=2, ge=1)
    queue_capacity: int = Field(default=64, ge=1, le=64)
    base_url: str | None = None
    model: str = "spark-x2.6-1.7b-joint-head-replay65-850"
    api_key: str | None = None
    response_protocol: Literal["findings", "entity_list", "entity_spans"] = "entity_spans"
    prompt_path: str | None = None
    input_protocol: Literal["context", "text"] = "text"
    max_chunk_chars: int = Field(default=DEFAULT_MAX_CHUNK_CHARS, ge=2)
    chunk_overlap_chars: int = Field(default=DEFAULT_CHUNK_OVERLAP_CHARS, ge=0)
    max_parallel_chunks: int = Field(default=2, ge=1)
    context_window_chars: int = Field(default=0, ge=0, le=2000)


class PolicyPathsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str | None = None
    custom_rules_path: str | None = None


class AuditConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hmac_key: str | None = None


class LimitsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_request_chars: int = Field(default=200_000, gt=0)


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pipeline: Literal['harness', 'model_only'] = 'harness'
    local_llm: LocalLLMConfig = Field(default_factory=LocalLLMConfig)
    policy: PolicyPathsConfig = Field(default_factory=PolicyPathsConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)


def _optional(value: object) -> str | None:
    normalized = str(value).strip() if value is not None else ""
    return normalized or None


def _env(name: str, fallback: object) -> object:
    return os.environ.get(name, fallback)


def _resolve_path(value: object, default: Path, config_dir: Path) -> Path:
    if value is None or str(value).strip() == "":
        return default
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (config_dir / path).resolve()


def _load_yaml(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Runtime config must contain a YAML object: {path}")
    return payload


def _merge_config(base: dict[str, object], override: dict[str, object]) -> dict[str, object]:
    merged = dict(base)
    for key, value in override.items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(value, dict):
            merged[key] = _merge_config(base_value, value)
        else:
            merged[key] = value
    return merged


@dataclass(frozen=True)
class Settings:
    """Runtime settings for direct, in-process redaction calls."""

    config_path: Path
    policy_path: Path
    custom_rules_path: Path | None
    local_llm_base_url: str | None
    local_llm_api_key: str | None
    local_llm_model: str
    audit_hmac_key: str | None
    max_request_chars: int
    local_llm_response_protocol: Literal["findings", "entity_list", "entity_spans"] = "entity_spans"
    local_llm_prompt_path: Path | None = None
    local_llm_input_protocol: Literal["context", "text"] = "text"
    local_llm_max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS
    local_llm_max_parallel_chunks: int = 2
    local_llm_context_window_chars: int = 0
    local_llm_chunk_overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS
    local_llm_backend: str = 'api'
    local_llm_base_model_path: Path | None = None
    local_llm_model_package_path: Path | None = None
    local_llm_device: str = 'auto'
    local_llm_cpu_threads: int = 2
    local_llm_queue_capacity: int = 64
    local_llm_engine: str = 'torch'
    local_llm_native_runtime: Path | None = None
    local_llm_tokenizer_path: Path | None = None
    local_llm_prefix_cache: bool = True
    local_llm_warmup: bool = False

    @classmethod
    def load(cls, path: str | Path | None = None) -> Settings:
        project_root = Path(__file__).resolve().parents[2]
        local_config = project_root / "config" / "settings.local.yaml"
        source_config = project_root / "config" / "settings.yaml"
        installed_config = Path(__file__).resolve().parent / 'data/config/settings.yaml'
        default_config = source_config if source_config.is_file() else installed_config
        explicit_config = str(path) if path is not None else _optional(os.environ.get("PRIVACY_GATEWAY_CONFIG_PATH"))
        if explicit_config:
            config_path = Path(explicit_config).expanduser()
            if not config_path.is_absolute():
                config_path = (Path.cwd() / config_path).resolve()
            payload = _load_yaml(config_path)
        else:
            config_path = local_config if local_config.is_file() else default_config
            payload = _load_yaml(default_config)
            if local_config.is_file():
                payload = _merge_config(payload, _load_yaml(local_config))
        file_config = RuntimeConfig.model_validate(payload)

        source_policies = project_root / "policies"
        installed_policies = Path(__file__).resolve().parent / 'data/policies'
        policies_dir = source_policies if source_policies.is_dir() else installed_policies
        max_request_chars = int(
            _env("PRIVACY_GATEWAY_MAX_REQUEST_CHARS", file_config.limits.max_request_chars)
        )
        if max_request_chars <= 0:
            raise ValueError("max_request_chars must be positive")

        response_protocol = str(
            _env("PRIVACY_GATEWAY_LOCAL_LLM_RESPONSE_PROTOCOL", file_config.local_llm.response_protocol)
        ).strip()
        if response_protocol not in {"findings", "entity_list", "entity_spans"}:
            raise ValueError(
                "local_llm response_protocol must be findings, entity_list or entity_spans"
            )
        # Revalidate environment overrides using the same bounds as YAML.
        chunking = LocalLLMConfig.model_validate({
            "input_protocol": _env(
                "PRIVACY_GATEWAY_LOCAL_LLM_INPUT_PROTOCOL", file_config.local_llm.input_protocol,
            ),
            "max_chunk_chars": _env(
                "PRIVACY_GATEWAY_LOCAL_LLM_MAX_CHUNK_CHARS", file_config.local_llm.max_chunk_chars,
            ),
            "chunk_overlap_chars": _env(
                "PRIVACY_GATEWAY_LOCAL_LLM_CHUNK_OVERLAP_CHARS",
                file_config.local_llm.chunk_overlap_chars,
            ),
            "max_parallel_chunks": _env(
                "PRIVACY_GATEWAY_LOCAL_LLM_MAX_PARALLEL_CHUNKS",
                file_config.local_llm.max_parallel_chunks,
            ),
            "context_window_chars": _env(
                "PRIVACY_GATEWAY_LOCAL_LLM_CONTEXT_WINDOW_CHARS",
                file_config.local_llm.context_window_chars,
            ),
        })
        prompt_path_value = _optional(
            _env("PRIVACY_GATEWAY_LOCAL_LLM_PROMPT_PATH", file_config.local_llm.prompt_path)
        )
        prompt_path = Path(prompt_path_value).expanduser() if prompt_path_value else None
        if prompt_path is not None and not prompt_path.is_absolute():
            prompt_path = (config_path.parent / prompt_path).resolve()
        local = LocalLLMConfig.model_validate({
            **file_config.local_llm.model_dump(),
            'backend': _env('PRIVACY_GATEWAY_MODEL_BACKEND', file_config.local_llm.backend),
            'base_model_path': _env('PRIVACY_GATEWAY_BASE_MODEL_PATH', file_config.local_llm.base_model_path),
            'model_package_path': _env('PRIVACY_GATEWAY_MODEL_PACKAGE_PATH', file_config.local_llm.model_package_path),
            'device': _env('PRIVACY_GATEWAY_DEVICE', file_config.local_llm.device),
            'engine': _env('PRIVACY_GATEWAY_ENGINE', file_config.local_llm.engine),
            'native_runtime': _env('PRIVACY_GATEWAY_NATIVE_RUNTIME', file_config.local_llm.native_runtime),
            'tokenizer_path': _env('PRIVACY_GATEWAY_TOKENIZER_PATH', file_config.local_llm.tokenizer_path),
            'prefix_cache': _env('PRIVACY_GATEWAY_PREFIX_CACHE', file_config.local_llm.prefix_cache),
            'warmup': _env('PRIVACY_GATEWAY_WARMUP', file_config.local_llm.warmup),
            'cpu_threads': _env('PRIVACY_GATEWAY_CPU_THREADS', file_config.local_llm.cpu_threads),
        })
        def model_path(value):
            if not value:
                return None
            p = Path(value).expanduser()
            return p.resolve() if p.is_absolute() else (config_path.parent / p).resolve()
        return cls(
            config_path=config_path,
            policy_path=_resolve_path(
                _env("PRIVACY_GATEWAY_POLICY_PATH", file_config.policy.path),
                policies_dir / "default.yaml",
                config_path.parent,
            ),
            custom_rules_path=_resolve_path(
                _env(
                    "PRIVACY_GATEWAY_CUSTOM_RULES_PATH",
                    file_config.policy.custom_rules_path,
                ),
                policies_dir / "rules.zh.yaml",
                config_path.parent,
            ),
            local_llm_base_url=_optional(
                _env("PRIVACY_GATEWAY_LOCAL_LLM_BASE_URL", file_config.local_llm.base_url)
            ),
            local_llm_api_key=_optional(
                _env("PRIVACY_GATEWAY_LOCAL_LLM_API_KEY", file_config.local_llm.api_key)
            ),
            local_llm_model=str(
                _env("PRIVACY_GATEWAY_LOCAL_LLM_MODEL", file_config.local_llm.model)
            ).strip(),
            audit_hmac_key=_optional(
                _env("PRIVACY_GATEWAY_AUDIT_HMAC_KEY", file_config.audit.hmac_key)
            ),
            max_request_chars=max_request_chars,
            local_llm_response_protocol=response_protocol,
            local_llm_prompt_path=prompt_path,
            local_llm_input_protocol=chunking.input_protocol,
            local_llm_max_chunk_chars=chunking.max_chunk_chars,
            local_llm_chunk_overlap_chars=chunking.chunk_overlap_chars,
            local_llm_max_parallel_chunks=chunking.max_parallel_chunks,
            local_llm_context_window_chars=chunking.context_window_chars,
            local_llm_backend=local.backend,
            local_llm_base_model_path=model_path(local.base_model_path),
            local_llm_model_package_path=model_path(local.model_package_path),
            local_llm_device=local.device,
            local_llm_cpu_threads=local.cpu_threads,
            local_llm_queue_capacity=local.queue_capacity,
            local_llm_engine=local.engine,
            local_llm_native_runtime=model_path(local.native_runtime),
            local_llm_tokenizer_path=model_path(local.tokenizer_path),
            local_llm_prefix_cache=local.prefix_cache,
            local_llm_warmup=local.warmup,
        )
