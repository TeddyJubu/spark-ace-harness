from __future__ import annotations

from pathlib import Path

from .audit import AuditLogger
from .config import Settings
from .detectors import (
    DetectorOrchestrator,
    DictionaryDetector,
    LocalLLMDetector,
    RulesDetector,
)
from .policy import DetectorPolicy, PolicyEngine, load_policy
from .redaction import TextTransformer
from .service import PrivacyRedactionService
from .taxonomy import SENSITIVE_LABELS


def _enable_dictionary(document, dictionary_path: Path) -> None:
    for route in document.routes:
        config = route.detectors.get("dictionary")
        if config is None:
            config = DetectorPolicy(enabled=True, timeout_ms=500, path=str(dictionary_path))
            route.detectors["dictionary"] = config
        else:
            config.enabled = True
            config.path = str(dictionary_path)


def build_embedded_backend(settings, *, progress=None):
    from privacy_inference.embedded import EmbeddedBackend
    return EmbeddedBackend(settings.local_llm_base_model_path, settings.local_llm_model_package_path,
        device=settings.local_llm_device, cpu_threads=settings.local_llm_cpu_threads,
        queue_capacity=settings.local_llm_queue_capacity, engine=settings.local_llm_engine,
        native_runtime=settings.local_llm_native_runtime, tokenizer_path=settings.local_llm_tokenizer_path,
        prefix_cache=settings.local_llm_prefix_cache, warmup=settings.local_llm_warmup, progress=progress)


def build_service(
    settings: Settings,
    *,
    dictionary_path: Path | None = None,
    span_backend=None,
    progress=None,
) -> tuple[PrivacyRedactionService, set[str]]:
    """Build the core redaction service without creating an HTTP application."""
    document = load_policy(settings.policy_path)
    if dictionary_path is not None:
        _enable_dictionary(document, dictionary_path)
    policy = PolicyEngine(document)

    enabled_detectors = {
        name
        for route in document.routes
        for name, config in route.detectors.items()
        if config.enabled
    }
    dictionary_paths = {
        config.path
        for route in document.routes
        if (config := route.detectors.get("dictionary")) is not None
        and config.enabled
        and config.path
    }
    if "dictionary" in enabled_detectors and len(dictionary_paths) != 1:
        raise ValueError("字典检测器已启用，但没有唯一的 dictionary path")
    if "local_llm" in enabled_detectors and settings.local_llm_backend == 'api' and not settings.local_llm_base_url:
        raise ValueError("local_llm 已启用，但没有配置模型 base_url")

    system_prompt = None
    if (
        "local_llm" in enabled_detectors
        and settings.local_llm_prompt_path is not None
        and settings.local_llm_response_protocol != "entity_spans"
    ):
        try:
            system_prompt = settings.local_llm_prompt_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            raise ValueError("local_llm prompt_path must be a readable UTF-8 file") from exc
        if not system_prompt:
            raise ValueError("local_llm prompt_path must contain a nonempty prompt")
    if (
        "local_llm" in enabled_detectors
        and settings.local_llm_response_protocol in {"entity_list", "entity_spans"}
    ):
        for route in document.routes:
            config = route.detectors.get("local_llm")
            if config is None or not config.enabled:
                continue
            for label, category in route.categories.items():
                accepts_llm = not category.accept_sources or "local_llm" in category.accept_sources
                if label in SENSITIVE_LABELS and accepts_llm and category.min_score is not None:
                    raise ValueError(
                        f"Route {route.id!r}, category {label!r}: "
                        f"{settings.local_llm_response_protocol} provides no confidence; "
                        "min_score cannot apply to local_llm findings"
                    )

    allowed_labels = {
        label
        for route in document.routes
        for label in route.categories
        if label in SENSITIVE_LABELS
    }
    local_timeout_seconds = max(
        (
            config.timeout_ms / 1000
            for route in document.routes
            if (config := route.detectors.get("local_llm")) is not None
        ),
        default=8.0,
    )
    detectors = {}
    if "rules" in enabled_detectors:
        detectors["rules"] = RulesDetector.from_yaml(settings.custom_rules_path)
    if "dictionary" in enabled_detectors:
        detectors["dictionary"] = DictionaryDetector.from_yaml(next(iter(dictionary_paths)))
    if "local_llm" in enabled_detectors:
        if settings.local_llm_backend == 'embedded' or span_backend is not None:
            if settings.local_llm_response_protocol != 'entity_spans' or settings.local_llm_input_protocol != 'text':
                raise ValueError('Span backend requires entity_spans + text')
            if span_backend is None:
                progress_options = {'progress': progress} if progress is not None else {}
                span_backend = build_embedded_backend(settings, **progress_options)
        detectors["local_llm"] = LocalLLMDetector(
            base_url=settings.local_llm_base_url,
            api_key=settings.local_llm_api_key,
            model=span_backend.model if span_backend is not None else settings.local_llm_model,
            timeout_seconds=local_timeout_seconds,
            allowed_labels=allowed_labels,
            response_protocol=settings.local_llm_response_protocol,
            system_prompt=system_prompt,
            input_protocol=settings.local_llm_input_protocol,
            max_chunk_chars=settings.local_llm_max_chunk_chars,
            chunk_overlap_chars=settings.local_llm_chunk_overlap_chars,
            max_parallel_chunks=settings.local_llm_max_parallel_chunks,
            context_window_chars=settings.local_llm_context_window_chars,
            span_backend=span_backend,
        )

    service = PrivacyRedactionService(
        policy=policy,
        orchestrator=DetectorOrchestrator(detectors, policy),
        transformer=TextTransformer(),
        audit=AuditLogger(hmac_key=settings.audit_hmac_key),
        max_request_chars=settings.max_request_chars,
        embedded_backend=span_backend if settings.local_llm_backend == 'embedded' else None,
    )
    return service, enabled_detectors
