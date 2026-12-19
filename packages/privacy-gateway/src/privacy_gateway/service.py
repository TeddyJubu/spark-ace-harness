from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from .amount_generalization import (
    DEFAULT_AMOUNT_GENERALIZATION,
    AmountGeneralizationConfig,
    has_monetary_generalization_basis,
    render_model_text,
)
from .audit import AuditEvent, AuditLogger
from .detectors import DetectorOrchestrator
from .models import DetectionContext, DetectionResult, GatewayError, InvalidRequest, PlannedFinding
from .policy import PolicyEngine
from .redaction import ReplacementRegistry, TextTransformer, coalesce_planned_findings
from .taxonomy import AMOUNT_SOURCE_LABELS, source_labels


@dataclass(frozen=True)
class RedactionResponse:
    body: dict[str, Any]


class PrivacyRedactionService:
    """Detect and transform one text value without an HTTP layer."""

    def __init__(
        self,
        *,
        policy: PolicyEngine,
        orchestrator: DetectorOrchestrator,
        transformer: TextTransformer,
        audit: AuditLogger,
        max_request_chars: int = 200_000,
        embedded_backend=None,
    ) -> None:
        self._policy = policy
        self._orchestrator = orchestrator
        self._transformer = transformer
        self._audit = audit
        self._max_request_chars = max_request_chars
        self._embedded_backend = embedded_backend

    async def start(self) -> None:
        """Initialize the embedded model if this service owns one."""
        if self._embedded_backend is not None:
            await self._embedded_backend.start()

    async def close(self) -> None:
        """Release detector resources."""
        await self._orchestrator.close()

    async def redact(
        self,
        text: str,
        *,
        tenant: str,
        request_id: str,
        amount_generalization: AmountGeneralizationConfig | None = DEFAULT_AMOUNT_GENERALIZATION,
        context: DetectionContext | None = None,
    ) -> RedactionResponse:
        if context is not None and not isinstance(context, DetectionContext):
            raise InvalidRequest("context must be a DetectionContext")
        if len(text) > self._max_request_chars:
            raise InvalidRequest("Input text exceeds the configured privacy scan limit")
        if amount_generalization is not None and not isinstance(
            amount_generalization, AmountGeneralizationConfig
        ):
            raise InvalidRequest("amount_generalization must be an AmountGeneralizationConfig")

        started = perf_counter()
        route = self._policy.route_for(tenant)
        registry = ReplacementRegistry()
        planned: list[PlannedFinding] = []
        failures: list[dict[str, str]] = []
        status = "error"
        fingerprint = self._audit.fingerprint(text.encode("utf-8"))
        try:
            if context is not None and context.excluded:
                detection = DetectionResult(())
            elif context is None:
                detection = await self._orchestrator.detect(text, route)
            else:
                detection = await self._orchestrator.detect(text, route, context=context)
            failures = [
                {"detector": item.detector, "code": item.code}
                for item in detection.failures
            ]
            original_plans = self._policy.plan_all(list(detection.findings), route)
            planned = coalesce_planned_findings(original_plans, text=text)
            transformed = self._transformer.transform(text, planned, registry)
            model_output: dict[str, Any] = {}
            if amount_generalization is not None:
                # Keep original protected spans: coalescing can assign a financial
                # label to a larger span that also contains a credential or ID.
                other_protected = [
                    item.finding for item in original_plans
                    if item.action == "mask"
                    and item.finding.label not in amount_generalization.labels
                ]
                labels: dict[str, str] = {}
                blocked: set[str] = set()
                nonmonetary: set[str] = set()
                for item in planned:
                    finding = item.finding
                    if item.action != "mask" or finding.label not in amount_generalization.labels:
                        continue
                    token = registry.stable_masks.get(
                        (finding.label, text[finding.start : finding.end])
                    )
                    if token is None:
                        continue
                    if any(
                        finding.start < other.end and finding.end > other.start
                        for other in other_protected
                    ):
                        blocked.add(token)
                    elif not has_monetary_generalization_basis(
                        text, finding.start, finding.end,
                        monetary_source=bool(
                            source_labels(finding) & (AMOUNT_SOURCE_LABELS - {"amount"})
                        ),
                        monetary_field=next((
                            str(evidence.attributes["header"])
                            for evidence in finding.evidences
                            if evidence.detector == "rules"
                            and evidence.attributes.get("source") == "attachment_table"
                            and evidence.attributes.get("header")
                        ), None),
                    ):
                        nonmonetary.add(token)
                    else:
                        labels[token] = finding.label
                for token in blocked | nonmonetary:
                    labels.pop(token, None)
                model_text, generalization_summary = render_model_text(
                    transformed.redacted_text, transformed.replacement_map,
                    labels, amount_generalization,
                )
                model_output = {
                    "model_text": model_text,
                    "amount_generalization": {
                        "significant_digits": amount_generalization.significant_digits,
                        **generalization_summary,
                        "excluded_conflict_count": len(blocked),
                        "excluded_nonmonetary_count": len(nonmonetary),
                    },
                }
            by_label = Counter(item.finding.label for item in planned)
            actions = Counter(item.action for item in planned)
            latency_ms = int((perf_counter() - started) * 1000)
            status = "success"
            return RedactionResponse(
                body={
                    "request_id": request_id,
                    "policy_version": self._policy.document.version,
                    "redacted_text": transformed.redacted_text,
                    "replacement_map": dict(registry.replacement_map),
                    "summary": {
                        "finding_count": len(planned),
                        "by_label": dict(sorted(by_label.items())),
                        "actions": dict(sorted(actions.items())),
                        "latency_ms": latency_ms,
                    },
                    "findings": [self._finding_payload(item) for item in planned],
                    **model_output,
                }
            )
        except GatewayError as exc:
            status = exc.code
            raise
        finally:
            self._audit.emit(
                AuditEvent(
                    event="privacy_redaction",
                    request_id=request_id,
                    tenant=tenant,
                    policy_version=self._policy.document.version,
                    route_id=route.id,
                    status=status,
                    request_findings=len(planned),
                    actions=(dict(Counter(item.action for item in planned)) or None),
                    failures=failures or None,
                    fingerprint=fingerprint,
                )
            )

    @staticmethod
    def _finding_payload(item: PlannedFinding) -> dict[str, object]:
        payload: dict[str, object] = {
            "label": item.finding.label,
            "start": item.finding.start,
            "end": item.finding.end,
            "action": item.action,
            "severity": item.severity,
            "detectors": sorted({evidence.detector for evidence in item.finding.evidences}),
        }
        detailed_labels = sorted(source_labels(item.finding).difference({item.finding.label}))
        if detailed_labels:
            payload["source_labels"] = detailed_labels
        return payload
