from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from collections.abc import Iterable

from privacy_inference.protocol import SpanAPIError

from ..models import (
    DetectionContext,
    DetectionFailure,
    DetectionResult,
    DetectionUnavailable,
    Evidence,
    Finding,
)
from ..policy import PolicyEngine, RoutePolicy
from .base import Detector

PROPAGATED_LABELS = {
    "person",
    "organization",
    "contact",
    "address",
    "identifier",
    "account",
    "date",
    "private_person",
    "legal_participant",
    "organization_name",
    "customer_supplier",
    "related_party",
    "contract_party",
    "government_id",
    "account_number",
    "financial_account",
    "private_email",
    "private_phone",
    "private_address",
    "organization_identifier",
    "project_code",
    "contract_number",
    "case_identifier",
    "vehicle_plate",
    "property_identifier",
}

_PERSON_SUFFIXES = tuple("路街巷道镇村区县市省") + (
    "公司",
    "集团",
    "学校",
    "医院",
    "大学",
    "中心",
)

_ORGANIZATION_CONTINUATIONS = (
    "科技",
    "有限",
    "股份",
    "集团",
    "公司",
    "银行",
    "医院",
    "学校",
    "大学",
    "中心",
    "研究院",
    "管理局",
    "委员会",
    "Reception",
    "Court",
    "Hospital",
    "Prison",
    "Centre",
    "Company",
)


def _deduplicate(findings: Iterable[Finding]) -> list[Finding]:
    grouped: dict[tuple[str, int, int], list[Evidence]] = defaultdict(list)
    for finding in findings:
        grouped[(finding.label, finding.start, finding.end)].extend(finding.evidences)
    result = [
        Finding(label=key[0], start=key[1], end=key[2], evidences=tuple(value))
        for key, value in grouped.items()
    ]
    return sorted(result, key=lambda item: (item.start, item.end, item.label))


def _safe_propagation_span(text: str, finding: Finding, start: int, end: int) -> bool:
    raw = text[finding.start : finding.end]
    if len(raw.strip()) < 2 or (raw.isascii() and len(raw.strip()) < 4):
        return False
    if raw.isascii() and finding.label in {
        "organization",
        "customer_supplier",
        "organization_name",
        "related_party",
        "contract_party",
        "project_code",
    }:
        adjacent = text[start - 1 : start] if start else ""
        adjacent += text[end : end + 1]
        if any(char.isascii() and (char.isalnum() or char == "_") for char in adjacent):
            return False
    if finding.label in {"person", "private_person", "legal_participant"}:
        suffix = text[end : end + 3]
        if any(suffix.startswith(value) for value in _PERSON_SUFFIXES):
            return False
        if raw.isascii():
            if start > 0 and text[start - 1].isalnum():
                return False
            if end < len(text) and text[end].isalnum():
                return False
    if finding.label in {
        "organization",
        "organization_name",
        "customer_supplier",
        "related_party",
        "contract_party",
    }:
        suffix = text[end : end + 16].lstrip()
        if any(suffix.startswith(value) for value in _ORGANIZATION_CONTINUATIONS):
            return False
    return True


def _propagate_exact_repeats(text: str, findings: list[Finding]) -> list[Finding]:
    """Copy high-confidence entity labels to every exact repeated occurrence."""
    expanded = list(findings)
    existing = {(item.label, item.start, item.end) for item in findings}
    seeds: dict[tuple[str, str], Finding] = {}
    for finding in findings:
        if finding.label not in PROPAGATED_LABELS:
            continue
        if any(e.detector == "rules" for e in finding.evidences):
            # A field-specific hard rule must not label the same characters
            # inside an unrelated token or masked value elsewhere in the text.
            continue
        if any(e.attributes.get("context_sensitive") for e in finding.evidences):
            # A private occurrence does not make the same name private in a
            # separate public chunk. Propagation would override that decision.
            continue
        raw = text[finding.start : finding.end]
        seeds.setdefault((finding.label, raw), finding)

    for (label, raw), seed in seeds.items():
        for match in re.finditer(re.escape(raw), text):
            key = (label, match.start(), match.end())
            if key in existing or not _safe_propagation_span(
                text, seed, match.start(), match.end()
            ):
                continue
            evidences = tuple(
                Evidence(
                    detector=evidence.detector,
                    detector_version=evidence.detector_version,
                    score=evidence.score,
                    attributes={**evidence.attributes, "propagated_exact_match": True},
                )
                for evidence in seed.evidences
            )
            expanded.append(Finding(label, match.start(), match.end(), evidences))
            existing.add(key)
    return expanded


class DetectorOrchestrator:
    def __init__(self, detectors: dict[str, Detector], policy: PolicyEngine) -> None:
        self._detectors = detectors
        self._policy = policy

    async def close(self) -> None:
        for detector in self._detectors.values():
            close = getattr(detector, "aclose", None)
            if close is not None:
                await close()

    async def _run_one(
        self,
        detector_name: str,
        text: str,
        timeout_ms: int,
        context: DetectionContext | None = None,
    ) -> tuple[list[Finding], DetectionFailure | None]:
        detector = self._detectors.get(detector_name)
        if detector is None:
            return [], DetectionFailure(detector_name, "not_registered")
        try:
            if context is None:
                detected = detector.detect(text)
            else:
                detected = detector.detect(text, context=context)
            findings = await asyncio.wait_for(detected, timeout=timeout_ms / 1000)
        except TimeoutError:
            return [], DetectionFailure(detector_name, "timeout")
        except SpanAPIError as exc:
            return [], DetectionFailure(detector_name, exc.code)
        # Detector libraries can fail in arbitrary ways. Convert every crash into
        # an explicit fail-open/closed result without leaking exception text.
        except Exception:  # noqa: BLE001
            return [], DetectionFailure(detector_name, "failed")
        valid = [finding for finding in findings if finding.validate_for(text)]
        if len(valid) != len(findings):
            return valid, DetectionFailure(detector_name, "invalid_offsets")
        return valid, None

    async def detect(
        self,
        text: str,
        route: RoutePolicy,
        detector_names: frozenset[str] | None = None,
        context: DetectionContext | None = None,
    ) -> DetectionResult:
        if not text or (context is not None and context.excluded):
            return DetectionResult(())
        tasks = [
            asyncio.create_task(self._run_one(name, text, config.timeout_ms, context))
            for name, config in route.detectors.items()
            if config.enabled and (detector_names is None or name in detector_names)
        ]
        findings: list[Finding] = []
        failures: list[DetectionFailure] = []
        for detected, failure in await asyncio.gather(*tasks):
            findings.extend(detected)
            if failure is not None:
                failures.append(failure)

        if failures and self._policy.failure_mode(route) == "closed":
            raise DetectionUnavailable(
                "One or more required privacy detectors failed",
                details={
                    "failures": [
                        {"detector": failure.detector, "code": failure.code} for failure in failures
                    ]
                },
            )
        propagated = _propagate_exact_repeats(text, _deduplicate(findings))
        return DetectionResult(tuple(_deduplicate(propagated)), tuple(failures))
