from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from urllib.parse import urlsplit

from .amount_generalization import FINANCIAL_LABELS, is_complete_monetary_span
from .models import Finding, PlannedFinding
from .policy import planned_priority
from .taxonomy import normalize_label, source_labels


@dataclass(frozen=True)
class TransformResult:
    redacted_text: str
    replacement_map: dict[str, str]


@dataclass
class ReplacementRegistry:
    counters: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    stable_masks: dict[tuple[str, str], str] = field(default_factory=dict)
    replacement_map: dict[str, str] = field(default_factory=dict)
    reserved_inputs: list[str] = field(default_factory=list, repr=False)

    def reserve_input(self, text: str) -> None:
        if any(token in text for token in self.replacement_map):
            raise ValueError("Input contains a placeholder already assigned by this registry")
        self.reserved_inputs.append(text)

    def get_or_create(self, item: PlannedFinding, raw: str) -> str:
        cache_key = (item.finding.label, raw)
        replacement = self.stable_masks.get(cache_key)
        if replacement is not None:
            return replacement
        template = item.placeholder_template or "<{label}:{ordinal}>"
        previous = None
        while True:
            self.counters[item.finding.label] += 1
            replacement = template.format(
                label=item.finding.label.upper(),
                ordinal=self.counters[item.finding.label],
            )
            if not replacement or replacement == previous:
                raise ValueError("Placeholder template must produce distinct nonempty ordinals")
            if replacement not in self.replacement_map and not any(
                replacement in source for source in self.reserved_inputs
            ):
                break
            previous = replacement
        self.stable_masks[cache_key] = replacement
        self.replacement_map[replacement] = raw
        return replacement


def restore_placeholders(text: str, replacement_map: Mapping[str, str]) -> str:
    """Restore exact placeholders using a mapping from the same redaction request."""
    tokens = [token for token in replacement_map if token]
    if not tokens:
        return text
    pattern = re.compile("|".join(re.escape(token) for token in sorted(tokens, key=len, reverse=True)))
    return pattern.sub(lambda match: replacement_map[match.group()], text)


def _boundary_priority(item: PlannedFinding) -> tuple[int, int, float, int]:
    evidences = tuple(
        evidence for evidence in item.finding.evidences
        if evidence.attributes.get("boundary_authority") is not False
    )
    sources = {evidence.detector for evidence in evidences}
    source_rank = 2 if "dictionary" in sources else 1 if "rules" in sources else 0
    scored = replace(item, finding=replace(item.finding, evidences=evidences))
    return (source_rank, *planned_priority(scored))


def _split_approximate_boundaries(protected: list[PlannedFinding]) -> list[PlannedFinding]:
    """Keep independent semantic entities inside an approximate rule candidate.

    Subtract the independently detected spans from the rule's range, retaining
    every residual fragment as protected. This changes neither the model output
    nor the protected character union, and never guesses that a gap is public.
    """
    anchors = sorted((
        item for item in protected
        if any(evidence.detector in {"dictionary", "local_llm"}
               for evidence in item.finding.evidences)
    ), key=lambda item: (item.finding.start, item.finding.end))
    resolved = []
    for item in protected:
        finding = item.finding
        if not finding.evidences or not all(
            evidence.detector == "rules"
            and evidence.attributes.get("boundary_kind") == "approximate"
            and not evidence.attributes.get("checksum_valid")
            for evidence in finding.evidences
        ):
            resolved.append(item)
            continue
        intervals: list[tuple[int, int]] = []
        overlapping_anchors = False
        for anchor in anchors:
            if anchor.finding.start >= finding.end:
                break
            start = max(finding.start, anchor.finding.start)
            end = min(finding.end, anchor.finding.end)
            if start >= end:
                continue
            if intervals and start < intervals[-1][1]:
                overlapping_anchors = True
                intervals[-1] = (intervals[-1][0], max(intervals[-1][1], end))
            else:
                intervals.append((start, end))
        # Only disjoint anchors are independent. Conflicting/nested candidates
        # can be shortened later by boundary resolution; retain the broad rule
        # as a safety net rather than subtracting their unverified union.
        if overlapping_anchors or len(intervals) < 2:
            resolved.append(item)
            continue
        cursor = finding.start
        for start, end in [*intervals, (finding.end, finding.end)]:
            if cursor < start:
                evidences = tuple(
                    replace(evidence, attributes={
                        **evidence.attributes,
                        "boundary_resolution": "protected_residual",
                        "original_start": finding.start,
                        "original_end": finding.end,
                    })
                    for evidence in finding.evidences
                )
                resolved.append(replace(item, finding=replace(
                    finding, start=cursor, end=start, evidences=evidences,
                )))
            cursor = end
    return resolved


def _contained_identifier_boundary(
    prior: PlannedFinding, item: PlannedFinding,
) -> PlannedFinding | None:
    """A phone-shaped substring must not retype a complete identified account/ID."""
    for container, phone in ((prior, item), (item, prior)):
        if (
            normalize_label(container.finding.label) not in {"identifier", "account"}
            or normalize_label(phone.finding.label) != "contact"
            or "private_phone" not in source_labels(phone.finding)
            or container.finding.start > phone.finding.start
            or container.finding.end < phone.finding.end
        ):
            continue
        if not any(evidence.detector in {"dictionary", "local_llm"}
                   for evidence in container.finding.evidences):
            continue
        if any(evidence.detector == "dictionary" or evidence.attributes.get("checksum_valid")
               for evidence in phone.finding.evidences):
            continue
        return container
    return None


def _credential_uri_model_anchor(
    prior: PlannedFinding, item: PlannedFinding, text: str | None,
) -> PlannedFinding | None:
    """Prefer a complete model URI over a wider credential-rule candidate."""
    if text is None:
        return None
    candidates = ((prior, item), (item, prior))
    for model_item, rule_item in candidates:
        if normalize_label(model_item.finding.label) not in {"contact", "secret"}:
            continue
        if not any(
            e.detector in {"local_llm", "dictionary"}
            for e in model_item.finding.evidences
        ):
            continue
        if not rule_item.finding.evidences or not all(
            e.detector == "rules"
            and e.attributes.get("rule") == "private_url_credentials"
            and e.attributes.get("boundary_kind") == "credential_uri"
            and e.attributes.get("structured_uri") is True
            for e in rule_item.finding.evidences
        ):
            continue
        if model_item.finding.start != rule_item.finding.start:
            continue
        if model_item.finding.end > rule_item.finding.end:
            continue
        raw = text[model_item.finding.start:model_item.finding.end]
        rule_raw = text[rule_item.finding.start:rule_item.finding.end]
        try:
            anchor_uri = urlsplit(raw)
            rule_uri = urlsplit(rule_raw)
        except ValueError:
            continue
        authority_start = rule_item.finding.start + len(rule_uri.scheme) + 3
        authority_end = authority_start + len(rule_uri.netloc)
        credential_end = authority_start + rule_uri.netloc.rfind("@")
        bounds = {
            "uri_authority_start": authority_start,
            "uri_authority_end": authority_end,
            "credential_start": authority_start,
            "credential_end": credential_end,
        }
        if not all(
            type(e.attributes.get(key)) is int and e.attributes[key] == value
            for e in rule_item.finding.evidences for key, value in bounds.items()
        ):
            continue
        if not (
            authority_start < credential_end < authority_end <= model_item.finding.end
            and rule_uri.netloc.count("@") == 1
            and anchor_uri.scheme.lower() == rule_uri.scheme.lower()
            and anchor_uri.netloc == rule_uri.netloc
            and raw == raw.strip()
        ):
            continue
        suffix = text[model_item.finding.end:rule_item.finding.end]
        # A query or fragment can itself contain a Unicode credential. A model
        # ending halfway through such a value is not proof that the remainder is
        # prose; keep the complete rule span in this ambiguous case.
        if suffix and (rule_uri.query or rule_uri.fragment):
            continue
        # Keep path/query/fragment continuations, encoded data and ASCII tokens.
        # Only an unsegmented Unicode-language tail can use the model's semantic
        # boundary. Unicode domains and complete paths remain untouched otherwise.
        if suffix and not all(not char.isascii() and char.isalpha() for char in suffix):
            continue
        return model_item
    return None


def _complete_nested_boundary(
    prior: PlannedFinding, item: PlannedFinding, text: str | None,
) -> tuple[int, int] | None:
    """Keep a complete nested name/address/date, while excluding field/prose spans."""
    if text is None or normalize_label(item.finding.label) not in {
        "organization", "address", "date",
    }:
        return None
    first, second = prior.finding, item.finding
    if first.start <= second.start and first.end >= second.end:
        longer, shorter = first, second
    elif second.start <= first.start and second.end >= first.end:
        longer, shorter = second, first
    else:
        return None
    raw = text[longer.start:longer.end]
    if not 2 <= len(raw) <= 256 or raw != raw.strip():
        return None
    if re.search(r"[\n\r：，。！？；;]", raw):
        return None
    if normalize_label(item.finding.label) != "date" and ":" in raw:
        return None
    # A wider model span may contain a correct entity followed by prose.
    # Inspect the extension after the shorter entity, not words inside its name.
    tail = text[shorter.end:longer.end].lstrip()
    if re.match(
        r"(?:已|将|拟|曾|现|正在)?(?:发布|披露|宣布|表示|认为|完成|召开|签署|"
        r"获得|计划|预计|居住|租住|发生|盗窃|作案|用于)", tail,
    ):
        return None
    if re.search(r"(?:发布公告|公告称|表示|认为|以下简称|的通知|的公告)$", raw):
        return None
    return longer.start, longer.end


def coalesce_planned_findings(
    planned: list[PlannedFinding], *, text: str | None = None,
) -> list[PlannedFinding]:
    """Resolve approximate candidates, then coalesce remaining protected overlaps."""
    protected = _split_approximate_boundaries([item for item in planned if item.action == "mask"])
    ordered = sorted(
        protected,
        key=lambda item: (item.finding.start, item.finding.end, item.finding.label),
    )
    result: list[PlannedFinding] = []
    for item in ordered:
        if not result:
            result.append(item)
            continue
        prior = result[-1]
        if item.finding.start >= prior.finding.end:
            result.append(item)
            continue
        container = _contained_identifier_boundary(prior, item)
        model_uri = _credential_uri_model_anchor(prior, item, text)
        winner = model_uri or container or max(
            (prior, item), key=_boundary_priority,
        )
        same_label = prior.finding.label == item.finding.label
        start = min(prior.finding.start, item.finding.start)
        end = max(prior.finding.end, item.finding.end)
        if model_uri is not None:
            start, end = model_uri.finding.start, model_uri.finding.end
        elif same_label and winner.finding.label in FINANCIAL_LABELS:
            spans = {(prior.finding.start, prior.finding.end),
                     (item.finding.start, item.finding.end), (start, end)}
            complete = [span for span in spans if text is not None
                        and is_complete_monetary_span(text, *span)]
            if complete:
                start, end = max(complete, key=lambda span: span[1] - span[0])
        elif same_label and (
            (prior.finding.start <= item.finding.start and prior.finding.end >= item.finding.end)
            or (item.finding.start <= prior.finding.start and item.finding.end >= prior.finding.end)
        ):
            # Only nested spans can safely choose one boundary. A true partial
            # overlap must retain the union, including both exclusive tails.
            complete_boundary = _complete_nested_boundary(prior, item, text)
            start, end = complete_boundary or (winner.finding.start, winner.finding.end)
        evidence_groups = (prior, item)
        evidences = tuple(
            replace(evidence, attributes={**evidence.attributes, "boundary_authority": False})
            if ((container is not None and candidate is not container)
                or (model_uri is not None and candidate is not model_uri)) else evidence
            for candidate in evidence_groups for evidence in candidate.finding.evidences
        )
        merged_finding = Finding(
            label=winner.finding.label,
            start=start,
            end=end,
            # Retain the phone evidence for audit, but a rejected phone type
            # must not grant rule priority or confidence to the chosen ID.
            evidences=evidences,
        )
        merged_severity = winner.severity
        if model_uri is not None and any(candidate.severity == "critical" for candidate in evidence_groups):
            merged_severity = "critical"
        result[-1] = replace(winner, finding=merged_finding, severity=merged_severity)
    allowed = [item for item in planned if item.action == "allow"]
    return sorted(
        [*allowed, *result],
        key=lambda item: (item.finding.start, item.finding.end),
    )


class TextTransformer:
    def transform(
        self,
        text: str,
        planned: list[PlannedFinding],
        registry: ReplacementRegistry | None = None,
    ) -> TransformResult:
        registry = registry or ReplacementRegistry()
        registry.reserve_input(text)
        edits: list[tuple[int, int, str]] = []
        for item in coalesce_planned_findings(planned, text=text):
            if item.action != "mask":
                continue
            raw = text[item.finding.start : item.finding.end]
            replacement = registry.get_or_create(item, raw)
            edits.append((item.finding.start, item.finding.end, replacement))

        for start, end, replacement in sorted(edits, reverse=True):
            text = text[:start] + replacement + text[end:]
        return TransformResult(
            redacted_text=text,
            replacement_map=dict(registry.replacement_map),
        )
