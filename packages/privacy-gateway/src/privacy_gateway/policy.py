from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .models import Action, Finding, PlannedFinding
from .taxonomy import normalize_finding

SEVERITY_ORDER = {"low": 1, "medium": 2, "high": 3, "critical": 4}
KNOWN_DETECTORS = {"rules", "dictionary", "local_llm"}


class CategoryPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Literal["low", "medium", "high", "critical"] = "medium"
    action: Action = "mask"
    placeholder: str | None = None
    accept_sources: list[str] = Field(default_factory=list)
    min_score: float | None = Field(default=None, ge=0, le=1)
    override_other_findings: bool = False

    @field_validator("placeholder")
    @classmethod
    def validate_placeholder(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            value.format(label="LABEL", ordinal=1)
        except (IndexError, KeyError, ValueError) as exc:
            raise ValueError("placeholder may only use {label} and {ordinal}") from exc
        if value.format(label="LABEL", ordinal=1) == value.format(label="LABEL", ordinal=2):
            raise ValueError("mask placeholder must include {ordinal} for reversible mapping")
        return value

    @model_validator(mode="after")
    def validate_action_options(self) -> CategoryPolicy:
        if self.action != "mask" and self.placeholder is not None:
            raise ValueError("placeholder is only valid for mask action")
        if self.override_other_findings and self.action != "allow":
            raise ValueError("override_other_findings requires allow action")
        return self


class DetectorPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    timeout_ms: int = Field(default=2000, gt=0, le=300_000)
    path: str | None = None


class RoutePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    tenant: str = "*"
    failure_mode: Literal["open", "closed"] | None = None
    unknown_category_action: Action = "mask"
    detectors: dict[str, DetectorPolicy] = Field(default_factory=dict)
    categories: dict[str, CategoryPolicy] = Field(default_factory=dict)


class PolicyDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    failure_mode: Literal["open", "closed"] = "closed"
    routes: list[RoutePolicy]

    @model_validator(mode="after")
    def validate_routes(self) -> PolicyDocument:
        if not self.routes:
            raise ValueError("At least one policy route is required")
        route_ids = [route.id for route in self.routes]
        if len(route_ids) != len(set(route_ids)):
            raise ValueError("Policy route ids must be unique")
        for route in self.routes:
            unknown_detectors = set(route.detectors).difference(KNOWN_DETECTORS)
            if unknown_detectors:
                raise ValueError(
                    f"Route {route.id!r} has unknown detectors: {sorted(unknown_detectors)}"
                )
            if not any(config.enabled for config in route.detectors.values()):
                raise ValueError(f"Route {route.id!r} must enable at least one detector")
            placeholder_labels: dict[str, str] = {}
            for label, category in route.categories.items():
                unknown_sources = set(category.accept_sources).difference(KNOWN_DETECTORS)
                if unknown_sources:
                    raise ValueError(
                        f"Category {label!r} has unknown accept_sources: {sorted(unknown_sources)}"
                    )
                if category.action == "mask":
                    template = category.placeholder or "<{label}:{ordinal}>"
                    sample = template.format(label=label.upper(), ordinal=1)
                    previous_label = placeholder_labels.get(sample)
                    if previous_label is not None:
                        raise ValueError(
                            f"Categories {previous_label!r} and {label!r} produce the same "
                            f"placeholder {sample!r}"
                        )
                    placeholder_labels[sample] = label
        return self


def load_policy(path: str | Path) -> PolicyDocument:
    file_path = Path(path)
    payload = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("Policy file must contain a YAML object")
    return PolicyDocument.model_validate(payload)


class PolicyEngine:
    def __init__(self, document: PolicyDocument) -> None:
        self.document = document

    def route_for(self, tenant: str) -> RoutePolicy:
        for route in self.document.routes:
            if fnmatch(tenant, route.tenant):
                return route
        raise ValueError(f"No privacy policy route matches tenant={tenant!r}")

    def failure_mode(self, route: RoutePolicy) -> str:
        return route.failure_mode or self.document.failure_mode

    def plan(self, finding: Finding, route: RoutePolicy) -> PlannedFinding | None:
        finding = normalize_finding(finding)
        category = route.categories.get(finding.label)
        if category is None:
            return PlannedFinding(
                finding=finding,
                action=route.unknown_category_action,
                severity="medium",
                placeholder_template=None,
            )
        sources = {evidence.detector for evidence in finding.evidences}
        if category.accept_sources and not sources.intersection(category.accept_sources):
            return None
        if category.min_score is not None:
            scores = [
                evidence.score for evidence in finding.evidences if evidence.score is not None
            ]
            if not scores or max(scores) < category.min_score:
                return None
        return PlannedFinding(
            finding=finding,
            action=category.action,
            severity=category.severity,
            placeholder_template=category.placeholder,
        )

    def plan_all(self, findings: list[Finding], route: RoutePolicy) -> list[PlannedFinding]:
        planned = [self.plan(finding, route) for finding in findings]
        resolved = [item for item in planned if item is not None]
        overrides = [
            item
            for item in resolved
            if item.action == "allow"
            and route.categories.get(item.finding.label) is not None
            and route.categories[item.finding.label].override_other_findings
        ]
        if not overrides:
            return resolved
        return [
            item
            for item in resolved
            if item in overrides
            or any(
                evidence.detector == "rules" and evidence.attributes.get("always_sensitive")
                for evidence in item.finding.evidences
            )
            or not any(
                override.finding.start <= item.finding.start
                and item.finding.end <= override.finding.end
                for override in overrides
            )
        ]


def planned_priority(item: PlannedFinding) -> tuple[int, float, int]:
    scores = [
        evidence.score for evidence in item.finding.evidences if evidence.score is not None
    ]
    return (
        SEVERITY_ORDER[item.severity],
        max(scores, default=-1.0),
        item.finding.end - item.finding.start,
    )
