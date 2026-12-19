from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

Action = Literal["allow", "mask"]


@dataclass(frozen=True)
class DetectionContext:
    """Trusted metadata and bounded neighboring text for contextual detection.

    ``text`` remains the only extraction target. The fields here are context
    hints; the model must copy entities only from the current text segment.
    """

    context_before: str = ""
    context_after: str = ""
    message_role: str | None = None
    field_path: str | None = None
    title: str | None = None
    table_headers: tuple[str, ...] = ()
    source_type: str | None = None
    source_verified: bool | None = None

    def __post_init__(self) -> None:
        for name in ("context_before", "context_after"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a string")
        for name in ("message_role", "field_path", "title", "source_type"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or len(value) > 1000):
                raise ValueError(f"{name} must be a string of at most 1000 characters")
        if self.source_verified is not None and not isinstance(self.source_verified, bool):
            raise TypeError("source_verified must be a boolean or None")
        if isinstance(self.table_headers, str):
            raise TypeError("table_headers must be a sequence of strings")
        headers = tuple(self.table_headers)
        if len(headers) > 32 or any(not isinstance(h, str) or len(h) > 128 for h in headers):
            raise ValueError("table_headers supports at most 32 strings of 128 characters")
        object.__setattr__(self, "table_headers", headers)

    @property
    def excluded(self) -> bool:
        """The caller identifies system content; never infer roles from prose."""
        if self.message_role and self.message_role.lower() == "system":
            return True
        parts = re.findall(r"[^.\[\]/]+", self.field_path or "")
        leaf = parts[-1].strip("\"'") if parts else ""
        return leaf.lower() == "system_prompt"

    def as_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "context_before": self.context_before,
            "context_after": self.context_after,
        }
        optional = {
            "message_role": self.message_role,
            "field_path": self.field_path,
            "title": self.title,
            "source_type": self.source_type,
            "source_verified": self.source_verified,
        }
        payload.update({key: value for key, value in optional.items() if value is not None})
        if self.table_headers:
            payload["table_headers"] = list(self.table_headers)
        return payload


@dataclass(frozen=True)
class Evidence:
    detector: str
    detector_version: str
    score: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Finding:
    """A sensitive span. Offsets are Python Unicode code-point offsets [start, end)."""

    label: str
    start: int
    end: int
    evidences: tuple[Evidence, ...]

    def validate_for(self, text: str) -> bool:
        return 0 <= self.start < self.end <= len(text)


@dataclass(frozen=True)
class PlannedFinding:
    finding: Finding
    action: Action
    severity: str
    placeholder_template: str | None = None


@dataclass(frozen=True)
class DetectionFailure:
    detector: str
    code: str


@dataclass(frozen=True)
class DetectionResult:
    findings: tuple[Finding, ...]
    failures: tuple[DetectionFailure, ...] = ()


class GatewayError(RuntimeError):
    code = "gateway_error"
    status_code = 500

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.safe_message = message
        self.details = details or {}


class InvalidRequest(GatewayError):
    code = "invalid_request"
    status_code = 400


class DetectionUnavailable(GatewayError):
    code = "detector_unavailable"
    status_code = 503
