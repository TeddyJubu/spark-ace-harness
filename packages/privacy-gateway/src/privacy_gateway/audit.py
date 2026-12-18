from __future__ import annotations

import hashlib
import hmac
import json
import logging
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AuditEvent:
    event: str
    request_id: str
    tenant: str
    policy_version: str
    route_id: str
    status: str
    request_findings: int = 0
    actions: dict[str, int] | None = None
    failures: list[dict[str, str]] | None = None
    fingerprint: str | None = None


class AuditLogger:
    def __init__(self, *, hmac_key: str | None = None) -> None:
        self._logger = logging.getLogger("privacy_gateway.audit")
        self._hmac_key = hmac_key.encode("utf-8") if hmac_key else None

    def fingerprint(self, payload: bytes) -> str | None:
        if self._hmac_key is None:
            return None
        return hmac.new(self._hmac_key, payload, hashlib.sha256).hexdigest()

    def emit(self, event: AuditEvent) -> None:
        safe: dict[str, Any] = {
            key: value for key, value in asdict(event).items() if value is not None
        }
        self._logger.info(json.dumps(safe, ensure_ascii=False, sort_keys=True))
