from __future__ import annotations

from typing import Protocol

from ..models import DetectionContext, Finding


class Detector(Protocol):
    name: str
    version: str

    async def detect(
        self, text: str, *, context: DetectionContext | None = None
    ) -> list[Finding]: ...
