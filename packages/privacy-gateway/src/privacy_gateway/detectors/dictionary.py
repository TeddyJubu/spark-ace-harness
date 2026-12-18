from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..models import DetectionContext, Evidence, Finding


@dataclass(frozen=True)
class DictionaryEntry:
    term: str
    label: str
    case_sensitive: bool = False
    provenance: str | None = None


class DictionaryDetector:
    name = "dictionary"
    version = "1"

    def __init__(self, entries: tuple[DictionaryEntry, ...] = ()) -> None:
        self._entries = entries
        self._patterns = tuple(
            (
                entry,
                re.compile(
                    re.escape(entry.term),
                    0 if entry.case_sensitive else re.IGNORECASE,
                ),
            )
            for entry in entries
        )

    @classmethod
    def from_yaml(cls, path: str | Path | None) -> DictionaryDetector:
        if path is None:
            return cls()
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Dictionary file does not exist: {file_path}")
        payload = yaml.safe_load(file_path.read_text(encoding="utf-8")) or []
        if not isinstance(payload, list):
            raise TypeError("Dictionary YAML must contain a list")
        entries: list[DictionaryEntry] = []
        for item in payload:
            if not isinstance(item, dict) or not item.get("term") or not item.get("label"):
                raise ValueError("Each dictionary entry requires term and label")
            if item.get("label") == "public_information" and not item.get("provenance"):
                raise ValueError("public_information dictionary entries require provenance")
            entries.append(
                DictionaryEntry(
                    term=str(item["term"]),
                    label=str(item["label"]),
                    case_sensitive=bool(item.get("case_sensitive", False)),
                    provenance=(str(item["provenance"]) if item.get("provenance") else None),
                )
            )
        return cls(tuple(entries))

    async def detect(
        self, text: str, *, context: DetectionContext | None = None
    ) -> list[Finding]:
        findings: list[Finding] = []
        for entry, pattern in self._patterns:
            for match in pattern.finditer(text):
                findings.append(
                    Finding(
                        label=entry.label,
                        start=match.start(),
                        end=match.end(),
                        evidences=(
                            Evidence(
                                detector=self.name,
                                detector_version=self.version,
                                score=1.0,
                                attributes={
                                    "match": "exact_dictionary",
                                    **(
                                        {"provenance": entry.provenance} if entry.provenance else {}
                                    ),
                                },
                            ),
                        ),
                    )
                )
        return findings
