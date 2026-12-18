from __future__ import annotations

from pathlib import Path

import pytest

from privacy_gateway.detectors.dictionary import DictionaryDetector


def test_public_dictionary_entry_requires_provenance(tmp_path: Path) -> None:
    path = tmp_path / "dictionary.yaml"
    path.write_text(
        '- term: "公开标准"\n  label: public_information\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="require provenance"):
        DictionaryDetector.from_yaml(path)


@pytest.mark.asyncio
async def test_dictionary_matches_case_insensitively_with_original_offsets(
    tmp_path: Path,
) -> None:
    path = tmp_path / "dictionary.yaml"
    path.write_text(
        '- term: "Project Aurora"\n  label: project_code\n  case_sensitive: false\n',
        encoding="utf-8",
    )
    detector = DictionaryDetector.from_yaml(path)
    text = "内部代号是 PROJECT AURORA。"
    findings = await detector.detect(text)
    assert len(findings) == 1
    assert text[findings[0].start : findings[0].end] == "PROJECT AURORA"
