"""Standalone copy of the gateway's semantic 2000/200 window splitter."""
from __future__ import annotations

DEFAULT_MAX_CHARS = 2000
DEFAULT_OVERLAP = 200


def iter_chunks(text: str, max_chars: int = DEFAULT_MAX_CHARS,
                overlap: int = DEFAULT_OVERLAP) -> list[tuple[int, str]]:
    """Return original Unicode-character offsets and literal overlapping chunks."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    if type(overlap) is not int or overlap < 0:
        raise ValueError("overlap must be a nonnegative integer")
    if len(text) <= max_chars:
        return [(0, text)]
    overlap = min(overlap, max_chars // 4)
    chunks: list[tuple[int, str]] = []
    start = 0
    separators = ("\n", "。", "！", "？", ". ", "! ", "? ", "; ")
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            floor = start + max_chars // 2
            candidates = [text.rfind(separator, floor, end) for separator in separators]
            split = max(candidates)
            if split >= floor:
                end = split + 1
        chunks.append((start, text[start:end]))
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks
