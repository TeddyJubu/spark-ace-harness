"""Packaged extraction prompt shared with the fine-tuned model's contract."""

from importlib.resources import files

DEFAULT_SYSTEM_PROMPT = (
    files(__package__).joinpath("entity_extraction.txt").read_text(encoding="utf-8").strip()
)
