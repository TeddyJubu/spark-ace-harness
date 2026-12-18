"""Validate the model-package Prompt and user-supplied external base."""
from pathlib import Path
import hashlib
from ..manifest import validate_base

EXPECTED_PROMPT_SHA256 = "49c5efa6df278289d9f8f4b63a6ee37889853f09e17715ad9b1e7f4e5bd89db0"


def load_prompt(path, expected_sha256=EXPECTED_PROMPT_SHA256):
    prompt = Path(path).read_text("utf-8-sig").strip()
    if hashlib.sha256(prompt.encode()).hexdigest() != expected_sha256:
        raise ValueError("The Prompt differs from the paired model manifest")
    return prompt


def validate_base_assets(base_path, *, manifest):
    return validate_base(base_path, manifest)
