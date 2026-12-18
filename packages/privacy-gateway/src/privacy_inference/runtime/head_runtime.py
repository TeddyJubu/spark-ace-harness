"""A small head-only integration interface for precomputed character features.

Input is [N,2052]: 2048 pooled Spark/LoRA hidden dimensions plus the exact four
token-position features in features.py. Raw token vectors alone are insufficient.
This module does not load a base model or tokenizer.
"""
from pathlib import Path
import json
from typing import Any

import torch

from .head import DEFAULT_THRESHOLD, create_head
from ..manifest import load_manifest


class HeadRuntime:
    def __init__(self, weights_dir: str | Path | None = None, *, device: str = "cpu"):
        from safetensors.torch import load_file
        if weights_dir is None:
            raise ValueError("Supply an explicit model package via weights_dir")
        weights = Path(weights_dir)
        manifest = load_manifest(weights)
        self.device = torch.device(device)
        config = json.loads((weights / "head_config.json").read_text("utf-8-sig"))
        self.head = create_head(config).to(device=self.device, dtype=torch.float32)
        self.head.load_state_dict(load_file(str(weights / "entity_head.safetensors"), device="cpu"), strict=True)
        self.head.eval();self.head.requires_grad_(False)
        self.threshold = manifest["threshold"]

    @torch.inference_mode()
    def predict(self, character_features: torch.Tensor, text: str | None = None) -> list[dict[str, Any]]:
        if character_features.ndim != 2 or character_features.shape[1] != 2052:
            raise ValueError("Expected [characters,2052], including the four token-position features")
        if not torch.isfinite(character_features).all().item():
            raise ValueError("Character features must be finite")
        if text is not None and len(text) != character_features.shape[0]:
            raise ValueError("Character feature rows must align with Python Unicode code points in text")
        logits = self.head(character_features.to(device=self.device, dtype=torch.float32))
        result = []
        for start, end, label in self.head.decode(logits, threshold=self.threshold):
            item = dict(start=start, end=end, label=label)
            if text is not None:
                item["text"] = text[start:end]
            result.append(item)
        return result
