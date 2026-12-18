"""Standalone frozen inference; the base model is always supplied by the caller."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from .chunks import DEFAULT_MAX_CHARS, DEFAULT_OVERLAP, iter_chunks
from .coordinates import merge_entities
from .features import patch_private_sdpa, prefix_features, prepare_record
from .head import DEFAULT_THRESHOLD, LABELS, create_head
from .compatibility import load_prompt, validate_base_assets
from ..manifest import load_manifest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class SensitiveEntityModel:
    """Prompt-conditioned direct-span inference with the released paired weights.

    CUDA uses the BF16 backbone with the registered float32 adapter and head,
    as PEFT loads the adapter's trained-precision weights.
    CPU uses a float32 backbone for compatibility and keeps the same explicit
    BF16 feature roundtrip. CPU is slower and can differ numerically from CUDA.
    All model files are local; this class never downloads models or starts a
    service. Construct once and reuse it for multiple input records.
    """

    def __init__(self, base_model: str | Path, *, weights_dir: str | Path | None = None,
                 prompt_path: str | Path | None = None, device: str = "auto",
                 cpu_threads: int = 2):
        from peft import PeftModel
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base_path = Path(base_model).expanduser().resolve()
        if not base_path.is_dir():
            raise FileNotFoundError("--base-model must point to a complete local Spark-X2.6-1.7B model directory")
        if weights_dir is None:
            raise ValueError("Supply an explicit model package directory via weights_dir")
        weights = Path(weights_dir)
        manifest = load_manifest(weights)
        prompt_file = Path(prompt_path) if prompt_path is not None else weights / "system_prompt.txt"
        required = [weights / "adapter/adapter_model.safetensors", weights / "adapter/adapter_config.json",
                    weights / "entity_head.safetensors", weights / "head_config.json", prompt_file]
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(f"Required inference file is missing: {path}")
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Supported devices are cpu, cuda, cuda:N, or auto")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if type(cpu_threads) is not int or cpu_threads < 1:
            raise ValueError("cpu_threads must be a positive integer")
        torch.set_num_threads(cpu_threads)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.prompt = load_prompt(prompt_file, manifest["prompt_normalized_sha256"])
        self.base_asset_sha256 = validate_base_assets(base_path, manifest=manifest)
        self.threshold = manifest["threshold"]
        config = json.loads((weights / "head_config.json").read_text("utf-8-sig"))
        self.tokenizer = AutoTokenizer.from_pretrained(str(base_path), trust_remote_code=True,
                                                       local_files_only=True, use_fast=True)
        if not self.tokenizer.is_fast:
            raise ValueError("A fast native tokenizer with offset_mapping is required")
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        started = time.perf_counter()
        base = AutoModelForCausalLM.from_pretrained(str(base_path), trust_remote_code=True,
                   local_files_only=True, torch_dtype=dtype, attn_implementation="eager",
                   device_map={"": str(self.device)})
        if getattr(base.config, "hidden_size", None) != 2048:
            raise ValueError("The released head requires the 2048-dimensional Spark-X2.6-1.7B backbone")
        base.config.use_cache = False
        self.model = PeftModel.from_pretrained(base, str(weights / "adapter"), is_trainable=False,
                                               local_files_only=True, device_map={"": str(self.device)})
        patch_private_sdpa(self.model)
        self.model.eval();self.model.requires_grad_(False)
        self.head = create_head(config).to(device=self.device, dtype=torch.float32)
        self.head.load_state_dict(load_file(str(weights / "entity_head.safetensors"), device="cpu"), strict=True)
        self.head.eval();self.head.requires_grad_(False)
        self.load_seconds = time.perf_counter() - started
        self.base_dtype = str(dtype).removeprefix("torch.")

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict_chunk(self, text: str) -> list[dict[str, Any]]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text:
            return []
        if len(text) > DEFAULT_MAX_CHARS:
            raise ValueError("predict_chunk accepts at most 2000 characters; use predict for longer documents")
        record = prepare_record(self.tokenizer, self.prompt, text)
        phi = prefix_features(self.model, record, self.device)
        logits = self.head(phi)
        result = [dict(start=start, end=end, label=label, text=text[start:end])
                  for start, end, label in self.head.decode(logits, threshold=self.threshold)]
        return result

    def predict(self, text: str, *, record_id: str | None = None) -> dict[str, Any]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if record_id is not None and not isinstance(record_id, str):
            raise TypeError("record_id must be a string or None")
        self._sync();started = time.perf_counter()
        chunks = iter_chunks(text, DEFAULT_MAX_CHARS, DEFAULT_OVERLAP) if text else []
        outputs = [(offset, self.predict_chunk(chunk)) for offset, chunk in chunks]
        entities = merge_entities(text, outputs)
        self._sync()
        return dict(id=record_id, status="ok", entities=entities, input_characters=len(text),
                    chunks=len(chunks), threshold=self.threshold, device=str(self.device),
                    base_dtype=self.base_dtype, elapsed_seconds=time.perf_counter()-started,
                    offset_unit="Unicode code points; start inclusive, end exclusive")

    def close(self) -> None:
        """Release this instance's model references; no process is left running."""
        self.model = None
        self.head = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def __enter__(self) -> "SensitiveEntityModel":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class PrivacyRecognizer(SensitiveEntityModel):
    """Convenience API returning only the original-offset entity list."""

    def predict(self, text: str) -> list[dict[str, Any]]:
        return super().predict(text)["entities"]

    def predict_detailed(self, text: str, *, record_id: str | None = None) -> dict[str, Any]:
        return super().predict(text, record_id=record_id)


Recognizer = PrivacyRecognizer
