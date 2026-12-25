#!/usr/bin/env python3
"""Structured FFN + optional SWA-layer pruning for XHToken/Spark-X2.6-1.7B.

Verified spark2_5 compatibility (upstream XHToken/Spark-X2.6-1.7B & XHToken/llama.cpp):
- FFN width (intermediate_size / feed_forward_length):
  * Must be uniform across all layers (src/models/spark2-5.cpp allocates {n_embd, n_ff} / {n_ff, n_embd}).
  * Must be a multiple of 256 (QK_K = 256) so llama-quantize Q4_K_M quantizes ffn_down with 0 fallbacks.
- SWA/Global layer pattern (num_hidden_layers + layer_types -> sliding_window_pattern):
  * Both modeling_spark.py and XHToken/llama.cpp (conversion/spark2_5.py, src/models/spark2-5.cpp,
    src/llama-kv-cache-iswa.cpp) consume an arbitrary per-layer boolean sliding_window_pattern array.
  * Selected SWA-512 layers can be dropped while preserving all 7 full_attention global layers,
    layer 0 (input projection stability), and at least 1 SWA layer (non-empty ISWA kv_swa cache).
- Vocabulary (131,072 tied embeddings):
  * Kept intact: convert_hf_to_gguf.py identifies tokenizer.ggml.pre via a SHA-256 hash of encoding
    a fixed multilingual probe string (Khmer/Cyrillic/Emoji/CJK/EN). Pruning vocab breaks that hash
    and BPE merge DAG without patching llama.cpp.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

Q4_K_ALIGNMENT = 256
BASE_Q4_K_M_BYTES = 1_107_458_944
DEFAULT_TARGET_INTERMEDIATE_SIZE = 4608  # 18 * 256 (-30.8% FFN width from 6656)
DEFAULT_DROP_SWA_LAYERS = 0

SPARK_GENERATION_HEAD = "            {{- '</think>' }}\n        {%- endif %}\n"
SPARK_ASSISTANT_START = "        {{- '<｜start▁of▁sentence｜><|Bot|>'}}\n"
SPARK_GENERATION_TAIL = '        {{- \'<｜end▁of▁sentence｜>\' }}\n    {%- elif message.role == "tool" %}'

OLD_BNB_CAST = "hidden_states = hidden_states.to(self.mlp.gate_proj.weight.dtype)"
NEW_BNB_CAST = (
    "hidden_states = hidden_states.to(self.mlp.gate_proj.weight.dtype) "
    "if self.mlp.gate_proj.weight.dtype not in (torch.uint8, torch.int8) "
    "else hidden_states.to(torch.bfloat16)"
)

CHECKPOINT_AUX_FILES = (
    "configuration_spark.py",
    "modeling_spark.py",
    "chat_template.jinja",
    "generation_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)


@dataclass(frozen=True)
class PruningPlan:
    original_intermediate_size: int
    target_intermediate_size: int
    original_num_layers: int
    target_num_layers: int
    drop_swa_layers: int
    candidate_swa_indices: tuple[int, ...]
    full_attention_indices: tuple[int, ...]
    preserve_first_layer: bool


@dataclass(frozen=True)
class SizeEstimate:
    original_params: int
    pruned_params: int
    param_reduction_pct: float
    estimated_original_q4km_bytes: int
    estimated_pruned_q4km_bytes: int
    passes_size_gate: bool


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cuda_bf16_supported() -> bool:
    """True only for real bf16 hardware (T4's emulation counts as unsupported so we pick fp16)."""
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def single_device_map(device_index: int = 0) -> dict[str, int] | str:
    """Pin an entire model to one CUDA device (or CPU) so tied embed/lm_head never split across GPUs."""
    return {"": int(device_index)} if torch.cuda.is_available() else "cpu"


def assert_synthetic_data_path(data_path: str | Path) -> None:
    """Guard against accidentally calibrating or training on OfficeBench fixtures or gold answers."""
    normalized = str(data_path).lower()
    forbidden = ("officebench", "gold_answer", "gold-answer")
    for token in forbidden:
        if token in normalized:
            raise ValueError(
                f"Refusing to load forbidden data path containing '{token}': {data_path}. "
                "Only synthetic SparkACEHarness trajectories are permitted."
            )


def inject_generation_tags(chat_template: str, *, include_reasoning: bool = False) -> str:
    """Inject Jinja {% generation %} tags into Spark-X2.6 chat template for assistant-only masking.

    With include_reasoning=True the mask starts right after `<|Bot|>` so the assistant's
    reasoning_content and closing `</think>` are trained too (fixes SFT models emitting tool_call
    markup inside the thinking channel without closing it).
    """
    if "{%- generation %}" in chat_template and "{%- endgeneration %}" in chat_template:
        return chat_template
    head = SPARK_ASSISTANT_START if include_reasoning else SPARK_GENERATION_HEAD
    if chat_template.count(head) != 1 or chat_template.count(SPARK_GENERATION_TAIL) != 1:
        raise ValueError(
            "Unexpected Spark chat_template format: "
            f"head_count={chat_template.count(head)}, "
            f"tail_count={chat_template.count(SPARK_GENERATION_TAIL)}"
        )
    return chat_template.replace(
        head,
        head + "        {%- generation %}\n",
    ).replace(
        SPARK_GENERATION_TAIL,
        "        {{- '<｜end▁of▁sentence｜>' }}\n"
        "        {%- endgeneration %}\n"
        '    {%- elif message.role == "tool" %}',
    )


def validate_pruning_plan(
    config: Any,
    target_intermediate_size: int,
    drop_swa_layers: int = 0,
    preserve_first_layer: bool = True,
) -> PruningPlan:
    """Validate FFN 256-alignment and SWA-only layer pruning constraints against Spark2_5 & llama.cpp."""
    orig_ff = int(config.intermediate_size)
    orig_layers = int(config.num_hidden_layers)
    layer_types = list(getattr(config, "layer_types", ["full_attention"] * orig_layers))

    if len(layer_types) != orig_layers:
        raise ValueError(
            f"config.layer_types length ({len(layer_types)}) != num_hidden_layers ({orig_layers})"
        )
    if target_intermediate_size <= 0:
        raise ValueError(f"target_intermediate_size must be positive, got {target_intermediate_size}")
    if target_intermediate_size > orig_ff:
        raise ValueError(
            f"target_intermediate_size ({target_intermediate_size}) exceeds original ({orig_ff})"
        )
    if target_intermediate_size % Q4_K_ALIGNMENT != 0:
        raise ValueError(
            f"target_intermediate_size ({target_intermediate_size}) must be a multiple of "
            f"{Q4_K_ALIGNMENT} for Q4_K_M alignment (ffn_down ne[0] % QK_K == 0)."
        )
    if drop_swa_layers < 0:
        raise ValueError(f"drop_swa_layers must be >= 0, got {drop_swa_layers}")

    full_indices = tuple(i for i, lt in enumerate(layer_types) if lt == "full_attention")
    swa_indices = tuple(i for i, lt in enumerate(layer_types) if lt == "sliding_attention")
    unsupported = [lt for lt in layer_types if lt not in ("sliding_attention", "full_attention")]
    if unsupported:
        raise ValueError(f"Unsupported Spark2_5 layer_types: {unsupported}")

    candidates = tuple(i for i in swa_indices if not (preserve_first_layer and i == 0))
    if drop_swa_layers > 0:
        if len(swa_indices) - drop_swa_layers < 1:
            raise ValueError(
                f"Cannot drop {drop_swa_layers} SWA layers from {len(swa_indices)} total SWA layers: "
                "llama.cpp ISWA cache requires at least 1 sliding_attention layer to remain."
            )
        if drop_swa_layers > len(candidates):
            raise ValueError(
                f"Cannot drop {drop_swa_layers} SWA layers: only {len(candidates)} droppable SWA "
                f"candidates (preserve_first_layer={preserve_first_layer})."
            )

    return PruningPlan(
        original_intermediate_size=orig_ff,
        target_intermediate_size=target_intermediate_size,
        original_num_layers=orig_layers,
        target_num_layers=orig_layers - drop_swa_layers,
        drop_swa_layers=drop_swa_layers,
        candidate_swa_indices=candidates,
        full_attention_indices=full_indices,
        preserve_first_layer=preserve_first_layer,
    )


def estimate_param_and_gguf_bytes(
    config: Any,
    target_intermediate_size: int,
    target_num_layers: int,
) -> SizeEstimate:
    """Estimate exact parameter counts and Q4_K_M GGUF byte size before/after pruning."""
    h = int(config.hidden_size)
    v = int(config.vocab_size)
    n_heads = int(config.num_attention_heads)
    n_kv = int(config.num_key_value_heads)
    head_dim = int(getattr(config, "head_dim", h // n_heads))
    tie = bool(getattr(config, "tie_word_embeddings", True))
    gated = bool(getattr(config, "headwise_attn_output_gate", True))

    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    attn_per_layer = h * (q_dim + 2 * kv_dim) + (h * n_heads if gated else 0) + q_dim * h + 2 * h
    embed_params = v * h * (1 if tie else 2) + h  # + final norm

    def total_params(n_layers: int, ff: int) -> int:
        mlp_per_layer = 3 * h * ff
        return embed_params + n_layers * (attn_per_layer + mlp_per_layer)

    orig_layers = int(config.num_hidden_layers)
    orig_ff = int(config.intermediate_size)
    orig_p = total_params(orig_layers, orig_ff)
    pruned_p = total_params(target_num_layers, target_intermediate_size)

    # Calibrated Q4_K_M byte-rate model for Spark2_5:
    # - token_embd is Q6_K (~0.82 B/param) or Q4_K (~0.5625 B/param); Spark-X2.6-1.7B Q4_K_M = 1,107,458,944 B.
    # - Layer weights (Q4_K / Q6_K mix for ffn_down & attn_output) average ~0.605 bytes/param.
    # - Fixed GGUF header + tokenizer vocab metadata ~8.5 MB.
    header_bytes = 8_500_000
    emb_bpp = 0.82  # Q6_K tied embedding
    layer_bpp = 0.605
    orig_layer_p = orig_p - embed_params
    pruned_layer_p = pruned_p - embed_params
    est_orig = int(header_bytes + embed_params * emb_bpp + orig_layer_p * layer_bpp)
    est_pruned = int(header_bytes + embed_params * emb_bpp + pruned_layer_p * layer_bpp)

    return SizeEstimate(
        original_params=orig_p,
        pruned_params=pruned_p,
        param_reduction_pct=round(100.0 * (1.0 - pruned_p / max(1, orig_p)), 2),
        estimated_original_q4km_bytes=est_orig,
        estimated_pruned_q4km_bytes=est_pruned,
        passes_size_gate=est_pruned < BASE_Q4_K_M_BYTES,
    )


def load_calibration_sequences(
    data_path: str | Path,
    tokenizer: Any,
    max_seq_len: int = 8192,
    max_samples: int = 64,
    assistant_weight: float = 4.0,
) -> list[dict[str, Any]]:
    """Load synthetic SparkACEHarness JSONL trajectories and build weighted calibration tensors."""
    assert_synthetic_data_path(data_path)
    path = Path(data_path)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_samples > 0:
        records = records[:max_samples]

    template = inject_generation_tags(tokenizer.chat_template)
    samples: list[dict[str, Any]] = []
    for rec in records:
        enc = tokenizer.apply_chat_template(
            rec["messages"],
            chat_template=template,
            tools=rec.get("tools"),
            return_assistant_tokens_mask=True,
            tokenize=True,
            return_dict=True,
        )
        ids: list[int] = list(enc["input_ids"])
        mask: list[int] = list(enc["assistant_masks"])
        if len(ids) > max_seq_len:
            # Prefer prefix if assistant tokens remain inside prefix; otherwise keep suffix.
            if sum(mask[:max_seq_len]) > 0:
                ids = ids[:max_seq_len]
                mask = mask[:max_seq_len]
            else:
                ids = ids[-max_seq_len:]
                mask = mask[-max_seq_len:]
        if not ids or sum(mask) <= 0:
            continue
        weights = [assistant_weight if m else 1.0 for m in mask]
        samples.append(
            {
                "id": rec.get("id", f"sample-{len(samples)}"),
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "assistant_mask": torch.tensor([mask], dtype=torch.bool),
                "token_weights": torch.tensor([weights], dtype=torch.float32),
            }
        )
    if not samples:
        raise ValueError(f"No usable calibration sequences encoded from {data_path}")
    return samples


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError("Could not locate decoder layers on model (expected model.model.layers or model.layers)")


def score_ffn_and_layer_importance(
    model: nn.Module,
    samples: Sequence[dict[str, Any]],
    method: str = "wanda",
    compute_layer_bi: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute per-layer FFN neuron importance [L, D_ff] and optional layer Block Influence [L].

    Methods:
    - 'wanda': Weighted RMS activation of (gelu(gate(x)) * up(x)) times down_proj column L2 norm.
      Exact RMS L2 contribution of each intermediate neuron to the residual stream; no backward pass.
    - 'activation': Weighted RMS activation of (gelu(gate(x)) * up(x)); no backward pass.
    - 'taylor': First-order Taylor saliency |a_j * dL/da_j| on assistant-only cross-entropy loss.

    Block Influence (ShortGPT):
    - BI_i = 1 - weighted_mean_t cos_sim(h_in[i, t], h_out[i, t]); lower BI = safer to drop.
    """
    if method not in ("wanda", "activation", "taylor"):
        raise ValueError(f"Unsupported importance method: {method!r}. Use 'wanda', 'activation', or 'taylor'.")

    layers = get_decoder_layers(model)
    num_layers = len(layers)
    intermediate_size = layers[0].mlp.down_proj.in_features
    device = next(model.parameters()).device

    act_sq_sum = torch.zeros((num_layers, intermediate_size), dtype=torch.float64)
    taylor_sum = torch.zeros((num_layers, intermediate_size), dtype=torch.float64)
    total_weight = 0.0
    total_taylor_samples = 0

    bi_cos_sum = torch.zeros((num_layers,), dtype=torch.float64)
    bi_weight_sum = 0.0

    current_weights: list[torch.Tensor] = []
    handles: list[Any] = []

    def make_down_pre_hook(layer_idx: int):
        def pre_hook(_module: nn.Module, args: tuple[torch.Tensor, ...]):
            act = args[0]  # [B, T, D_ff]
            w = current_weights[0].to(device=act.device, dtype=torch.float32)  # [B, T]
            if method in ("wanda", "activation"):
                sq = act.detach().float().pow(2)
                weighted = (sq * w.unsqueeze(-1)).sum(dim=(0, 1)).double().cpu()
                act_sq_sum[layer_idx] += weighted
            elif method == "taylor" and act.requires_grad:
                act_det = act.detach().float()

                def grad_hook(grad: torch.Tensor) -> None:
                    sal = (act_det * grad.detach().float()).abs().sum(dim=(0, 1)).double().cpu()
                    taylor_sum[layer_idx] += sal

                act.register_hook(grad_hook)

        return pre_hook

    def make_layer_bi_hook(layer_idx: int):
        def fwd_hook(_module: nn.Module, args: tuple[torch.Tensor, ...], output: Any):
            h_in = args[0]
            h_out = output[0] if isinstance(output, tuple) else output
            w = current_weights[0].to(device=h_in.device, dtype=torch.float32)
            cos = F.cosine_similarity(h_in.detach().float(), h_out.detach().float(), dim=-1, eps=1e-8)
            bi_cos_sum[layer_idx] += (cos * w).sum().double().cpu().item()

        return fwd_hook

    for idx, layer in enumerate(layers):
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_down_pre_hook(idx)))
        if compute_layer_bi:
            handles.append(layer.register_forward_hook(make_layer_bi_hook(idx)))

    was_training = model.training
    prev_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    model.eval()

    try:
        for sample in samples:
            input_ids = sample["input_ids"].to(device)
            weights = sample.get("token_weights")
            if weights is None:
                weights = torch.ones_like(input_ids, dtype=torch.float32)
            current_weights.clear()
            current_weights.append(weights)
            sample_w = float(weights.sum().double().item())

            if method in ("wanda", "activation"):
                with torch.no_grad():
                    model(input_ids=input_ids, use_cache=False)
                total_weight += sample_w
                if compute_layer_bi:
                    bi_weight_sum += sample_w
            else:
                model.zero_grad(set_to_none=True)
                mask = sample.get("assistant_mask")
                if mask is not None and int(mask.sum().item()) > 0:
                    labels = input_ids.clone()
                    labels[~mask.to(device)] = -100
                else:
                    labels = input_ids.clone()
                out = model(input_ids=input_ids, labels=labels, use_cache=False)
                loss = out.loss
                if loss is None:
                    logits = out.logits[:, :-1, :].float()
                    shift_labels = labels[:, 1:]
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), shift_labels.reshape(-1), ignore_index=-100)
                loss.backward()
                model.zero_grad(set_to_none=True)
                total_taylor_samples += 1
                if compute_layer_bi:
                    bi_weight_sum += sample_w
    finally:
        for h in handles:
            h.remove()
        model.config.use_cache = prev_use_cache
        model.train(was_training)

    if method == "taylor":
        scores = taylor_sum / max(1, total_taylor_samples)
    else:
        rms_act = torch.sqrt(act_sq_sum / max(total_weight, 1e-12))
        if method == "activation":
            scores = rms_act
        else:
            # Wanda-MLP: exact RMS L2 output contribution ||a_j * W_down[:, j]||_2 = RMS(a_j) * ||W_down[:, j]||_2
            down_norms = torch.stack(
                [layer.mlp.down_proj.weight.detach().float().norm(dim=0).double().cpu() for layer in layers],
                dim=0,
            )
            scores = rms_act * down_norms

    if not torch.isfinite(scores).all():
        raise RuntimeError("Non-finite values detected in FFN neuron importance scores")

    bi_scores: torch.Tensor | None = None
    if compute_layer_bi:
        bi_scores = 1.0 - (bi_cos_sum / max(bi_weight_sum, 1e-12))
        if not torch.isfinite(bi_scores).all():
            raise RuntimeError("Non-finite values detected in layer Block Influence scores")

    return scores, bi_scores


def select_ffn_keep_indices(scores: torch.Tensor, target_intermediate_size: int) -> list[torch.Tensor]:
    """Select top-k neuron indices per layer, returned in ascending index order."""
    if scores.ndim != 2:
        raise ValueError(f"Expected 2D scores [num_layers, intermediate_size], got shape {tuple(scores.shape)}")
    if target_intermediate_size % Q4_K_ALIGNMENT != 0:
        raise ValueError(f"target_intermediate_size ({target_intermediate_size}) must be a multiple of {Q4_K_ALIGNMENT}")
    keep_per_layer: list[torch.Tensor] = []
    for layer_idx in range(scores.shape[0]):
        topk = torch.topk(scores[layer_idx], k=target_intermediate_size, largest=True, sorted=False).indices
        keep_per_layer.append(torch.sort(topk).values.to(dtype=torch.long))
    return keep_per_layer


def prune_mlp_module(mlp: nn.Module, keep_indices: torch.Tensor) -> None:
    """Structurally prune gate_proj, up_proj, and down_proj of a Spark2_5MLP in place."""
    idx = keep_indices.to(device=mlp.gate_proj.weight.device, dtype=torch.long)
    new_ff = int(idx.numel())
    if new_ff % Q4_K_ALIGNMENT != 0:
        raise ValueError(f"Pruned FFN width {new_ff} is not a multiple of {Q4_K_ALIGNMENT}")

    for proj_name in ("gate_proj", "up_proj"):
        proj: nn.Linear = getattr(mlp, proj_name)
        proj.weight = nn.Parameter(proj.weight.data.index_select(0, idx).contiguous())
        if proj.bias is not None:
            proj.bias = nn.Parameter(proj.bias.data.index_select(0, idx).contiguous())
        proj.out_features = new_ff

    down: nn.Linear = mlp.down_proj
    down.weight = nn.Parameter(down.weight.data.index_select(1, idx).contiguous())
    down.in_features = new_ff

    if hasattr(mlp, "intermediate_size"):
        mlp.intermediate_size = new_ff


def apply_ffn_pruning(model: nn.Module, keep_per_layer: Sequence[torch.Tensor]) -> int:
    """Apply uniform structured FFN neuron pruning across all decoder layers and update config."""
    layers = get_decoder_layers(model)
    if len(keep_per_layer) != len(layers):
        raise ValueError(f"keep_per_layer length ({len(keep_per_layer)}) != num_layers ({len(layers)})")
    target_ff = int(keep_per_layer[0].numel())
    if any(int(k.numel()) != target_ff for k in keep_per_layer):
        raise ValueError("All layers must share a uniform pruned intermediate_size for Spark2_5 GGUF compatibility")
    if target_ff % Q4_K_ALIGNMENT != 0:
        raise ValueError(f"target_intermediate_size ({target_ff}) must be a multiple of {Q4_K_ALIGNMENT}")

    for layer, keep_idx in zip(layers, keep_per_layer):
        prune_mlp_module(layer.mlp, keep_idx)

    model.config.intermediate_size = target_ff
    return target_ff


def select_swa_layers_to_drop(plan: PruningPlan, bi_scores: torch.Tensor) -> list[int]:
    """Select the lowest Block Influence candidate SWA layers to drop (never full_attention)."""
    if plan.drop_swa_layers == 0:
        return []
    ranked = sorted(plan.candidate_swa_indices, key=lambda idx: (float(bi_scores[idx].item()), idx))
    drop = sorted(ranked[: plan.drop_swa_layers])
    full_set = set(plan.full_attention_indices)
    if any(i in full_set for i in drop):
        raise AssertionError(f"Attempted to drop a full_attention layer: {drop}")
    return drop


def apply_swa_layer_pruning(model: nn.Module, drop_indices: Sequence[int]) -> list[int]:
    """Remove selected SWA layers, re-index layer_idx contiguously, and update config.layer_types."""
    if not drop_indices:
        return list(range(len(get_decoder_layers(model))))

    layers = get_decoder_layers(model)
    orig_count = len(layers)
    layer_types = list(model.config.layer_types)
    drop_set = set(int(i) for i in drop_indices)

    for idx in drop_set:
        if idx < 0 or idx >= orig_count:
            raise ValueError(f"Drop layer index {idx} out of range [0, {orig_count})")
        if layer_types[idx] != "sliding_attention":
            raise ValueError(f"Refusing to drop non-SWA layer {idx} (type={layer_types[idx]!r})")

    kept_indices = [i for i in range(orig_count) if i not in drop_set]
    new_layers = nn.ModuleList([layers[i] for i in kept_indices])
    new_layer_types = [layer_types[i] for i in kept_indices]

    for new_idx, layer in enumerate(new_layers):
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = new_idx
        if hasattr(layer, "layer_type"):
            layer.layer_type = new_layer_types[new_idx]

    if hasattr(model, "model") and hasattr(model.model, "layers"):
        model.model.layers = new_layers
        if hasattr(model.model, "has_sliding_layers"):
            model.model.has_sliding_layers = "sliding_attention" in new_layer_types
    else:
        model.layers = new_layers
        if hasattr(model, "has_sliding_layers"):
            model.has_sliding_layers = "sliding_attention" in new_layer_types

    model.config.layer_types = new_layer_types
    model.config.num_hidden_layers = len(new_layers)
    return kept_indices


def patch_modeling_spark_for_bnb(modeling_path: str | Path) -> bool:
    """Idempotently patch modeling_spark.py so 4-bit bitsandbytes uint8 storage does not break casts."""
    path = Path(modeling_path)
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8")
    if NEW_BNB_CAST in text:
        return False
    if OLD_BNB_CAST not in text:
        return False
    path.write_text(text.replace(OLD_BNB_CAST, NEW_BNB_CAST), encoding="utf-8")
    return True


def verify_pruned_model_forward(model: nn.Module, seq_len: int = 16) -> dict[str, Any]:
    """Run a deterministic CPU/GPU smoke forward pass checking shape and zero NaNs/Infs."""
    device = next(model.parameters()).device
    vocab_size = int(model.config.vocab_size)
    input_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0) % vocab_size
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    model.eval()
    try:
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
            logits = out.logits if hasattr(out, "logits") else out
    finally:
        model.config.use_cache = prev_cache

    expected_shape = (1, seq_len, vocab_size)
    if tuple(logits.shape) != expected_shape:
        raise RuntimeError(f"Unexpected logits shape {tuple(logits.shape)}, expected {expected_shape}")
    if not torch.isfinite(logits).all():
        raise RuntimeError("NaN or Inf detected in pruned model forward-pass logits")

    return {
        "logits_shape": list(logits.shape),
        "logits_min": float(logits.min().item()),
        "logits_max": float(logits.max().item()),
        "finite": True,
    }


def save_pruned_checkpoint(
    model: nn.Module,
    tokenizer: Any | None,
    src_dir: str | Path | None,
    dst_dir: str | Path,
    pruning_report: dict[str, Any],
) -> Path:
    """Save pruned HF checkpoint, copy Spark custom files, patch modeling_spark.py, and validate config."""
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    # Ensure config invariants hold before writing.
    if int(model.config.intermediate_size) % Q4_K_ALIGNMENT != 0:
        raise ValueError(
            f"Refusing to save checkpoint with unaligned intermediate_size={model.config.intermediate_size}"
        )
    if len(model.config.layer_types) != int(model.config.num_hidden_layers):
        raise ValueError("Refusing to save checkpoint with mismatched layer_types/num_hidden_layers")

    if hasattr(model, "save_pretrained"):
        model.save_pretrained(dst, safe_serialization=True)
    else:
        from safetensors.torch import save_file

        state = {}
        tie = bool(getattr(model.config, "tie_word_embeddings", True))
        for k, v in model.state_dict().items():
            if tie and k == "lm_head.weight":
                continue
            state[k] = v.detach().cpu().contiguous()
        save_file(state, str(dst / "model.safetensors"))
        cfg_dict = model.config.to_dict() if hasattr(model.config, "to_dict") else dict(vars(model.config))
        (dst / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(dst)

    if src_dir is not None:
        src = Path(src_dir)
        for fname in CHECKPOINT_AUX_FILES:
            src_file = src / fname
            dst_file = dst / fname
            if src_file.is_file() and (not dst_file.exists() or fname.endswith(".py") or fname.endswith(".jinja")):
                shutil.copy2(src_file, dst_file)

        # Preserve auto_map & spark2_5 metadata if PretrainedConfig serialization omitted anything.
        src_cfg_path = src / "config.json"
        dst_cfg_path = dst / "config.json"
        if src_cfg_path.is_file() and dst_cfg_path.is_file():
            src_cfg = json.loads(src_cfg_path.read_text(encoding="utf-8"))
            dst_cfg = json.loads(dst_cfg_path.read_text(encoding="utf-8"))
            if "auto_map" in src_cfg and "auto_map" not in dst_cfg:
                dst_cfg["auto_map"] = src_cfg["auto_map"]
            if "architectures" in src_cfg and not dst_cfg.get("architectures"):
                dst_cfg["architectures"] = src_cfg["architectures"]
            dst_cfg["intermediate_size"] = int(model.config.intermediate_size)
            dst_cfg["num_hidden_layers"] = int(model.config.num_hidden_layers)
            dst_cfg["layer_types"] = list(model.config.layer_types)
            dst_cfg_path.write_text(json.dumps(dst_cfg, indent=2) + "\n", encoding="utf-8")

    patched = patch_modeling_spark_for_bnb(dst / "modeling_spark.py")
    report = dict(pruning_report)
    report["modeling_spark_bnb_patched"] = patched
    (dst / "pruning_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return dst


def run_pruning_pipeline(
    base_model_dir: str | Path,
    calibration_data: str | Path,
    output_dir: str | Path,
    target_intermediate_size: int = DEFAULT_TARGET_INTERMEDIATE_SIZE,
    drop_swa_layers: int = DEFAULT_DROP_SWA_LAYERS,
    method: str = "wanda",
    max_seq_len: int = 8192,
    max_samples: int = 64,
    assistant_weight: float = 4.0,
    preserve_first_layer: bool = True,
    dtype: str = "auto",
) -> dict[str, Any]:
    """End-to-end calibration, structured pruning, verification, and HF checkpoint save."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert_synthetic_data_path(calibration_data)
    if dtype == "auto":
        if torch.cuda.is_available():
            dtype = "bfloat16" if cuda_bf16_supported() else "float16"
        else:
            dtype = "float32"
    torch_dtype = getattr(torch, dtype)
    log(f"Loading tokenizer & base model from {base_model_dir} (dtype={dtype})")
    tokenizer = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True)
    device_map = single_device_map()
    model = AutoModelForCausalLM.from_pretrained(
        base_model_dir,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )

    plan = validate_pruning_plan(
        model.config,
        target_intermediate_size=target_intermediate_size,
        drop_swa_layers=drop_swa_layers,
        preserve_first_layer=preserve_first_layer,
    )
    estimate = estimate_param_and_gguf_bytes(
        model.config,
        target_intermediate_size=plan.target_intermediate_size,
        target_num_layers=plan.target_num_layers,
    )
    log(
        f"Plan: FFN {plan.original_intermediate_size} -> {plan.target_intermediate_size} "
        f"({plan.target_intermediate_size // Q4_K_ALIGNMENT}x256), "
        f"layers {plan.original_num_layers} -> {plan.target_num_layers} (drop_swa={plan.drop_swa_layers}), "
        f"params {estimate.original_params / 1e6:.1f}M -> {estimate.pruned_params / 1e6:.1f}M "
        f"(-{estimate.param_reduction_pct}%), est Q4_K_M ~{estimate.estimated_pruned_q4km_bytes / 1e6:.1f} MB"
    )

    log(f"Encoding up to {max_samples} synthetic trajectories from {calibration_data}")
    samples = load_calibration_sequences(
        calibration_data,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        max_samples=max_samples,
        assistant_weight=assistant_weight,
    )
    log(f"Calibrating importance (method={method}, samples={len(samples)}, compute_bi={drop_swa_layers > 0})")
    t0 = time.monotonic()
    ffn_scores, bi_scores = score_ffn_and_layer_importance(
        model,
        samples=samples,
        method=method,
        compute_layer_bi=True,
    )
    cal_sec = round(time.monotonic() - t0, 2)
    log(f"Calibration finished in {cal_sec}s")

    keep_per_layer = select_ffn_keep_indices(ffn_scores, plan.target_intermediate_size)
    apply_ffn_pruning(model, keep_per_layer)

    dropped_layers: list[int] = []
    if plan.drop_swa_layers > 0:
        assert bi_scores is not None
        dropped_layers = select_swa_layers_to_drop(plan, bi_scores)
        log(f"Dropping {len(dropped_layers)} lowest-BI SWA layers: {dropped_layers}")
        apply_swa_layer_pruning(model, dropped_layers)

    smoke = verify_pruned_model_forward(model, seq_len=32)
    log(f"Forward smoke test passed: {smoke}")

    report = {
        "base_model_dir": str(base_model_dir),
        "calibration_data": str(calibration_data),
        "method": method,
        "calibration_samples": len(samples),
        "calibration_seconds": cal_sec,
        "assistant_weight": assistant_weight,
        "plan": asdict(plan),
        "size_estimate": asdict(estimate),
        "dropped_swa_layer_indices": dropped_layers,
        "final_layer_types": list(model.config.layer_types),
        "layer_block_influence": [round(float(x), 6) for x in bi_scores.tolist()] if bi_scores is not None else [],
        "ffn_score_summary": {
            "min": float(ffn_scores.min().item()),
            "median": float(ffn_scores.median().item()),
            "max": float(ffn_scores.max().item()),
        },
        "smoke_check": smoke,
    }
    save_pruned_checkpoint(model, tokenizer, src_dir=base_model_dir, dst_dir=output_dir, pruning_report=report)
    log(f"Saved pruned checkpoint to {output_dir}")
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Structured FFN & optional SWA-layer pruning for Spark-X2.6-1.7B")
    p.add_argument("--base-model", required=True, help="Path to base HF Spark-X2.6-1.7B directory")
    p.add_argument(
        "--calibration-data",
        default="/var/tmp/spark-rl-iteration1/pilot/expert/train_sft.jsonl",
        help="Path to synthetic SparkACEHarness JSONL calibration trajectories",
    )
    p.add_argument("--output-dir", required=True, help="Destination directory for pruned HF checkpoint")
    p.add_argument(
        "--target-intermediate-size",
        type=int,
        default=DEFAULT_TARGET_INTERMEDIATE_SIZE,
        help="Pruned FFN intermediate_size (must be a multiple of 256 for Q4_K_M alignment; default 4608)",
    )
    p.add_argument(
        "--drop-swa-layers",
        type=int,
        default=DEFAULT_DROP_SWA_LAYERS,
        help="Number of lowest-BI SWA-512 layers to drop (preserving all 7 full_attention layers; default 0)",
    )
    p.add_argument(
        "--method",
        choices=("wanda", "activation", "taylor"),
        default="wanda",
        help="FFN neuron importance calibration method (default: wanda)",
    )
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--max-samples", type=int, default=64)
    p.add_argument("--assistant-weight", type=float, default=4.0)
    p.add_argument("--allow-drop-first-layer", action="store_true")
    p.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_pruning_pipeline(
        base_model_dir=args.base_model,
        calibration_data=args.calibration_data,
        output_dir=args.output_dir,
        target_intermediate_size=args.target_intermediate_size,
        drop_swa_layers=args.drop_swa_layers,
        method=args.method,
        max_seq_len=args.max_seq_len,
        max_samples=args.max_samples,
        assistant_weight=args.assistant_weight,
        preserve_first_layer=not args.allow_drop_first_layer,
        dtype=args.dtype,
    )


if __name__ == "__main__":
    main()
