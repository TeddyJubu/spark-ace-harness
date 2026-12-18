"""Native Prompt+text mapping and the trained 2048+4 character features."""
from __future__ import annotations

import inspect
from typing import Any

import torch

from .coordinates import MAX_PREFIX_TOKENS, character_record


def prepare_record(tokenizer: Any, prompt: str, text: str) -> dict[str, Any]:
    """Map the literal user body to native token offsets without searching it.

    A unique inert marker locates the user-content insertion in the native chat
    template. The marker is used only to inspect template text and never enters
    the actual model input. Repeated text, newlines and template-like literals
    therefore cannot redirect the target range to an earlier occurrence.
    """
    if not isinstance(text, str) or not text:
        raise ValueError("prepare_record requires nonempty text")
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": text}]
    options = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
    rendered = tokenizer.apply_chat_template(messages, **options)
    marker = "__TARGET_INSERTION_98bfa89d__"
    while marker in prompt or marker in text:
        marker += "X"
    empty = tokenizer.apply_chat_template([
        {"role": "system", "content": prompt}, {"role": "user", "content": ""}], **options)
    marked = tokenizer.apply_chat_template([
        {"role": "system", "content": prompt}, {"role": "user", "content": marker}], **options)
    if marked.count(marker) != 1:
        raise ValueError("Native template did not preserve the user-content marker")
    begin = marked.index(marker)
    if marked != empty[:begin] + marker + empty[begin:]:
        raise ValueError("Unsupported native template user insertion")
    if rendered != empty[:begin] + text + empty[begin:]:
        raise ValueError("Native chat template changed the literal input text")
    tokens = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    prefix = list(tokenizer.apply_chat_template(messages, tokenize=True,
                   add_generation_prompt=True, enable_thinking=False))
    if tokens["input_ids"] != prefix:
        raise ValueError("Native template IDs differ from rendered-text token IDs")
    return character_record(prefix, tokens["offset_mapping"], begin, len(text))


def pool_characters(hidden: torch.Tensor, record: dict[str, Any]) -> torch.Tensor:
    """Original FP32 mean + four positions, then BF16 -> FP32 roundtrip."""
    if hidden.ndim == 3:
        hidden = hidden[0]
    if hidden.ndim != 2 or hidden.shape[-1] != 2048:
        raise ValueError("This head requires 2048-dimensional Spark token features")
    device = hidden.device
    ti = torch.tensor(record["token_index"], device=device)
    ci = torch.tensor(record["char_index"], device=device)
    denominator = torch.tensor(record["hits"], device=device, dtype=torch.float32)[:, None]
    values = torch.zeros(record["n"], hidden.shape[-1], device=device, dtype=torch.float32)
    values = values.index_add(0, ci, hidden[ti].float()) / denominator
    positions = torch.zeros(record["n"], 4, device=device, dtype=torch.float32)
    positions = positions.index_add(0, ci, torch.tensor(record["relative"], device=device,
                                    dtype=torch.float32)) / denominator
    return torch.cat((values, positions), -1).to(torch.bfloat16).to(torch.float32)


def patch_private_sdpa(model: Any) -> None:
    """Preserve Spark's supplied causal/sliding masks, matching trained runtime."""
    import torch.nn.functional as F
    module = inspect.getmodule(type(model.get_base_model().model.layers[0].self_attn))
    if module is None or not hasattr(module, "repeat_kv") or not hasattr(module, "eager_attention_forward"):
        raise ValueError("Unsupported Spark attention implementation")

    def kernel(attn, query, key, value, attention_mask=None, scaling=None, dropout=0., **kwargs):
        key = module.repeat_kv(key, attn.num_key_value_groups)
        value = module.repeat_kv(value, attn.num_key_value_groups)
        return F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask,
                   dropout_p=dropout, is_causal=False, scale=scaling), None

    module.eager_attention_forward = kernel


def prefix_features(model: Any, record: dict[str, Any], device: torch.device | str) -> torch.Tensor:
    ids = torch.tensor([record["input_ids"]], device=device)
    hidden = model.get_base_model().model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                           use_cache=False).last_hidden_state
    return pool_characters(hidden, record)
