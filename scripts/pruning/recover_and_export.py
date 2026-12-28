#!/usr/bin/env python3
"""Recovery LoRA/QLoRA fine-tuning, GGUF Q4_K_M export, val-NLL eval, and fast llama-server benchmark.

Designed to run on Modal L4 (via modal_prune.py) or any standalone CUDA host, reusing cached
base_hf and XHToken/llama.cpp directories. Strictly operates on synthetic SparkACEHarness
trajectories (train_sft.jsonl / val_sft.jsonl) and enforces the < 1,107,458,944 byte GGUF size gate.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

try:
    from scripts.pruning.distill_data import (
        build_held_out_general_probes,
        build_non_overlapping_split,
        check_cot_hygiene_output,
        check_python_sanity_output,
    )
    from scripts.pruning.prune_spark import (
        BASE_Q4_K_M_BYTES,
        CHECKPOINT_AUX_FILES,
        Q4_K_ALIGNMENT,
        assert_synthetic_data_path,
        cuda_bf16_supported,
        inject_generation_tags,
        log,
        patch_modeling_spark_for_bnb,
        single_device_map,
        verify_pruned_model_forward,
    )
except ImportError:
    from distill_data import (  # type: ignore[no-redef]
        build_held_out_general_probes,
        build_non_overlapping_split,
        check_cot_hygiene_output,
        check_python_sanity_output,
    )
    from prune_spark import (  # type: ignore[no-redef]
        BASE_Q4_K_M_BYTES,
        CHECKPOINT_AUX_FILES,
        Q4_K_ALIGNMENT,
        assert_synthetic_data_path,
        cuda_bf16_supported,
        inject_generation_tags,
        log,
        patch_modeling_spark_for_bnb,
        single_device_map,
        verify_pruned_model_forward,
    )


class RecoveryGuardError(RuntimeError):
    """Raised when recovery produces no checkpoint passing acceptance guards (prevents exporting bad weights)."""

    def __init__(self, message: str, *, meta: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.meta: dict[str, Any] = meta or {}


def select_compute_dtype() -> torch.dtype:
    """Pick bf16 on Ampere+, fp16 on T4/V100 (no emulated bf16), fp32 on CPU."""
    if torch.cuda.is_available():
        return torch.bfloat16 if cuda_bf16_supported() else torch.float16
    return torch.float32


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(
    cmd: Sequence[str] | str,
    *,
    cwd: Path | str | None = None,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    shell = isinstance(cmd, str)
    log(f"+ {cmd if shell else ' '.join(str(x) for x in cmd)}")
    proc = subprocess.run(
        cmd,
        shell=shell,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        timeout=timeout,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if proc.stdout:
        print(proc.stdout[-8000:], flush=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {cmd}")
    return proc


def enforce_gguf_size_gate(
    gguf_path: str | Path,
    max_bytes_exclusive: int = BASE_Q4_K_M_BYTES,
) -> dict[str, Any]:
    """Verify exported GGUF exists, is non-empty, and is strictly smaller than the base Q4_K_M gate."""
    p = Path(gguf_path)
    if not p.is_file():
        raise FileNotFoundError(f"GGUF file not found: {p}")
    size = p.stat().st_size
    if size <= 0:
        raise ValueError(f"GGUF file is empty: {p}")
    passes = size < max_bytes_exclusive
    reduction_bytes = max_bytes_exclusive - size
    reduction_pct = round(100.0 * reduction_bytes / max_bytes_exclusive, 2)
    info = {
        "gguf_path": str(p),
        "gguf_bytes": size,
        "gguf_mib": round(size / (1024 * 1024), 2),
        "base_gate_bytes": max_bytes_exclusive,
        "reduction_bytes": reduction_bytes,
        "reduction_pct": reduction_pct,
        "passes_size_gate": passes,
        "sha256": sha256_file(p),
    }
    if not passes:
        raise ValueError(
            f"GGUF size gate FAILED: {size:,} bytes >= {max_bytes_exclusive:,} bytes ({p})"
        )
    return info


def encode_sft_records(
    data_path: str | Path,
    tokenizer: Any,
    max_seq: int = 8192,
) -> list[dict[str, Any]]:
    """Encode synthetic SparkACEHarness JSONL rows with assistant-only token masks."""
    assert_synthetic_data_path(data_path)
    records = [
        json.loads(line)
        for line in Path(data_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    template = inject_generation_tags(tokenizer.chat_template, include_reasoning=True)
    encoded: list[dict[str, Any]] = []
    skipped = 0
    for rec in records:
        enc = tokenizer.apply_chat_template(
            rec["messages"],
            chat_template=template,
            tools=rec.get("tools"),
            return_assistant_tokens_mask=True,
            tokenize=True,
            return_dict=True,
        )
        ids = list(enc["input_ids"])
        mask = list(enc["assistant_masks"])
        if not (0 < sum(mask) < len(ids) <= max_seq):
            skipped += 1
            log(f"skip {rec.get('id', '?')} mask={sum(mask)} len={len(ids)} max_seq={max_seq}")
            continue
        encoded.append(
            {
                "id": rec.get("id", f"row-{len(encoded)}"),
                "input_ids": ids,
                "assistant_mask": mask,
                "labels": [tok_id if m else -100 for tok_id, m in zip(ids, mask)],
            }
        )
    log(f"Encoded {len(encoded)} usable rows from {data_path} (skipped={skipped})")
    return encoded


def compute_assistant_nll(
    model: torch.nn.Module,
    encoded_samples: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact assistant-only token NLL and perplexity on encoded trajectories."""
    device = next(model.parameters()).device
    was_training = model.training
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    model.eval()

    total_nll = 0.0
    total_tok = 0
    per_task: dict[str, dict[str, Any]] = {}

    try:
        with torch.no_grad():
            for sample in encoded_samples:
                ids = sample["input_ids"]
                mask = sample["assistant_mask"]
                x = torch.tensor([ids], dtype=torch.long, device=device)
                out = model(input_ids=x, use_cache=False)
                logits = (out.logits if hasattr(out, "logits") else out)[0, :-1].float()
                targets = x[0, 1:]
                m = torch.tensor(mask[1:], dtype=torch.bool, device=device)
                cnt = int(m.sum().item())
                if cnt == 0:
                    continue
                nll = float(F.cross_entropy(logits[m], targets[m], reduction="sum").item())
                per_task[sample["id"]] = {"nll": round(nll / cnt, 6), "tokens": cnt}
                total_nll += nll
                total_tok += cnt
    finally:
        model.config.use_cache = prev_cache
        model.train(was_training)

    if total_tok == 0:
        raise ValueError("No assistant tokens found for NLL evaluation")
    mean_nll = total_nll / total_tok
    return {
        "mean_nll": round(mean_nll, 6),
        "perplexity": round(math.exp(min(mean_nll, 50.0)), 4),
        "assistant_tokens": total_tok,
        "tasks": len(per_task),
        "per_task": per_task,
    }


def chunked_kl_divergence(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    temperature: float = 2.0,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Memory-safe Hinton KL(p_teacher || p_student) * T^2 computed in sequence chunks.

    Expects logits of shape [B, T, V] (already shifted or unshifted consistently).
    Chunking avoids allocating multi-GB FP32 softmax tensors for 131K vocabularies on 24 GB L4.
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"Student/teacher logits shape mismatch: {tuple(student_logits.shape)} vs {tuple(teacher_logits.shape)}"
        )
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    bsz, seq_len, vocab = student_logits.shape
    flat_s = student_logits.reshape(bsz * seq_len, vocab)
    flat_t = teacher_logits.detach().reshape(bsz * seq_len, vocab)
    if mask is not None:
        flat_m = mask.reshape(bsz * seq_len).to(device=flat_s.device, dtype=torch.bool)
        if not bool(flat_m.any()):
            return flat_s.sum() * 0.0
        flat_s = flat_s[flat_m]
        flat_t = flat_t[flat_m]

    n_tokens = flat_s.shape[0]
    inv_t = 1.0 / float(temperature)
    scale = float(temperature) * float(temperature)
    kl_total = flat_s.new_zeros((), dtype=torch.float32)

    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        s_chunk = flat_s[start:end].float() * inv_t
        t_chunk = flat_t[start:end].float() * inv_t
        log_p_s = F.log_softmax(s_chunk, dim=-1)
        p_t = F.softmax(t_chunk, dim=-1)
        kl_chunk = F.kl_div(log_p_s, p_t, reduction="sum", log_target=False)
        kl_total = kl_total + kl_chunk

    return (kl_total / float(max(1, n_tokens))) * scale


def compute_distill_step_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    temperature: float = 2.0,
    alpha_kl: float = 0.85,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute causal next-token KL distillation loss + optional small assistant-only CE anchor."""
    if student_logits.shape[1] < 2:
        raise ValueError("Sequence length must be >= 2 for next-token distillation")

    s_shift = student_logits[:, :-1, :]
    t_shift = teacher_logits[:, :-1, :]

    kl_loss = chunked_kl_divergence(
        s_shift,
        t_shift,
        mask=None,
        temperature=temperature,
        chunk_size=chunk_size,
    )

    ce_val = 0.0
    if labels is not None and alpha_kl < 1.0:
        y_shift = labels[:, 1:]
        valid = y_shift != -100
        if bool(valid.any()):
            flat_s = s_shift.reshape(-1, s_shift.size(-1))[valid.reshape(-1)].float()
            flat_y = y_shift.reshape(-1)[valid.reshape(-1)]
            ce_loss = F.cross_entropy(flat_s, flat_y, reduction="mean")
            ce_val = float(ce_loss.detach().item())
            total = alpha_kl * kl_loss + (1.0 - alpha_kl) * ce_loss
        else:
            total = kl_loss
    else:
        total = kl_loss

    metrics = {
        "loss": float(total.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "ce_loss": ce_val,
    }
    return total, metrics


# Empirically calibrated on unmodified Spark-X2.6-1.7B base:
# - Old Prompt 0 used 145/160 tokens (only 15 tokens headroom); new explicit prompts use 129 + 54 tokens.
# - Old Prompt 1 ("Write a Python function `load_config(path)`...") did not request a self-contained
#   snippet with imports, causing pruned/KL-recovered checkpoints to emit bare `def load_config(path):`
#   without `import json` and fail 12/12 checkpoints with `missing_valid_json_import` in Attempt 13.
PYTHON_SANITY_MAX_NEW_TOKENS = 256

SANITY_SYSTEM_PROMPT = (
    "You are a concise Python assistant. Reply with valid, self-contained Python code only "
    "(including all required imports)."
)

SANITY_PROMPTS = (
    "Write a short, self-contained Python snippet (including imports) that reads `inputs/metrics.json` "
    "(a list of dicts with `team` and `cost`), sorts by `cost` descending then `team` ascending, "
    "and writes the top 2 items to `output/top.json`.",
    "Write a complete, self-contained Python snippet (including all required imports) defining "
    "`load_config(path)` that reads a JSON object from `path` and returns the parsed dict.",
)


def run_python_json_sanity_probe(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    max_new_tokens: int = PYTHON_SANITY_MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Run deterministic greedy Python/JSON generation probes (2 prompts) to catch broken code."""
    device = next(model.parameters()).device
    was_training = model.training
    prev_cache = getattr(model.config, "use_cache", True)
    model.eval()
    model.config.use_cache = True
    checks: list[dict[str, Any]] = []
    try:
        for user_prompt in SANITY_PROMPTS:
            messages = [
                {"role": "system", "content": SANITY_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            enc = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen_ids = out[0][enc.input_ids.shape[1] :]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            res = check_python_sanity_output(text)
            res["gen_tokens"] = int(len(gen_ids))
            res["max_new_tokens"] = int(max_new_tokens)
            res["truncated"] = bool(len(gen_ids) >= int(max_new_tokens))
            res["raw_output"] = text[:1000]
            checks.append(res)
    finally:
        model.config.use_cache = prev_cache
        model.train(was_training)
    failed = [c for c in checks if not c["passed"]]
    first = failed[0] if failed else checks[0]
    return {
        "passed": len(failed) == 0,
        "reason": first["reason"] if failed else "ok",
        "code": first["code"],
        "raw_output": first["raw_output"],
        "max_new_tokens": int(max_new_tokens),
        "checks": checks,
    }


COT_HYGIENE_SYSTEM_PROMPT = (
    "You are a concise Python assistant. Think briefly before giving a 2-sentence answer."
)

COT_HYGIENE_PROMPT = (
    "Why does `len(cfg.get('overrides'))` raise `TypeError` when `'overrides'` is missing or null, "
    "and what one-line fix prevents it?"
)

# Empirically calibrated on unmodified Spark-X2.6-1.7B base:
# greedy finishes in 437-807 total tokens (365-737 thinking + 62-70 answer),
# sampled (temp=0.6, thinking_effort=low) finishes in 252-578 total tokens (5/5 closed </think>).
# Old 384-token cap on the 3-part essay prompt was unpassable even by unmodified base (2048/2048 unclosed).
COT_PROBE_MAX_NEW_TOKENS = 1024


def run_cot_hygiene_probe(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    min_thinking_chars: int = 120,
    max_new_tokens: int = COT_PROBE_MAX_NEW_TOKENS,
    thinking_effort: str | None = "low",
) -> dict[str, Any]:
    """Run a thinking-enabled greedy probe to verify CoT is not collapsed and </think> closes cleanly."""
    device = next(model.parameters()).device
    was_training = model.training
    prev_cache = getattr(model.config, "use_cache", True)
    model.eval()
    model.config.use_cache = True
    try:
        messages = [
            {"role": "system", "content": COT_HYGIENE_SYSTEM_PROMPT},
            {"role": "user", "content": COT_HYGIENE_PROMPT},
        ]
        tpl_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": True,
        }
        if thinking_effort:
            tpl_kwargs["thinking_effort"] = thinking_effort
        try:
            prompt = tokenizer.apply_chat_template(messages, **tpl_kwargs)
        except TypeError:
            tpl_kwargs.pop("thinking_effort", None)
            prompt = tokenizer.apply_chat_template(messages, **tpl_kwargs)
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out[0][enc.input_ids.shape[1] :]
        text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        for tok_str in ("<｜end▁of▁sentence｜>", "<|endoftext|>", "</s>"):
            text = text.replace(tok_str, "")
        res = check_cot_hygiene_output(text, min_thinking_chars=min_thinking_chars)
        think_toks = len(tokenizer.encode(res["thinking"], add_special_tokens=False)) if res["thinking"] else 0
        ans_toks = len(tokenizer.encode(res["answer"], add_special_tokens=False)) if res["answer"] else 0
        return {
            "passed": res["passed"],
            "reason": res["reason"],
            "thinking_chars": res["thinking_chars"],
            "thinking_tokens": think_toks,
            "answer_chars": res["answer_chars"],
            "answer_tokens": ans_toks,
            "max_new_tokens": int(max_new_tokens),
            "raw_output": text[:1200],
        }
    finally:
        model.config.use_cache = prev_cache
        model.train(was_training)


def _encode_records_list(
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    max_seq: int = 4096,
    *,
    include_reasoning: bool = False,
) -> list[dict[str, Any]]:
    template = inject_generation_tags(tokenizer.chat_template, include_reasoning=include_reasoning)
    encoded: list[dict[str, Any]] = []
    for rec in records:
        enc = tokenizer.apply_chat_template(
            rec["messages"],
            chat_template=template,
            tools=rec.get("tools") or None,
            return_assistant_tokens_mask=True,
            tokenize=True,
            return_dict=True,
        )
        ids = list(enc["input_ids"])
        mask = list(enc["assistant_masks"])
        if len(ids) > max_seq:
            if sum(mask[:max_seq]) > 0:
                ids = ids[:max_seq]
                mask = mask[:max_seq]
            else:
                ids = ids[-max_seq:]
                mask = mask[-max_seq:]
        if not (0 < sum(mask) < len(ids)):
            continue
        encoded.append(
            {
                "id": rec.get("id", f"row-{len(encoded)}"),
                "family": rec.get("family", ""),
                "split": rec.get("split", ""),
                "input_ids": ids,
                "assistant_mask": mask,
                "labels": [tok_id if m else -100 for tok_id, m in zip(ids, mask)],
            }
        )
    return encoded


def _sync_spark_checkpoint_metadata(src_dir: Path, dst_dir: Path) -> None:
    for fname in CHECKPOINT_AUX_FILES:
        src_f = src_dir / fname
        dst_f = dst_dir / fname
        if src_f.is_file() and (not dst_f.exists() or fname.endswith(".py") or fname.endswith(".jinja")):
            shutil.copy2(src_f, dst_f)
    src_cfg_path = src_dir / "config.json"
    dst_cfg_path = dst_dir / "config.json"
    if src_cfg_path.is_file() and dst_cfg_path.is_file():
        src_cfg = json.loads(src_cfg_path.read_text(encoding="utf-8"))
        dst_cfg = json.loads(dst_cfg_path.read_text(encoding="utf-8"))
        if "auto_map" in src_cfg and "auto_map" not in dst_cfg:
            dst_cfg["auto_map"] = src_cfg["auto_map"]
        if "architectures" in src_cfg and not dst_cfg.get("architectures"):
            dst_cfg["architectures"] = src_cfg["architectures"]
        for key in ("intermediate_size", "num_hidden_layers", "layer_types"):
            if key in src_cfg:
                dst_cfg[key] = src_cfg[key]
        dst_cfg_path.write_text(json.dumps(dst_cfg, indent=2) + "\n", encoding="utf-8")
    patch_modeling_spark_for_bnb(dst_dir / "modeling_spark.py")


def recover_kl_distill(
    base_hf_dir: str | Path,
    pruned_dir: str | Path,
    train_data: str | Path,
    val_data: str | Path,
    adapter_dir: str | Path,
    merged_dir: str | Path,
    *,
    epochs: float = 3.0,
    lr: float = 8e-5,
    lora_r: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.05,
    weight_decay: float = 0.05,
    grad_accum: int = 4,
    max_seq: int = 4096,
    temperature: float = 2.0,
    alpha_kl_task: float = 0.85,
    max_general_nll_regression: float = 0.15,
    train_all_families: bool = False,
    chunk_size: int = 256,
    include_reasoning: bool | None = None,
    enable_cot_guard: bool = True,
    min_cot_chars: int = 120,
    cot_max_new_tokens: int = COT_PROBE_MAX_NEW_TOKENS,
    python_sanity_max_new_tokens: int = PYTHON_SANITY_MAX_NEW_TOKENS,
    allow_rejected_export: bool = False,
    max_grad_norm: float = 1.0,
    eval_every: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Recover pruned model via frozen-teacher KL logit distillation with zero-overlap validation.

    Matches the frozen base_hf teacher's full 131K-vocab distribution across diverse EN/ZH/Python/
    JSON/SQL/tool-use sequences + SparkACEHarness trajectories, preventing template memorization
    and rejecting any checkpoint that regresses general NLL or fails Python AST sanity.
    With train_all_families=True all 8 task families are used for training (deployment mode); the
    general probes remain strictly held out and the task-val overlap is reported honestly.
    """
    import random
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    split = build_non_overlapping_split(train_data, val_data, train_all_families=train_all_families)
    leakage_report = split["leakage_report"]
    log(
        ("All-family split (task-val shares templates): " if train_all_families else "Zero-overlap split verified: ")
        + f"train_tasks={len(split['train_task_rows'])}, general_distill={len(split['general_distill_rows'])}, "
        f"val_tasks={len(split['val_task_rows'])}, val_general_probes={len(split['general_val_probes'])}, "
        f"exact_dups={leakage_report['exact_duplicate_count']}, max_sim={leakage_report['max_similarity']}, "
        f"general_probe_strict_passed={leakage_report.get('general_probe_strict_passed', leakage_report['passed'])}"
    )

    pruned_path = Path(pruned_dir)
    base_path = Path(base_hf_dir)
    adapter_path = Path(adapter_dir)
    merged_path = Path(merged_dir)
    adapter_path.mkdir(parents=True, exist_ok=True)
    merged_path.mkdir(parents=True, exist_ok=True)
    patch_modeling_spark_for_bnb(pruned_path / "modeling_spark.py")

    tok = AutoTokenizer.from_pretrained(pruned_path, trust_remote_code=True)
    has_task_reasoning = any(
        bool(m.get("reasoning_content"))
        for r in split["train_task_rows"]
        for m in r.get("messages", [])
        if m.get("role") == "assistant"
    )
    use_reasoning_mask = has_task_reasoning if include_reasoning is None else bool(include_reasoning)
    train_task_enc = _encode_records_list(
        split["train_task_rows"], tok, max_seq=max_seq, include_reasoning=use_reasoning_mask
    )
    general_distill_enc = _encode_records_list(split["general_distill_rows"], tok, max_seq=max_seq)
    val_task_enc = _encode_records_list(
        split["val_task_rows"], tok, max_seq=8192, include_reasoning=use_reasoning_mask
    )
    val_probe_enc = _encode_records_list(split["general_val_probes"], tok, max_seq=4096)

    # Interleave general EN/ZH/Python/JSON sequences with disjoint-family SparkACEHarness trajectories
    rng = random.Random(seed)
    distill_pool: list[tuple[dict[str, Any], float]] = []
    for row in train_task_enc:
        distill_pool.append((row, alpha_kl_task))
    for row in general_distill_enc:
        distill_pool.append((row, 1.0))  # Pure KL on general corpus

    compute_dtype = select_compute_dtype()
    student_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    teacher_device = (
        torch.device("cuda:1")
        if (torch.cuda.is_available() and torch.cuda.device_count() >= 2)
        else student_device
    )

    log(f"Loading frozen teacher from {base_path} ({compute_dtype}) on {teacher_device}")
    teacher = AutoModelForCausalLM.from_pretrained(
        base_path,
        torch_dtype=compute_dtype,
        trust_remote_code=True,
    ).to(teacher_device)
    teacher.eval()
    teacher.config.use_cache = False
    for p in teacher.parameters():
        p.requires_grad_(False)

    base_val_tasks = compute_assistant_nll(teacher, val_task_enc)
    base_val_probes = compute_assistant_nll(teacher, val_probe_enc)
    teacher_sanity = run_python_json_sanity_probe(
        teacher,
        tok,
        max_new_tokens=python_sanity_max_new_tokens,
    )
    teacher_cot = (
        run_cot_hygiene_probe(
            teacher,
            tok,
            min_thinking_chars=min_cot_chars,
            max_new_tokens=cot_max_new_tokens,
        )
        if enable_cot_guard
        else {"passed": True, "reason": "disabled"}
    )
    log(
        f"Teacher baseline: unseen_tasks_nll={base_val_tasks['mean_nll']:.4f}, "
        f"general_probes_nll={base_val_probes['mean_nll']:.4f}, "
        f"py_sanity={teacher_sanity.get('passed')}({teacher_sanity.get('reason')}), "
        f"cot_hygiene={teacher_cot.get('passed')}({teacher_cot.get('reason')}, "
        f"think_toks={teacher_cot.get('thinking_tokens', 0)}/{cot_max_new_tokens})"
    )
    if not teacher_sanity.get("passed"):
        raise RuntimeError(
            "Python sanity probe self-check FAILED on unmodified base teacher: "
            f"reason={teacher_sanity.get('reason')}, max_new_tokens={python_sanity_max_new_tokens}, "
            f"raw_output={str(teacher_sanity.get('raw_output') or '')[:240]!r}. "
            "Fix SANITY_PROMPTS/parser or increase --python-sanity-max-new-tokens."
        )
    if enable_cot_guard and not teacher_cot.get("passed"):
        raise RuntimeError(
            "CoT hygiene probe self-check FAILED on unmodified base teacher: "
            f"reason={teacher_cot.get('reason')}, thinking_tokens={teacher_cot.get('thinking_tokens', 0)}/"
            f"{cot_max_new_tokens}. Increase --cot-max-new-tokens or pass --disable-cot-guard."
        )

    log(f"Loading pruned student from {pruned_path} ({compute_dtype}) + LoRA r={lora_r} on {student_device}")
    student_base = AutoModelForCausalLM.from_pretrained(
        pruned_path,
        torch_dtype=compute_dtype,
        trust_remote_code=True,
    ).to(student_device)
    student_base.config.use_cache = False
    student_base.gradient_checkpointing_enable()
    student_base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_k_v_proj", "out_proj", "gate_proj", "up_proj", "down_proj"],
    )
    student = get_peft_model(student_base, lora_cfg)
    student.enable_input_require_grads()
    # Keep trainable LoRA master weights strictly in FP32 so FP16 AdamW updates never underflow.
    for p in student.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    trainable_params = [p for p in student.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in trainable_params)
    use_grad_scaler = bool(compute_dtype == torch.float16 and student_device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    log(
        f"Trainable KL-distill LoRA params: {trainable:,} "
        f"(compute_dtype={compute_dtype}, grad_scaler={use_grad_scaler}, max_grad_norm={max_grad_norm})"
    )

    num_epochs_int = max(1, int(math.ceil(epochs)))
    total_examples = int(round(len(distill_pool) * epochs))
    total_opt_steps = max(1, math.ceil(total_examples / grad_accum))
    warmup_steps = max(1, int(total_opt_steps * 0.10))

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    history: list[dict[str, Any]] = []
    max_allowed_general_nll = base_val_probes["mean_nll"] + max_general_nll_regression
    adapter_best_any = adapter_path.parent / "adapter_best_combined"
    best_state: dict[str, Any] = {
        "combined_nll": float("inf"),
        "step": 0,
        "unseen_task_nll": float("inf"),
        "general_probe_nll": float("inf"),
        "saved": False,
    }
    best_any_state: dict[str, Any] = {
        "combined_nll": float("inf"),
        "step": 0,
        "unseen_task_nll": float("inf"),
        "general_probe_nll": float("inf"),
        "saved": False,
    }

    def eval_checkpoint(step_num: int, label: str) -> dict[str, Any]:
        task_res = compute_assistant_nll(student, val_task_enc)
        probe_res = compute_assistant_nll(student, val_probe_enc)
        sanity = run_python_json_sanity_probe(
            student,
            tok,
            max_new_tokens=python_sanity_max_new_tokens,
        )
        cot = (
            run_cot_hygiene_probe(
                student,
                tok,
                min_thinking_chars=min_cot_chars,
                max_new_tokens=cot_max_new_tokens,
            )
            if enable_cot_guard
            else {"passed": True, "reason": "disabled", "thinking_chars": 0, "thinking_tokens": 0}
        )
        n_task = max(1, len(val_task_enc))
        n_probe = max(1, len(val_probe_enc))
        combined = round(
            (n_task * task_res["mean_nll"] + n_probe * probe_res["mean_nll"]) / (n_task + n_probe), 6
        )
        general_ok = probe_res["mean_nll"] <= max_allowed_general_nll
        cot_ok = bool(cot["passed"])
        accepted = bool(sanity["passed"] and general_ok and cot_ok)
        sanity_checks_summary = [
            {
                "passed": bool(c.get("passed")),
                "reason": str(c.get("reason") or ""),
                "gen_tokens": int(c.get("gen_tokens", 0)),
                "truncated": bool(c.get("truncated", False)),
                "raw_output": str(c.get("raw_output") or "")[:400],
            }
            for c in (sanity.get("checks") or [])
        ]
        entry = {
            "step": step_num,
            "label": label,
            "unseen_task_nll": task_res["mean_nll"],
            "general_probe_nll": probe_res["mean_nll"],
            "combined_nll": combined,
            "python_sanity_passed": sanity["passed"],
            "python_sanity_reason": sanity["reason"],
            "python_sanity_raw_output": str(sanity.get("raw_output") or "")[:600],
            "python_sanity_checks": sanity_checks_summary,
            "cot_hygiene_passed": cot_ok,
            "cot_hygiene_reason": cot["reason"],
            "cot_thinking_chars": cot.get("thinking_chars", 0),
            "cot_thinking_tokens": cot.get("thinking_tokens", 0),
            "general_nll_within_guard": general_ok,
            "accepted": accepted,
        }
        history.append(entry)
        log(
            f"[eval {label} step={step_num}] unseen_nll={task_res['mean_nll']:.4f} "
            f"general_nll={probe_res['mean_nll']:.4f} (guard<={max_allowed_general_nll:.4f}) "
            f"combined={combined:.4f} py_sanity={sanity['passed']}({sanity['reason']}) "
            f"cot={cot_ok}({cot['reason']}, tok={cot.get('thinking_tokens', 0)})"
        )
        if step_num > 0 and sanity["passed"] and cot_ok and combined < best_any_state["combined_nll"]:
            best_any_state.update(
                combined_nll=combined,
                step=step_num,
                unseen_task_nll=task_res["mean_nll"],
                general_probe_nll=probe_res["mean_nll"],
                saved=True,
            )
            student.save_pretrained(adapter_best_any)
            tok.save_pretrained(adapter_best_any)
            log(f"Saved new best-combined KL-distill adapter at step={step_num} (combined_nll={combined:.4f})")
        if step_num > 0 and accepted and combined < best_state["combined_nll"]:
            best_state.update(
                combined_nll=combined,
                step=step_num,
                unseen_task_nll=task_res["mean_nll"],
                general_probe_nll=probe_res["mean_nll"],
                saved=True,
            )
            student.save_pretrained(adapter_path)
            tok.save_pretrained(adapter_path)
            log(f"Saved new accepted KL-distill adapter at step={step_num} (combined_nll={combined:.4f})")
        return entry

    # Step 0 pre-recovery baseline
    step0 = eval_checkpoint(0, "pre_recovery")

    eval_interval = int(eval_every) if eval_every and eval_every > 0 else max(4, total_opt_steps // 6)
    torch.manual_seed(seed)
    t0 = time.monotonic()
    opt_step = 0
    seen_examples = 0
    accum_count = 0
    running_kl = 0.0
    running_ce = 0.0
    ce_count = 0
    skipped_fp16_steps = 0
    optimizer.zero_grad(set_to_none=True)

    for ep in range(num_epochs_int):
        order = list(distill_pool)
        rng.shuffle(order)
        student.train()
        for row, alpha_kl in order:
            if seen_examples >= total_examples:
                break
            ids = torch.tensor([row["input_ids"]], dtype=torch.long, device=student_device)
            labels = (
                torch.tensor([row["labels"]], dtype=torch.long, device=student_device)
                if alpha_kl < 1.0
                else None
            )
            with torch.no_grad():
                t_in = ids if teacher_device == student_device else ids.to(teacher_device)
                t_logits = teacher(input_ids=t_in, use_cache=False).logits
                if teacher_device != student_device:
                    t_logits = t_logits.to(student_device)
            s_logits = student(input_ids=ids, use_cache=False).logits
            loss, m = compute_distill_step_loss(
                s_logits,
                t_logits,
                labels=labels,
                temperature=temperature,
                alpha_kl=alpha_kl,
                chunk_size=chunk_size,
            )
            del t_logits, s_logits
            scaled_loss = loss / float(grad_accum)
            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            running_kl += m["kl_loss"]
            if alpha_kl < 1.0:
                running_ce += m["ce_loss"]
                ce_count += 1
            seen_examples += 1
            accum_count += 1

            if accum_count >= grad_accum or seen_examples >= total_examples:
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm))
                    prev_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < prev_scale:
                        skipped_fp16_steps += 1
                    else:
                        scheduler.step()
                else:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm))
                    optimizer.step()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 4 == 0 or opt_step == total_opt_steps:
                    ce_part = f" avg_ce={running_ce / ce_count:.4f}" if ce_count > 0 else ""
                    scale_part = f" scale={scaler.get_scale():.0f}" if use_grad_scaler else ""
                    log(
                        f"opt_step={opt_step}/{total_opt_steps} "
                        f"avg_kl={running_kl / max(1, accum_count):.4f}{ce_part} "
                        f"grad_norm={grad_norm:.3f} lr={scheduler.get_last_lr()[0]:.2e}{scale_part}"
                    )
                running_kl = 0.0
                running_ce = 0.0
                ce_count = 0
                accum_count = 0

                if opt_step % eval_interval == 0 and opt_step < total_opt_steps:
                    eval_checkpoint(opt_step, f"mid_ep{ep + 1}")
                    student.train()

        eval_checkpoint(opt_step, f"end_ep{ep + 1}")
        if seen_examples >= total_examples:
            break

    train_sec = round(time.monotonic() - t0, 2)
    guard_passed = bool(best_state["saved"])
    if guard_passed:
        merge_adapter_dir = adapter_path
        merged_from = f"accepted_best_step_{best_state['step']}"
    elif best_any_state["saved"]:
        merge_adapter_dir = adapter_best_any
        merged_from = f"best_combined_step_{best_any_state['step']}_guard_not_met"
        log(
            "WARNING: No KL checkpoint beat strict sanity+general+CoT guards "
            f"(best_combined step={best_any_state['step']})"
        )
    else:
        merge_adapter_dir = adapter_path
        merged_from = "final_step_guard_not_met"
        log("WARNING: No KL checkpoint beat strict sanity+general+CoT guards; saving final adapter for inspection")
        student.save_pretrained(adapter_path)
        tok.save_pretrained(adapter_path)

    del student, student_base, teacher, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta: dict[str, Any] = {
        "mode": "kl_distill",
        "base_hf_dir": str(base_path),
        "pruned_dir": str(pruned_path),
        "adapter_dir": str(adapter_path),
        "merged_dir": str(merged_path),
        "leakage_report": {k: v for k, v in leakage_report.items() if k != "per_val"},
        "train_task_rows": len(train_task_enc),
        "general_distill_rows": len(general_distill_enc),
        "val_unseen_task_rows": len(val_task_enc),
        "val_general_probe_rows": len(val_probe_enc),
        "epochs": epochs,
        "lr": lr,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "weight_decay": weight_decay,
        "grad_accum": grad_accum,
        "max_grad_norm": max_grad_norm,
        "eval_interval": eval_interval,
        "temperature": temperature,
        "alpha_kl_task": alpha_kl_task,
        "max_general_nll_regression": max_general_nll_regression,
        "include_reasoning": use_reasoning_mask,
        "enable_cot_guard": enable_cot_guard,
        "min_cot_chars": min_cot_chars,
        "cot_max_new_tokens": cot_max_new_tokens,
        "python_sanity_max_new_tokens": python_sanity_max_new_tokens,
        "use_grad_scaler": use_grad_scaler,
        "skipped_fp16_steps": skipped_fp16_steps,
        "student_device": str(student_device),
        "teacher_device": str(teacher_device),
        "train_all_families": train_all_families,
        "trainable_params": trainable,
        "train_seconds": train_sec,
        "teacher_baseline": {
            "unseen_task_nll": base_val_tasks["mean_nll"],
            "general_probe_nll": base_val_probes["mean_nll"],
            "python_sanity": teacher_sanity,
            "cot_hygiene": teacher_cot,
        },
        "pre_recovery_baseline": step0,
        "best_checkpoint": best_state,
        "best_combined_checkpoint": best_any_state,
        "guard_passed": guard_passed,
        "allow_rejected_export": bool(allow_rejected_export),
        "merged_from": merged_from,
        "eval_history": history,
    }

    if not guard_passed and not allow_rejected_export:
        meta["export_skipped"] = True
        meta["merged_smoke_check"] = None
        (merged_path / "recovery_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        raise RecoveryGuardError(
            f"Recovery guard FAILED ({merged_from}): 0/{len(history)} eval checkpoints passed "
            "python_sanity + general_nll + cot_hygiene guards. Aborting merge/export; "
            "inspect recovery_meta.json or pass --allow-rejected-export to force export for post-mortem.",
            meta=meta,
        )

    if not guard_passed and allow_rejected_export:
        log(f"WARNING: --allow-rejected-export enabled; merging rejected adapter ({merged_from}) for inspection")

    save_dtype = torch.float16 if compute_dtype == torch.float16 else torch.bfloat16
    log(f"Merging KL-distill LoRA adapter ({merged_from}) in FP32 on CPU -> saving {save_dtype}")
    base_pruned = AutoModelForCausalLM.from_pretrained(
        pruned_path,
        torch_dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=True,
    )
    peft_model = PeftModel.from_pretrained(base_pruned, str(merge_adapter_dir))
    merged_model = peft_model.merge_and_unload()
    smoke = verify_pruned_model_forward(merged_model, seq_len=32)
    merged_model.to(save_dtype)
    merged_model.save_pretrained(merged_path, safe_serialization=True)
    tok.save_pretrained(merged_path)
    _sync_spark_checkpoint_metadata(pruned_path, merged_path)

    del merged_model, peft_model, base_pruned
    gc.collect()

    meta["export_skipped"] = False
    meta["merged_smoke_check"] = smoke
    (merged_path / "recovery_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def recover_lora(
    pruned_dir: str | Path,
    train_data: str | Path,
    val_data: str | Path,
    adapter_dir: str | Path,
    merged_dir: str | Path,
    *,
    epochs: float = 3.0,
    lr: float = 1.5e-4,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.10,
    weight_decay: float = 0.05,
    grad_accum: int = 4,
    max_seq: int = 8192,
    use_qlora: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run assistant-only LoRA/QLoRA recovery on synthetic trajectories with best-val-NLL checkpointing."""
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    assert_synthetic_data_path(train_data)
    assert_synthetic_data_path(val_data)

    pruned_path = Path(pruned_dir)
    adapter_path = Path(adapter_dir)
    merged_path = Path(merged_dir)
    adapter_path.mkdir(parents=True, exist_ok=True)
    merged_path.mkdir(parents=True, exist_ok=True)

    # Ensure bitsandbytes uint8 cast fix is present even if pruned_dir was created externally.
    patch_modeling_spark_for_bnb(pruned_path / "modeling_spark.py")

    tok = AutoTokenizer.from_pretrained(pruned_path, trust_remote_code=True)
    train_rows = encode_sft_records(train_data, tok, max_seq=max_seq)
    val_rows = encode_sft_records(val_data, tok, max_seq=max_seq)
    probe_rows = _encode_records_list(build_held_out_general_probes(), tok, max_seq=4096)
    if len(train_rows) < 16:
        raise ValueError(f"Too few usable training rows: {len(train_rows)}")

    dataset = Dataset.from_list(
        [{"input_ids": r["input_ids"], "labels": r["labels"]} for r in train_rows]
    )

    compute_dtype = select_compute_dtype()
    load_kwargs: dict[str, Any] = {
        "torch_dtype": compute_dtype,
        "device_map": single_device_map(),
        "trust_remote_code": True,
    }
    if use_qlora:
        log("Loading pruned model in 4-bit NF4 QLoRA mode")
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    else:
        log(f"Loading pruned model in full {compute_dtype} LoRA mode (fast & quantization-noise-free)")

    model = AutoModelForCausalLM.from_pretrained(pruned_path, **load_kwargs)
    model.config.use_cache = False
    model.enable_input_require_grads()

    val_history: list[dict[str, Any]] = []
    best_state = {"val_nll": float("inf"), "general_nll": float("inf"), "combined_nll": float("inf"), "epoch": 0.0}
    n_task_rows = max(1, len(val_rows))
    n_probe_rows = max(1, len(probe_rows))

    def _eval_pair(m: Any) -> tuple[dict[str, Any], dict[str, Any], float]:
        task_res = compute_assistant_nll(m, val_rows)
        gen_res = compute_assistant_nll(m, probe_rows)
        combined = round(
            (n_task_rows * task_res["mean_nll"] + n_probe_rows * gen_res["mean_nll"])
            / (n_task_rows + n_probe_rows),
            6,
        )
        return task_res, gen_res, combined

    # Baseline epoch-0 NLL before any LoRA update
    pre_task, pre_gen, pre_combined = _eval_pair(model)
    log(
        f"Epoch 0 (pre-recovery) task val NLL = {pre_task['mean_nll']:.4f} "
        f"general probe NLL = {pre_gen['mean_nll']:.4f} combined = {pre_combined:.4f}"
    )
    val_history.append(
        {
            "epoch": 0.0,
            "mean_nll": pre_task["mean_nll"],
            "perplexity": pre_task["perplexity"],
            "general_nll": pre_gen["mean_nll"],
            "combined_nll": pre_combined,
        }
    )

    class BestValNllCallback(TrainerCallback):
        def on_epoch_end(self, args, state, control, model=None, **kwargs):
            if model is None:
                return
            res, gen_res, combined = _eval_pair(model)
            ep = round(float(state.epoch or 0.0), 2)
            log(
                f"Epoch {ep} task val NLL = {res['mean_nll']:.4f} (ppl={res['perplexity']:.2f}) "
                f"general probe NLL = {gen_res['mean_nll']:.4f} combined = {combined:.4f}"
            )
            val_history.append(
                {
                    "epoch": ep,
                    "mean_nll": res["mean_nll"],
                    "perplexity": res["perplexity"],
                    "general_nll": gen_res["mean_nll"],
                    "combined_nll": combined,
                }
            )
            if combined < best_state["combined_nll"]:
                best_state.update(
                    val_nll=res["mean_nll"],
                    general_nll=gen_res["mean_nll"],
                    combined_nll=combined,
                    epoch=ep,
                )
                model.save_pretrained(adapter_path)
                tok.save_pretrained(adapter_path)
                log(f"Saved new best recovery adapter at epoch {ep} (combined_nll={combined:.4f})")

    sft_cfg = SFTConfig(
        output_dir=str(adapter_path / "_trainer_tmp"),
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        weight_decay=weight_decay,
        lr_scheduler_type="cosine",
        warmup_ratio=0.10,
        max_grad_norm=1.0,
        logging_steps=4,
        save_strategy="no",
        bf16=(compute_dtype == torch.bfloat16),
        fp16=(compute_dtype == torch.float16),
        max_length=max_seq,
        gradient_checkpointing=True,
        seed=seed,
        report_to="none",
    )
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_k_v_proj", "out_proj", "gate_proj", "up_proj", "down_proj"],
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=dataset,
        peft_config=lora_cfg,
        processing_class=tok,
        callbacks=[BestValNllCallback()],
    )
    trainer.model.enable_input_require_grads()
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    log(f"Trainable LoRA params: {trainable:,} (r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout})")
    if trainable <= 0:
        raise RuntimeError("No trainable LoRA parameters found")

    t0 = time.monotonic()
    trainer.train()
    train_sec = round(time.monotonic() - t0, 2)
    log(f"Recovery training finished in {train_sec}s (best epoch={best_state['epoch']}, val_nll={best_state['val_nll']:.4f})")

    if not (adapter_path / "adapter_model.safetensors").exists():
        trainer.save_model(str(adapter_path))
        tok.save_pretrained(adapter_path)

    shutil.rmtree(adapter_path / "_trainer_tmp", ignore_errors=True)
    del trainer, model, dataset
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log("Merging best LoRA adapter into pruned BF16 checkpoint on CPU")
    base_pruned = AutoModelForCausalLM.from_pretrained(
        pruned_path,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    peft_model = PeftModel.from_pretrained(base_pruned, str(adapter_path))
    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(merged_path, safe_serialization=True)
    tok.save_pretrained(merged_path)
    _sync_spark_checkpoint_metadata(pruned_path, merged_path)

    smoke = verify_pruned_model_forward(merged_model, seq_len=32)
    del merged_model, peft_model, base_pruned
    gc.collect()

    meta = {
        "pruned_dir": str(pruned_path),
        "adapter_dir": str(adapter_path),
        "merged_dir": str(merged_path),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "general_probe_rows": len(probe_rows),
        "use_qlora": use_qlora,
        "epochs": epochs,
        "lr": lr,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "weight_decay": weight_decay,
        "grad_accum": grad_accum,
        "trainable_params": trainable,
        "train_seconds": train_sec,
        "best_epoch": best_state["epoch"],
        "best_val_nll": best_state["val_nll"],
        "best_general_nll": best_state["general_nll"],
        "best_combined_nll": best_state["combined_nll"],
        "val_history": val_history,
        "merged_smoke_check": smoke,
    }
    (merged_path / "recovery_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def export_gguf(
    hf_dir: str | Path,
    llama_dir: str | Path,
    gguf_out: str | Path,
    *,
    quant_type: str = "Q4_K_M",
    llama_quantize_bin: str | Path | None = None,
    enforce_size_gate: bool = True,
    keep_f16: bool = False,
    quantize_timeout: int = 1200,
) -> dict[str, Any]:
    """Convert Spark2_5 HF checkpoint to F16 GGUF, quantize to Q4_K_M, and verify alignment + size gate."""
    hf_path = Path(hf_dir)
    llama_path = Path(llama_dir)
    q_path = Path(gguf_out)
    q_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((hf_path / "config.json").read_text(encoding="utf-8"))
    ff = int(cfg["intermediate_size"])
    if ff % Q4_K_ALIGNMENT != 0:
        raise ValueError(f"Cannot export Q4_K_M GGUF: intermediate_size={ff} is not a multiple of {Q4_K_ALIGNMENT}")
    if len(cfg["layer_types"]) != int(cfg["num_hidden_layers"]):
        raise ValueError("config.json layer_types length does not match num_hidden_layers")

    quant_bin = Path(llama_quantize_bin) if llama_quantize_bin else (llama_path / "build/bin/llama-quantize")
    if not quant_bin.is_file():
        alt = llama_path / "build-cuda/bin/llama-quantize"
        if alt.is_file():
            quant_bin = alt
        else:
            raise FileNotFoundError(f"llama-quantize binary not found at {quant_bin} or {alt}")

    f16_path = (
        q_path.with_name(q_path.stem + "-f16.gguf")
        if keep_f16
        else Path(tempfile.gettempdir()) / f"{q_path.stem}-{os.getpid()}-f16.gguf"
    )
    t0 = time.monotonic()
    try:
        run_cmd(
            [sys.executable, str(llama_path / "convert_hf_to_gguf.py"), str(hf_path), "--outfile", str(f16_path), "--outtype", "f16"],
            timeout=600,
        )
        q_proc = run_cmd([str(quant_bin), str(f16_path), str(q_path), quant_type], timeout=quantize_timeout)
        export_sec = round(time.monotonic() - t0, 2)
    finally:
        if not keep_f16 and f16_path.exists():
            f16_path.unlink()

    fallback_warnings = re.findall(r"not divisible by\s+\d+", q_proc.stdout or "")
    if enforce_size_gate:
        info = enforce_gguf_size_gate(q_path, max_bytes_exclusive=BASE_Q4_K_M_BYTES)
    else:
        size = q_path.stat().st_size
        info = {
            "gguf_path": str(q_path),
            "gguf_bytes": size,
            "gguf_mib": round(size / (1024 * 1024), 2),
            "base_gate_bytes": BASE_Q4_K_M_BYTES,
            "passes_size_gate": size < BASE_Q4_K_M_BYTES,
            "sha256": sha256_file(q_path),
        }

    info["quant_type"] = quant_type
    info["export_seconds"] = export_sec
    info["q4k_fallback_warnings"] = len(fallback_warnings)
    if fallback_warnings:
        log(f"WARNING: llama-quantize reported {len(fallback_warnings)} alignment fallbacks!")
    return info


def evaluate_non_overlapping_val_nll(
    base_hf: str | Path,
    train_data: str | Path,
    val_data: str | Path,
    out_json: str | Path,
    *,
    pruned_hf: str | Path | None = None,
    merged_hf: str | Path | None = None,
    max_seq: int = 8192,
    train_all_families: bool = False,
    cot_max_new_tokens: int = COT_PROBE_MAX_NEW_TOKENS,
    python_sanity_max_new_tokens: int = PYTHON_SANITY_MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Evaluate task-val families + general EN/ZH/Python/JSON probes."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    split = build_non_overlapping_split(train_data, val_data, train_all_families=train_all_families)
    tok = AutoTokenizer.from_pretrained(base_hf, trust_remote_code=True)
    has_task_reasoning = any(
        bool(m.get("reasoning_content"))
        for r in split["val_task_rows"]
        for m in r.get("messages", [])
        if m.get("role") == "assistant"
    )
    val_task_enc = _encode_records_list(
        split["val_task_rows"], tok, max_seq=max_seq, include_reasoning=has_task_reasoning
    )
    val_probe_enc = _encode_records_list(split["general_val_probes"], tok, max_seq=4096)

    def score_ckpt(path: str | Path) -> dict[str, Any]:
        dtype = select_compute_dtype()
        model = AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=dtype,
            device_map=single_device_map(),
            trust_remote_code=True,
        )
        unseen = compute_assistant_nll(model, val_task_enc)
        general = compute_assistant_nll(model, val_probe_enc)
        sanity = run_python_json_sanity_probe(model, tok, max_new_tokens=python_sanity_max_new_tokens)
        cot = run_cot_hygiene_probe(model, tok, max_new_tokens=cot_max_new_tokens)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        n_task = max(1, len(val_task_enc))
        n_probe = max(1, len(val_probe_enc))
        return {
            "unseen_tasks": unseen,
            "general_probes": general,
            "combined_nll": round(
                (n_task * unseen["mean_nll"] + n_probe * general["mean_nll"]) / (n_task + n_probe), 6
            ),
            "python_sanity": sanity,
            "cot_hygiene": cot,
        }

    result: dict[str, Any] = {
        "leakage_report": {k: v for k, v in split["leakage_report"].items() if k != "per_val"},
        "base": score_ckpt(base_hf),
    }
    if pruned_hf is not None and Path(pruned_hf).is_dir():
        result["pruned_pre_recovery"] = score_ckpt(pruned_hf)
    if merged_hf is not None and Path(merged_hf).is_dir():
        result["pruned_recovered"] = score_ckpt(merged_hf)
        result["unseen_delta_vs_base"] = round(
            result["pruned_recovered"]["unseen_tasks"]["mean_nll"] - result["base"]["unseen_tasks"]["mean_nll"], 6
        )
        result["general_delta_vs_base"] = round(
            result["pruned_recovered"]["general_probes"]["mean_nll"] - result["base"]["general_probes"]["mean_nll"], 6
        )
        result["combined_delta_vs_base"] = round(
            result["pruned_recovered"]["combined_nll"] - result["base"]["combined_nll"], 6
        )

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def evaluate_val_nll_comparison(
    base_hf: str | Path,
    val_data: str | Path,
    out_json: str | Path,
    *,
    pruned_hf: str | Path | None = None,
    merged_hf: str | Path | None = None,
    max_seq: int = 8192,
) -> dict[str, Any]:
    """Compute held-out 16-task val NLL for base, pruned (pre-recovery), and recovered models."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert_synthetic_data_path(val_data)
    tok = AutoTokenizer.from_pretrained(base_hf, trust_remote_code=True)
    val_rows = encode_sft_records(val_data, tok, max_seq=max_seq)

    def score_ckpt(path: str | Path) -> dict[str, Any]:
        dtype = select_compute_dtype()
        model = AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=dtype,
            device_map=single_device_map(),
            trust_remote_code=True,
        )
        res = compute_assistant_nll(model, val_rows)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return res

    result: dict[str, Any] = {"val_data": str(val_data), "base": score_ckpt(base_hf)}
    if pruned_hf is not None and Path(pruned_hf).is_dir():
        result["pruned_pre_recovery"] = score_ckpt(pruned_hf)
        result["pruning_nll_delta"] = round(
            result["pruned_pre_recovery"]["mean_nll"] - result["base"]["mean_nll"], 6
        )
    if merged_hf is not None and Path(merged_hf).is_dir():
        result["pruned_recovered"] = score_ckpt(merged_hf)
        result["delta_vs_base"] = round(
            result["pruned_recovered"]["mean_nll"] - result["base"]["mean_nll"], 6
        )
        result["better_than_base"] = result["delta_vs_base"] < 0
        if "pruned_pre_recovery" in result:
            result["recovery_nll_gain"] = round(
                result["pruned_pre_recovery"]["mean_nll"] - result["pruned_recovered"]["mean_nll"], 6
            )

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def build_llama_server_cmd(
    llama_server_bin: str | Path,
    gguf_path: str | Path,
    *,
    model_id: str = "spark-x2.6-1.7b",
    port: int = 18080,
    ctx_size: int = 32768,
    n_predict: int = 2048,
    gpu_layers: int = 99,
    cache_ram_mib: int = 2048,
    seed: int | None = None,
) -> list[str]:
    """Construct fast CUDA llama-server invocation for Spark2_5 GGUF inference."""
    cmd = [
        str(llama_server_bin),
        "--model", str(gguf_path),
        "--alias", model_id,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", str(ctx_size),
        "--n-predict", str(n_predict),
        "--parallel", "1",
        "--gpu-layers", str(gpu_layers),
        "--flash-attn", "on",
        "--jinja",
        "--temp", "0.6",
        "--top-p", "0.95",
        "--top-k", "20",
        "--cache-ram", str(cache_ram_mib),
    ]
    if seed is not None:
        cmd.extend(["--seed", str(seed)])
    return cmd


def _wait_server_health(port: int, proc: subprocess.Popen[str], timeout_sec: int = 120) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"llama-server did not become healthy on port {port} within {timeout_sec}s")


def _probe_llama_server_speed(port: int, model_id: str) -> dict[str, Any]:
    """Run a quick OpenAI chat-completions probe to verify tool calling and measure tok/s."""
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "You are a concise office assistant."},
            {"role": "user", "content": "List three steps to verify an Excel sum formula in one short paragraph."},
        ],
        "max_tokens": 128,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.monotonic() - t0
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}
    return {
        "wall_seconds": round(elapsed, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_per_second": round(float(timings.get("prompt_per_second", 0.0)), 2),
        "predicted_per_second": round(float(timings.get("predicted_per_second", 0.0)), 2),
        "finish_reason": (data.get("choices") or [{}])[0].get("finish_reason"),
    }


def _summarize_eval_jsonl(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(rows)
    passed = sum(
        1
        for r in rows
        if r.get("check", {}).get("score") == 1
        and r.get("check", {}).get("protected")
        and not r.get("run", {}).get("error")
    )
    timeouts = sum(1 for r in rows if r.get("run", {}).get("status") == "timeout")
    mean_reward = sum(float(r.get("reward", 0.0)) for r in rows) / max(1, n)
    mean_sec = sum(float(r.get("run", {}).get("seconds", 0.0)) for r in rows) / max(1, n)
    return {
        "n": n,
        "passed": passed,
        "pass_rate": round(passed / max(1, n), 4),
        "timeouts": timeouts,
        "mean_reward": round(mean_reward, 4),
        "mean_seconds_per_task": round(mean_sec, 2),
        "rows": rows,
    }


def benchmark_gguf_models(
    llama_server_bin: str | Path,
    base_gguf: str | Path,
    pruned_gguf: str | Path,
    out_dir: str | Path,
    *,
    eval_script: str | Path | None = None,
    eval_env: dict[str, str] | None = None,
    eval_limit: int = 8,
    eval_reps: int = 1,
    eval_timeout: int = 120,
    port: int = 18080,
    model_id: str = "spark-x2.6-1.7b",
) -> dict[str, Any]:
    """Benchmark base vs pruned GGUF models using fast CUDA llama-server."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for tag, gguf in (("base", Path(base_gguf)), ("pruned", Path(pruned_gguf))):
        log(f"Starting llama-server for {tag}: {gguf} ({gguf.stat().st_size / 1e6:.1f} MB)")
        cmd = build_llama_server_cmd(llama_server_bin, gguf, model_id=model_id, port=port)
        server_log = out / f"llama-server-{tag}.log"
        with server_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
            try:
                _wait_server_health(port, proc, timeout_sec=120)
                probe = _probe_llama_server_speed(port, model_id)
                log(
                    f"[{tag}] llama-server probe: prefill={probe['prompt_per_second']} tok/s, "
                    f"decode={probe['predicted_per_second']} tok/s, wall={probe['wall_seconds']}s"
                )
                entry: dict[str, Any] = {
                    "gguf_path": str(gguf),
                    "gguf_bytes": gguf.stat().st_size,
                    "speed_probe": probe,
                }
                if eval_script is not None and Path(eval_script).is_file():
                    eval_out = out / f"{tag}.val.jsonl"
                    env = (eval_env or os.environ).copy()
                    env.pop("PYTHONPATH", None)
                    env.pop("PYTHONHOME", None)
                    env["PYTHONNOUSERSITE"] = "1"
                    env["SPARK_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
                    eval_cmd = [
                        sys.executable,
                        str(eval_script),
                        tag,
                        str(eval_out),
                        "--limit", str(eval_limit),
                        "--reps", str(eval_reps),
                        "--timeout", str(eval_timeout),
                    ]
                    if env.get("SPARK_LOOP_A_DIR"):
                        eval_cmd.extend(["--loop-a-dir", env["SPARK_LOOP_A_DIR"]])
                    run_cmd(
                        eval_cmd,
                        env=env,
                        timeout=max(600, eval_limit * eval_reps * (eval_timeout + 30)),
                    )
                    entry["harness_val"] = _summarize_eval_jsonl(eval_out)
                    log(
                        f"[{tag}] harness val: passed={entry['harness_val']['passed']}/{entry['harness_val']['n']}, "
                        f"mean_reward={entry['harness_val']['mean_reward']}, "
                        f"mean_sec={entry['harness_val']['mean_seconds_per_task']}s, "
                        f"timeouts={entry['harness_val']['timeouts']}"
                    )
                results[tag] = entry
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

    base_tps = results["base"]["speed_probe"]["predicted_per_second"]
    pruned_tps = results["pruned"]["speed_probe"]["predicted_per_second"]
    results["comparison"] = {
        "gguf_size_reduction_bytes": results["base"]["gguf_bytes"] - results["pruned"]["gguf_bytes"],
        "gguf_size_reduction_pct": round(
            100.0 * (1.0 - results["pruned"]["gguf_bytes"] / max(1, results["base"]["gguf_bytes"])), 2
        ),
        "decode_speedup_x": round(pruned_tps / base_tps, 3) if base_tps > 0 else None,
        "passes_size_gate": results["pruned"]["gguf_bytes"] < BASE_Q4_K_M_BYTES,
    }
    if "harness_val" in results["base"] and "harness_val" in results["pruned"]:
        results["comparison"]["passed_delta"] = (
            results["pruned"]["harness_val"]["passed"] - results["base"]["harness_val"]["passed"]
        )
        results["comparison"]["mean_reward_delta"] = round(
            results["pruned"]["harness_val"]["mean_reward"] - results["base"]["harness_val"]["mean_reward"], 4
        )

    (out / "bench_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Recovery LoRA/QLoRA, GGUF Q4_K_M export, val-NLL, and llama-server bench")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("distill", help="Run frozen-teacher KL logit distillation recovery + merge")
    d.add_argument("--base-hf", required=True)
    d.add_argument("--pruned-dir", required=True)
    d.add_argument("--train-data", required=True)
    d.add_argument("--val-data", required=True)
    d.add_argument("--adapter-dir", required=True)
    d.add_argument("--merged-dir", required=True)
    d.add_argument("--epochs", type=float, default=2.0)
    d.add_argument("--lr", type=float, default=8e-5)
    d.add_argument("--lora-r", type=int, default=32)
    d.add_argument("--lora-alpha", type=int, default=64)
    d.add_argument("--lora-dropout", type=float, default=0.05)
    d.add_argument("--weight-decay", type=float, default=0.05)
    d.add_argument("--grad-accum", type=int, default=4)
    d.add_argument("--max-seq", type=int, default=4096)
    d.add_argument("--temperature", type=float, default=2.0)
    d.add_argument("--alpha-kl-task", type=float, default=0.85)
    d.add_argument("--max-general-nll-regression", type=float, default=0.15)
    d.add_argument("--min-cot-chars", type=int, default=120)
    d.add_argument("--cot-max-new-tokens", type=int, default=COT_PROBE_MAX_NEW_TOKENS)
    d.add_argument("--python-sanity-max-new-tokens", type=int, default=PYTHON_SANITY_MAX_NEW_TOKENS)
    d.add_argument("--disable-cot-guard", action="store_true")
    d.add_argument("--allow-rejected-export", action="store_true")
    d.add_argument("--max-grad-norm", type=float, default=1.0)
    d.add_argument("--eval-every", type=int, default=0)
    d.add_argument("--train-all-families", action="store_true")
    d.add_argument("--seed", type=int, default=42)

    r = sub.add_parser("recover", help="Run recovery LoRA/QLoRA on pruned HF model and merge")
    r.add_argument("--pruned-dir", required=True)
    r.add_argument("--train-data", required=True)
    r.add_argument("--val-data", required=True)
    r.add_argument("--adapter-dir", required=True)
    r.add_argument("--merged-dir", required=True)
    r.add_argument("--epochs", type=float, default=3.0)
    r.add_argument("--lr", type=float, default=1.5e-4)
    r.add_argument("--lora-r", type=int, default=32)
    r.add_argument("--lora-alpha", type=int, default=64)
    r.add_argument("--lora-dropout", type=float, default=0.10)
    r.add_argument("--weight-decay", type=float, default=0.05)
    r.add_argument("--grad-accum", type=int, default=4)
    r.add_argument("--max-seq", type=int, default=8192)
    r.add_argument("--use-qlora", action="store_true")
    r.add_argument("--seed", type=int, default=42)

    e = sub.add_parser("export", help="Export HF checkpoint to Q4_K_M GGUF and verify size gate")
    e.add_argument("--hf-dir", required=True)
    e.add_argument("--llama-dir", required=True)
    e.add_argument("--gguf-out", required=True)
    e.add_argument("--quant-type", default="Q4_K_M")
    e.add_argument("--llama-quantize-bin", default=None)
    e.add_argument("--no-size-gate", action="store_true")
    e.add_argument("--keep-f16", action="store_true")
    e.add_argument("--quantize-timeout", type=int, default=1200)

    v = sub.add_parser("val-nll", help="Evaluate held-out 16-task val NLL")
    v.add_argument("--base-hf", required=True)
    v.add_argument("--val-data", required=True)
    v.add_argument("--out-json", required=True)
    v.add_argument("--pruned-hf", default=None)
    v.add_argument("--merged-hf", default=None)
    v.add_argument("--max-seq", type=int, default=8192)

    b = sub.add_parser("bench-gguf", help="Benchmark base vs pruned via fast CUDA llama-server")
    b.add_argument("--llama-server-bin", required=True)
    b.add_argument("--base-gguf", required=True)
    b.add_argument("--pruned-gguf", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--eval-script", default=None)
    b.add_argument("--eval-limit", type=int, default=8)
    b.add_argument("--eval-reps", type=int, default=1)
    b.add_argument("--eval-timeout", type=int, default=120)
    b.add_argument("--port", type=int, default=18080)
    b.add_argument("--model-id", default="spark-x2.6-1.7b")

    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.cmd == "distill":
        meta = recover_kl_distill(
            args.base_hf,
            args.pruned_dir,
            args.train_data,
            args.val_data,
            args.adapter_dir,
            args.merged_dir,
            epochs=args.epochs,
            lr=args.lr,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            weight_decay=args.weight_decay,
            grad_accum=args.grad_accum,
            max_seq=args.max_seq,
            temperature=args.temperature,
            alpha_kl_task=args.alpha_kl_task,
            max_general_nll_regression=args.max_general_nll_regression,
            train_all_families=args.train_all_families,
            enable_cot_guard=not args.disable_cot_guard,
            min_cot_chars=args.min_cot_chars,
            cot_max_new_tokens=args.cot_max_new_tokens,
            python_sanity_max_new_tokens=args.python_sanity_max_new_tokens,
            allow_rejected_export=args.allow_rejected_export,
            max_grad_norm=args.max_grad_norm,
            eval_every=args.eval_every,
            seed=args.seed,
        )
        print(json.dumps(meta, indent=2), flush=True)
    elif args.cmd == "recover":
        meta = recover_lora(
            args.pruned_dir,
            args.train_data,
            args.val_data,
            args.adapter_dir,
            args.merged_dir,
            epochs=args.epochs,
            lr=args.lr,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            weight_decay=args.weight_decay,
            grad_accum=args.grad_accum,
            max_seq=args.max_seq,
            use_qlora=args.use_qlora,
            seed=args.seed,
        )
        print(json.dumps(meta, indent=2), flush=True)
    elif args.cmd == "export":
        info = export_gguf(
            args.hf_dir,
            args.llama_dir,
            args.gguf_out,
            quant_type=args.quant_type,
            llama_quantize_bin=args.llama_quantize_bin,
            enforce_size_gate=not args.no_size_gate,
            keep_f16=args.keep_f16,
            quantize_timeout=args.quantize_timeout,
        )
        print(json.dumps(info, indent=2), flush=True)
    elif args.cmd == "val-nll":
        res = evaluate_val_nll_comparison(
            args.base_hf,
            args.val_data,
            args.out_json,
            pruned_hf=args.pruned_hf,
            merged_hf=args.merged_hf,
            max_seq=args.max_seq,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "per_task"}, indent=2), flush=True)
    elif args.cmd == "bench-gguf":
        res = benchmark_gguf_models(
            args.llama_server_bin,
            args.base_gguf,
            args.pruned_gguf,
            args.out_dir,
            eval_script=args.eval_script,
            eval_limit=args.eval_limit,
            eval_reps=args.eval_reps,
            eval_timeout=args.eval_timeout,
            port=args.port,
            model_id=args.model_id,
        )
        print(json.dumps(res.get("comparison", {}), indent=2), flush=True)


if __name__ == "__main__":
    main()
