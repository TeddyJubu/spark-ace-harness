#!/usr/bin/env python3
"""Local $0 CPU unit tests for the Spark-X2.6-1.7B deep pruning & recovery pipeline.

Run with:
    /opt/homebrew/bin/python3.13 -m pytest scripts/pruning/test_pruning.py -v
"""

from __future__ import annotations

import ast
import json
import math
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from scripts.pruning.distill_data import (
    HELD_OUT_FAMILIES,
    TRAIN_FAMILIES,
    build_general_distillation_corpus,
    build_held_out_general_probes,
    build_non_overlapping_split,
    check_python_sanity_output,
    check_train_val_leakage,
)
from scripts.pruning import eval_suite as es
from scripts.pruning.eval_suite import (
    REQUIRED_RUNTIME_IMPORTS,
    clean_python_env,
    verify_python_runtime,
)
from scripts.pruning.prune_spark import (
    BASE_Q4_K_M_BYTES,
    NEW_BNB_CAST,
    OLD_BNB_CAST,
    Q4_K_ALIGNMENT,
    SPARK_ASSISTANT_START,
    SPARK_GENERATION_HEAD,
    SPARK_GENERATION_TAIL,
    apply_ffn_pruning,
    apply_swa_layer_pruning,
    assert_synthetic_data_path,
    estimate_param_and_gguf_bytes,
    inject_generation_tags,
    patch_modeling_spark_for_bnb,
    save_pruned_checkpoint,
    score_ffn_and_layer_importance,
    select_ffn_keep_indices,
    select_swa_layers_to_drop,
    validate_pruning_plan,
    verify_pruned_model_forward,
)
from scripts.pruning.recover_and_export import (
    build_llama_server_cmd,
    chunked_kl_divergence,
    compute_assistant_nll,
    compute_distill_step_loss,
    enforce_gguf_size_gate,
)


# ---------------------------------------------------------------------------
# Faithful tiny Spark2_5-shaped synthetic model for $0 local CPU verification
# ---------------------------------------------------------------------------

@dataclass
class TinySpark2_5Config:
    model_type: str = "spark2_5"
    architectures: list[str] = field(default_factory=lambda: ["Spark2_5ForCausalLM"])
    vocab_size: int = 256
    hidden_size: int = 64
    intermediate_size: int = 512  # 2 * 256 (Q4_K aligned)
    num_hidden_layers: int = 8
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 16
    hidden_act: str = "gelu"
    rms_norm_eps: float = 1e-6
    mlp_bias: bool = False
    attention_bias: bool = False
    headwise_attn_output_gate: bool = True
    gate_attn_act_mode: str = "sigmoid"
    sliding_window: int = 16
    tie_word_embeddings: bool = True
    use_cache: bool = True
    layer_types: list[str] = field(
        default_factory=lambda: [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ]
    )
    rope_parameters: dict = field(
        default_factory=lambda: {
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 5000000},
            "sliding_attention": {"partial_rotary_factor": 1.0, "rope_theta": 10000},
        }
    )

    def to_dict(self) -> dict:
        return {
            "model_type": self.model_type,
            "architectures": list(self.architectures),
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "hidden_act": self.hidden_act,
            "rms_norm_eps": self.rms_norm_eps,
            "mlp_bias": self.mlp_bias,
            "attention_bias": self.attention_bias,
            "headwise_attn_output_gate": self.headwise_attn_output_gate,
            "gate_attn_act_mode": self.gate_attn_act_mode,
            "sliding_window": self.sliding_window,
            "tie_word_embeddings": self.tie_word_embeddings,
            "use_cache": self.use_cache,
            "layer_types": list(self.layer_types),
            "rope_parameters": self.rope_parameters,
        }


class TinyRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(-1, keepdim=True)
        return (self.weight.float() * x.float() * torch.rsqrt(var + self.eps)).to(x.dtype)


class TinySparkMLP(nn.Module):
    def __init__(self, cfg: TinySpark2_5Config):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.intermediate_size = cfg.intermediate_size
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=cfg.mlp_bias)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=cfg.mlp_bias)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=cfg.mlp_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))


class TinySparkAttention(nn.Module):
    def __init__(self, cfg: TinySpark2_5Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = cfg.num_attention_heads
        self.num_kv = cfg.num_key_value_heads
        self.num_groups = self.num_heads // self.num_kv
        self.head_dim = cfg.head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv * self.head_dim
        self.q_k_v_proj = nn.Linear(cfg.hidden_size, self.q_dim + 2 * self.kv_dim, bias=cfg.attention_bias)
        self.g_proj = nn.Linear(cfg.hidden_size, self.num_heads, bias=cfg.attention_bias)
        self.out_proj = nn.Linear(self.q_dim, cfg.hidden_size, bias=cfg.attention_bias)
        self.sliding_window = cfg.sliding_window if cfg.layer_types[layer_idx] == "sliding_attention" else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.q_k_v_proj(x)
        q = qkv[..., : self.q_dim].view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = qkv[..., self.q_dim : self.q_dim + self.kv_dim].view(bsz, seq_len, self.num_kv, self.head_dim).transpose(1, 2)
        v = qkv[..., self.q_dim + self.kv_dim :].view(bsz, seq_len, self.num_kv, self.head_dim).transpose(1, 2)
        k = k.repeat_interleave(self.num_groups, dim=1)
        v = v.repeat_interleave(self.num_groups, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        idx = torch.arange(seq_len, device=x.device)
        mask = idx[:, None] < idx[None, :]
        if self.sliding_window is not None:
            mask = mask | ((idx[:, None] - idx[None, :]) >= self.sliding_window)
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)

        gate = torch.sigmoid(self.g_proj(x)).view(bsz, seq_len, self.num_heads, 1).transpose(1, 2)
        out = (out * gate).transpose(1, 2).contiguous().view(bsz, seq_len, self.q_dim)
        return self.out_proj(out)


class TinySparkLayer(nn.Module):
    def __init__(self, cfg: TinySpark2_5Config, layer_idx: int):
        super().__init__()
        self.layer_type = cfg.layer_types[layer_idx]
        self.input_layernorm = TinyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = TinySparkAttention(cfg, layer_idx)
        self.post_attention_layernorm = TinyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = TinySparkMLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class TinySparkModel(nn.Module):
    def __init__(self, cfg: TinySpark2_5Config):
        super().__init__()
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([TinySparkLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = TinyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.has_sliding_layers = "sliding_attention" in cfg.layer_types

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embedding(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class TinySparkForCausalLM(nn.Module):
    def __init__(self, cfg: TinySpark2_5Config):
        super().__init__()
        self.config = cfg
        self.model = TinySparkModel(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embedding.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        h = self.model(input_ids)
        logits = F.linear(h, self.model.embedding.weight) if self.config.tie_word_embeddings else self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(logits=logits, loss=loss)


def make_synthetic_samples(num_samples: int = 4, seq_len: int = 24, vocab_size: int = 256) -> list[dict]:
    g = torch.Generator().manual_seed(1234)
    samples = []
    for i in range(num_samples):
        ids = torch.randint(0, vocab_size, (1, seq_len), generator=g)
        mask = torch.zeros((1, seq_len), dtype=torch.bool)
        mask[0, seq_len // 2 :] = True
        weights = torch.where(mask, torch.full_like(mask, 4.0, dtype=torch.float32), torch.ones_like(mask, dtype=torch.float32))
        samples.append({"id": f"syn-test-{i:02d}", "input_ids": ids, "assistant_mask": mask, "token_weights": weights})
    return samples


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def test_q4k_alignment_validation():
    cfg = TinySpark2_5Config(intermediate_size=512)
    plan = validate_pruning_plan(cfg, target_intermediate_size=256, drop_swa_layers=0)
    assert plan.target_intermediate_size == 256
    assert plan.target_intermediate_size % Q4_K_ALIGNMENT == 0

    for bad_ff in (0, -256, 128, 300, 500, 768):
        with pytest.raises(ValueError):
            validate_pruning_plan(cfg, target_intermediate_size=bad_ff, drop_swa_layers=0)


def test_swa_layer_plan_preserves_full_attention():
    cfg = TinySpark2_5Config()  # 8 layers: 6 SWA (0,1,2,4,5,6) + 2 Full (3,7)
    plan = validate_pruning_plan(cfg, target_intermediate_size=256, drop_swa_layers=2, preserve_first_layer=True)
    assert plan.full_attention_indices == (3, 7)
    assert 0 not in plan.candidate_swa_indices
    assert plan.candidate_swa_indices == (1, 2, 4, 5, 6)
    assert plan.target_num_layers == 6

    # Cannot drop all 6 SWA layers (ISWA cache requires >= 1 SWA layer)
    with pytest.raises(ValueError):
        validate_pruning_plan(cfg, target_intermediate_size=256, drop_swa_layers=6, preserve_first_layer=False)
    # Cannot drop more than 5 when layer 0 is preserved
    with pytest.raises(ValueError):
        validate_pruning_plan(cfg, target_intermediate_size=256, drop_swa_layers=6, preserve_first_layer=True)


def test_wanda_ffn_pruning_dimensions_and_planted_signal():
    torch.manual_seed(7)
    cfg = TinySpark2_5Config(intermediate_size=512)
    model = TinySparkForCausalLM(cfg)
    samples = make_synthetic_samples()

    # Zero out the upper half [256:512] of every MLP so neurons [0:256] carry 100% of signal.
    with torch.no_grad():
        for layer in model.model.layers:
            layer.mlp.gate_proj.weight[256:].zero_()
            layer.mlp.up_proj.weight[256:].zero_()
            layer.mlp.down_proj.weight[:, 256:].zero_()

    # Capture reference logits before pruning dead neurons.
    ref_ids = samples[0]["input_ids"]
    with torch.no_grad():
        ref_logits = model(input_ids=ref_ids).logits.clone()

    scores, bi_scores = score_ffn_and_layer_importance(model, samples, method="wanda", compute_layer_bi=True)
    assert scores.shape == (8, 512)
    assert bi_scores is not None and bi_scores.shape == (8,)
    assert torch.isfinite(scores).all() and torch.isfinite(bi_scores).all()

    keep = select_ffn_keep_indices(scores, target_intermediate_size=256)
    for k in keep:
        assert k.tolist() == list(range(256))

    new_ff = apply_ffn_pruning(model, keep)
    assert new_ff == 256
    assert model.config.intermediate_size == 256
    for layer in model.model.layers:
        assert tuple(layer.mlp.gate_proj.weight.shape) == (256, 64)
        assert tuple(layer.mlp.up_proj.weight.shape) == (256, 64)
        assert tuple(layer.mlp.down_proj.weight.shape) == (64, 256)
        assert layer.mlp.down_proj.in_features == 256

    smoke = verify_pruned_model_forward(model, seq_len=16)
    assert smoke["finite"] is True
    assert smoke["logits_shape"] == [1, 16, 256]

    # Pruning strictly zeroed neurons must preserve output logits identically!
    with torch.no_grad():
        pruned_logits = model(input_ids=ref_ids).logits
    assert torch.allclose(ref_logits, pruned_logits, atol=1e-5)


@pytest.mark.parametrize("method", ["activation", "taylor"])
def test_activation_and_taylor_pruning_methods(method: str):
    torch.manual_seed(11)
    cfg = TinySpark2_5Config(intermediate_size=512)
    model = TinySparkForCausalLM(cfg)
    samples = make_synthetic_samples(num_samples=2, seq_len=16)

    scores, bi_scores = score_ffn_and_layer_importance(model, samples, method=method, compute_layer_bi=True)
    assert scores.shape == (8, 512)
    assert (scores >= 0).all()
    assert torch.isfinite(scores).all()
    assert bi_scores is not None and torch.isfinite(bi_scores).all()

    keep = select_ffn_keep_indices(scores, target_intermediate_size=256)
    apply_ffn_pruning(model, keep)
    smoke = verify_pruned_model_forward(model, seq_len=12)
    assert smoke["finite"] is True
    assert smoke["logits_shape"] == [1, 12, 256]


def test_swa_layer_pruning_preserves_globals_and_layer_idx():
    torch.manual_seed(23)
    cfg = TinySpark2_5Config(intermediate_size=512)
    model = TinySparkForCausalLM(cfg)
    samples = make_synthetic_samples(num_samples=3, seq_len=20)

    # Make SWA layers 2 and 5 near-identity so their Block Influence is lowest.
    with torch.no_grad():
        for near_id in (2, 5):
            model.model.layers[near_id].self_attn.out_proj.weight.zero_()
            model.model.layers[near_id].mlp.down_proj.weight.zero_()

    plan = validate_pruning_plan(cfg, target_intermediate_size=256, drop_swa_layers=2, preserve_first_layer=True)
    scores, bi_scores = score_ffn_and_layer_importance(model, samples, method="wanda", compute_layer_bi=True)
    assert bi_scores is not None

    drop = select_swa_layers_to_drop(plan, bi_scores)
    assert drop == [2, 5]

    apply_ffn_pruning(model, select_ffn_keep_indices(scores, 256))
    kept = apply_swa_layer_pruning(model, drop)
    assert kept == [0, 1, 3, 4, 6, 7]
    assert model.config.num_hidden_layers == 6
    assert len(model.model.layers) == 6
    assert model.config.layer_types == [
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ]
    assert [layer.self_attn.layer_idx for layer in model.model.layers] == [0, 1, 2, 3, 4, 5]
    assert [layer.layer_type for layer in model.model.layers] == model.config.layer_types

    smoke = verify_pruned_model_forward(model, seq_len=20)
    assert smoke["finite"] is True
    assert smoke["logits_shape"] == [1, 20, 256]


def test_config_serialization_and_gguf_contract(tmp_path: Path):
    torch.manual_seed(31)
    src_dir = tmp_path / "src_hf"
    dst_dir = tmp_path / "pruned_hf"
    src_dir.mkdir()

    # Create mock Spark source files including unpatched modeling_spark.py cast.
    (src_dir / "modeling_spark.py").write_text(f"def f(self, hidden_states):\n    {OLD_BNB_CAST}\n", encoding="utf-8")
    (src_dir / "configuration_spark.py").write_text("# mock config\n", encoding="utf-8")
    (src_dir / "config.json").write_text(
        json.dumps({"auto_map": {"AutoModelForCausalLM": "modeling_spark.Spark2_5ForCausalLM"}}),
        encoding="utf-8",
    )

    cfg = TinySpark2_5Config(intermediate_size=512)
    model = TinySparkForCausalLM(cfg)
    samples = make_synthetic_samples(num_samples=2, seq_len=16)
    plan = validate_pruning_plan(cfg, target_intermediate_size=256, drop_swa_layers=2)
    scores, bi_scores = score_ffn_and_layer_importance(model, samples, method="wanda", compute_layer_bi=True)
    apply_ffn_pruning(model, select_ffn_keep_indices(scores, 256))
    assert bi_scores is not None
    drop = select_swa_layers_to_drop(plan, bi_scores)
    apply_swa_layer_pruning(model, drop)

    save_pruned_checkpoint(model, tokenizer=None, src_dir=src_dir, dst_dir=dst_dir, pruning_report={"dropped": drop})

    # Verify serialized config.json satisfies XHToken/llama.cpp conversion/spark2_5.py contract.
    saved_cfg = json.loads((dst_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["model_type"] == "spark2_5"
    assert saved_cfg["architectures"] == ["Spark2_5ForCausalLM"]
    assert saved_cfg["hidden_act"] == "gelu"
    assert saved_cfg["gate_attn_act_mode"] == "sigmoid"
    assert saved_cfg["headwise_attn_output_gate"] is True
    assert saved_cfg["intermediate_size"] == 256
    assert saved_cfg["intermediate_size"] % 256 == 0
    assert saved_cfg["num_hidden_layers"] == 6
    assert len(saved_cfg["layer_types"]) == 6
    assert saved_cfg["layer_types"].count("full_attention") == 2
    assert "auto_map" in saved_cfg

    # Verify modeling_spark.py bnb cast patch applied and is idempotent.
    patched_src = (dst_dir / "modeling_spark.py").read_text(encoding="utf-8")
    assert NEW_BNB_CAST in patched_src
    assert patch_modeling_spark_for_bnb(dst_dir / "modeling_spark.py") is False

    # Verify safetensors weights match pruned dimensions with zero NaNs and contiguous layer indices.
    tensors = load_file(str(dst_dir / "model.safetensors"))
    for i in range(6):
        assert tuple(tensors[f"model.layers.{i}.mlp.gate_proj.weight"].shape) == (256, 64)
        assert tuple(tensors[f"model.layers.{i}.mlp.up_proj.weight"].shape) == (256, 64)
        assert tuple(tensors[f"model.layers.{i}.mlp.down_proj.weight"].shape) == (64, 256)
    assert "model.layers.6.mlp.gate_proj.weight" not in tensors
    assert all(torch.isfinite(t).all() for t in tensors.values())


def test_assistant_mask_template_and_officebench_guard():
    mock_tpl = f"prefix\n{SPARK_ASSISTANT_START}{SPARK_GENERATION_HEAD}body\n{SPARK_GENERATION_TAIL}\nsuffix"
    tagged = inject_generation_tags(mock_tpl)
    assert "{%- generation %}" in tagged
    assert "{%- endgeneration %}" in tagged
    # Idempotent
    assert inject_generation_tags(tagged) == tagged
    # include_reasoning=True starts the mask right after <|Bot|> (before <think>/reasoning).
    tagged_full = inject_generation_tags(mock_tpl, include_reasoning=True)
    assert tagged_full.index("{%- generation %}") < tagged_full.index("</think>")
    assert inject_generation_tags(tagged_full, include_reasoning=True) == tagged_full

    assert_synthetic_data_path("/var/tmp/spark-rl-iteration1/pilot/expert/train_sft.jsonl")
    with pytest.raises(ValueError, match="officebench"):
        assert_synthetic_data_path("/tmp/benchmarks/officebench/tasks.jsonl")


def test_full_spark_param_estimator_and_gguf_size_gate(tmp_path: Path):
    full_cfg = SimpleNamespace(
        hidden_size=2048,
        intermediate_size=6656,
        num_hidden_layers=28,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=256,
        vocab_size=131072,
        tie_word_embeddings=True,
        headwise_attn_output_gate=True,
    )
    est_ffn_only = estimate_param_and_gguf_bytes(full_cfg, target_intermediate_size=4608, target_num_layers=28)
    assert 1_300_000_000 < est_ffn_only.pruned_params < 1_400_000_000
    assert est_ffn_only.passes_size_gate is True
    assert 800_000_000 < est_ffn_only.estimated_pruned_q4km_bytes < 950_000_000

    est_ffn_and_swa = estimate_param_and_gguf_bytes(full_cfg, target_intermediate_size=4608, target_num_layers=24)
    assert 1_150_000_000 < est_ffn_and_swa.pruned_params < 1_250_000_000
    assert est_ffn_and_swa.passes_size_gate is True
    assert 750_000_000 < est_ffn_and_swa.estimated_pruned_q4km_bytes < 850_000_000

    # Size gate enforcement
    small = tmp_path / "small.gguf"
    small.write_bytes(b"\x00" * 1024)
    gate_ok = enforce_gguf_size_gate(small, max_bytes_exclusive=2048)
    assert gate_ok["passes_size_gate"] is True
    assert gate_ok["gguf_bytes"] == 1024

    with pytest.raises(ValueError, match="size gate FAILED"):
        enforce_gguf_size_gate(small, max_bytes_exclusive=1024)


def test_compute_assistant_nll_and_server_cmd_and_modal_syntax():
    torch.manual_seed(99)
    cfg = TinySpark2_5Config(intermediate_size=256)
    model = TinySparkForCausalLM(cfg)
    encoded = [
        {
            "id": "syn-val-00",
            "input_ids": [1, 2, 3, 4, 5, 6, 7, 8],
            "assistant_mask": [0, 0, 0, 0, 1, 1, 1, 1],
        }
    ]
    res = compute_assistant_nll(model, encoded)
    assert res["assistant_tokens"] == 4
    assert res["tasks"] == 1
    assert math.isfinite(res["mean_nll"]) and res["mean_nll"] > 0

    # Cross-check exact manual masked CE
    with torch.no_grad():
        x = torch.tensor([encoded[0]["input_ids"]], dtype=torch.long)
        logits = model(input_ids=x).logits[0, :-1].float()
        targets = x[0, 1:]
        mask = torch.tensor(encoded[0]["assistant_mask"][1:], dtype=torch.bool)
        expected = F.cross_entropy(logits[mask], targets[mask], reduction="mean").item()
    assert math.isclose(res["mean_nll"], expected, rel_tol=1e-5, abs_tol=1e-5)

    cmd = build_llama_server_cmd("/vol/work/llama.cpp/build-cuda/bin/llama-server", "/tmp/pruned-Q4_K_M.gguf")
    assert "--jinja" in cmd
    assert "--gpu-layers" in cmd and "99" in cmd
    assert "--flash-attn" in cmd and "on" in cmd
    assert "--alias" in cmd and "spark-x2.6-1.7b" in cmd

    # Verify modal_prune.py & recover_and_export.py parse cleanly with zero syntax errors.
    for script_name in ("prune_spark.py", "recover_and_export.py", "modal_prune.py"):
        src = (Path(__file__).resolve().parent / script_name).read_text(encoding="utf-8")
        ast.parse(src, filename=script_name)


def _eval_ast_expr(node: ast.AST, env: dict[str, object]) -> object:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    raise AssertionError(f"Unsupported AST expression in decorator: {ast.dump(node)}")


def test_modal_prune_decorators_and_volume_sync():
    modal_path = Path(__file__).resolve().parent / "modal_prune.py"
    src = modal_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename="modal_prune.py")

    # Collect top-level constant assignments
    consts: dict[str, object] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if isinstance(stmt.value, ast.Constant):
                consts[stmt.targets[0].id] = stmt.value.value

    funcs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert "build_cuda_llama_server" in funcs
    assert "run_deep_pruning" in funcs
    assert "main" in funcs

    def get_modal_func_kwargs(fn: ast.FunctionDef) -> dict[str, object]:
        for dec in fn.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and dec.func.attr == "function"
            ):
                out: dict[str, object] = {}
                for kw in dec.keywords:
                    if kw.arg in ("gpu", "cpu", "memory", "timeout"):
                        out[kw.arg] = _eval_ast_expr(kw.value, consts)
                return out
        raise AssertionError(f"Missing @app.function decorator on {fn.name}")

    def has_attr_call(fn: ast.FunctionDef, obj_name: str, attr_name: str) -> bool:
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == obj_name
                and node.func.attr == attr_name
            ):
                return True
        return False

    # 1. CPU-only CUDA builder checks
    build_fn = funcs["build_cuda_llama_server"]
    build_kw = get_modal_func_kwargs(build_fn)
    assert build_kw.get("gpu") is None, "build_cuda_llama_server must be CPU-only (no gpu=)"
    assert isinstance(build_kw.get("cpu"), int) and build_kw["cpu"] >= 8
    assert isinstance(build_kw.get("memory"), int) and build_kw["memory"] >= 16384
    assert isinstance(build_kw.get("timeout"), int) and build_kw["timeout"] >= 1200
    assert has_attr_call(build_fn, "vol", "commit"), "build_cuda_llama_server must call vol.commit()"

    # 2. L4 runner checks
    run_fn = funcs["run_deep_pruning"]
    run_kw = get_modal_func_kwargs(run_fn)
    assert run_kw.get("gpu") == "L4"
    assert isinstance(run_kw.get("cpu"), int) and run_kw["cpu"] >= 4
    assert isinstance(run_kw.get("memory"), int) and run_kw["memory"] >= 16384
    assert isinstance(run_kw.get("timeout"), int) and run_kw["timeout"] >= 1200
    assert has_attr_call(run_fn, "vol", "reload"), "run_deep_pruning must call vol.reload()"
    assert has_attr_call(run_fn, "vol", "commit"), "run_deep_pruning must call vol.commit()"

    # Ensure L4 asset resolver never compiles with cmake/ninja
    resolver_src = ast.get_source_segment(src, funcs["_resolve_prebuilt_assets"]) or ""
    assert "cmake" not in resolver_src.lower()

    # 3. Local entrypoint runs build_cuda_llama_server.remote() before run_deep_pruning.remote()
    main_src = ast.get_source_segment(src, funcs["main"]) or ""
    idx_build = main_src.find("build_cuda_llama_server.remote(")
    idx_run = main_src.find("run_deep_pruning.remote(")
    assert 0 <= idx_build < idx_run, "main() must call build_cuda_llama_server.remote() before run_deep_pruning.remote()"


def test_modal_prune_stub_linker_safety_and_prebuilt_guard(monkeypatch, tmp_path: Path):
    import importlib
    import sys
    import types

    # Provide a lightweight modal stub so we can import and unit-test modal_prune helpers locally ($0).
    class _FakeImage:
        def __getattr__(self, _name):
            return lambda *a, **kw: self

    class _FakeApp:
        def __init__(self, _name):
            pass

        def function(self, *a, **kw):
            return lambda fn: fn

        def local_entrypoint(self, *a, **kw):
            return lambda fn: fn

    fake_modal = types.ModuleType("modal")
    fake_modal.App = _FakeApp  # type: ignore[attr-defined]
    fake_modal.Volume = SimpleNamespace(from_name=lambda *a, **kw: SimpleNamespace(reload=lambda: None, commit=lambda: None))  # type: ignore[attr-defined]
    fake_modal.Image = SimpleNamespace(from_registry=lambda *a, **kw: _FakeImage())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    sys.modules.pop("scripts.pruning.modal_prune", None)

    mp = importlib.import_module("scripts.pruning.modal_prune")

    # 1. CMake configure command must disable prebuilt UI, use link-time stubs, and NEVER set stub RPATH.
    stub_dir = "/tmp/cuda-link-stubs-unit"
    cmd = mp._build_cmake_configure_cmd(stub_dir)
    assert "-DCMAKE_CUDA_ARCHITECTURES=89" in cmd
    assert "-DCMAKE_SKIP_BUILD_RPATH=ON" in cmd
    assert "-DLLAMA_USE_PREBUILT_UI=OFF" in cmd
    assert "-DLLAMA_BUILD_UI=OFF" in cmd
    assert f"-L{stub_dir}" in cmd
    assert f"-Wl,-rpath-link,{stub_dir}" in cmd
    assert f"-Wl,-rpath-link,{mp.CUDA_STUBS_DIR}" in cmd
    assert f"-Wl,-rpath,{mp.CUDA_LIB_DIR} " in cmd
    assert f"-Wl,-rpath,{mp.CUDA_STUBS_DIR}" not in cmd
    assert f"-Wl,-rpath,{stub_dir}" not in cmd

    # 2. _clean_stale_ui_assets removes tools/ui/dist and .ui-stamp while preserving libggml-cuda.a & build.ninja.
    fake_build = tmp_path / "build-cuda"
    ui_dist_app = fake_build / "tools/ui/dist/_app"
    ui_dist_app.mkdir(parents=True)
    (ui_dist_app / "bundle.js").write_text("// stale prebuilt ui", encoding="utf-8")
    (fake_build / "tools/ui/.ui-stamp").write_text("stamp", encoding="utf-8")
    (fake_build / "tools/ui/.ui-embed.sha256").write_text("sha", encoding="utf-8")
    cuda_lib = fake_build / "ggml/src/ggml-cuda/libggml-cuda.a"
    cuda_lib.parent.mkdir(parents=True)
    cuda_lib.write_bytes(b"CUDA_ARCHIVE_BYTES")
    ninja_file = fake_build / "build.ninja"
    ninja_file.write_text("# ninja cache\n", encoding="utf-8")

    removed = mp._clean_stale_ui_assets(fake_build)
    assert not (fake_build / "tools/ui/dist").exists()
    assert not (fake_build / "tools/ui/.ui-stamp").exists()
    assert not (fake_build / "tools/ui/.ui-embed.sha256").exists()
    assert len(removed) == 3
    assert cuda_lib.is_file() and cuda_lib.read_bytes() == b"CUDA_ARCHIVE_BYTES"
    assert ninja_file.is_file()

    # 3. build_cuda_llama_server preserves build-cuda when cmake configure succeeds (only wipes if configure fails).
    src = (Path(__file__).resolve().parent / "modal_prune.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="modal_prune.py")
    build_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_cuda_llama_server")
    build_src = ast.get_source_segment(src, build_fn) or ""
    assert "_clean_stale_ui_assets(cuda_build)" in build_src
    idx_clean = build_src.find("_clean_stale_ui_assets(cuda_build)")
    idx_cfg = build_src.find("_sh(cfg_cmd")
    idx_build = build_src.find("_sh(build_cmd")
    assert 0 <= idx_clean < idx_cfg < idx_build
    # Ensure build_cmd runs OUTSIDE the try/except that wipes build-cuda on configure failure.
    try_nodes = [n for n in ast.walk(build_fn) if isinstance(n, ast.Try) and n.handlers]
    cfg_wipe_tries = [
        t for t in try_nodes
        if any("shutil.rmtree(cuda_build" in (ast.get_source_segment(src, h) or "") for h in t.handlers)
    ]
    assert len(cfg_wipe_tries) == 1
    assert "_sh(build_cmd" not in (ast.get_source_segment(src, cfg_wipe_tries[0]) or "")

    # 4. _sh exposes raised error tail (>= 40,000 chars) so CUDA-stub link errors are never truncated early.
    assert mp.DEFAULT_LOG_TAIL_CHARS >= 40000
    with pytest.raises(RuntimeError) as exc_info:
        mp._sh(
            f"{sys.executable} -c \"print('A' * 25000); print('CUDA_LINK_ERR_MARKER'); raise SystemExit(1)\""
        )
    err_text = str(exc_info.value)
    assert "CUDA_LINK_ERR_MARKER" in err_text
    assert len(err_text) > 25000

    # 5. _verify_no_stub_rpath accepts clean ELF + rejects stub RUNPATH or stub ldd resolution.
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    def _mock_sh_clean(c: str, **_kw) -> str:
        if c.startswith("readelf"):
            return " 0x000000000000001d (RUNPATH) Library runpath: [/usr/local/cuda/lib64]\n"
        return "\tlibcuda.so.1 => not found\n\tlibcudart.so.12 => /usr/local/cuda/lib64/libcudart.so.12\n"

    monkeypatch.setattr(mp, "_sh", _mock_sh_clean)
    res = mp._verify_no_stub_rpath(fake_bin)
    assert res["ldd_clean"] == "true"

    def _mock_sh_bad_rpath(c: str, **_kw) -> str:
        if c.startswith("readelf"):
            return " 0x000000000000001d (RUNPATH) Library runpath: [/usr/local/cuda/lib64/stubs]\n"
        return ""

    monkeypatch.setattr(mp, "_sh", _mock_sh_bad_rpath)
    with pytest.raises(RuntimeError, match="forbidden stub RPATH"):
        mp._verify_no_stub_rpath(fake_bin)

    # 6. _verify_l4_cuda_driver_linkage accepts real driver and rejects stubs or missing driver.
    monkeypatch.setattr(
        mp,
        "_sh",
        lambda *_a, **_kw: "\tlibcuda.so.1 => /usr/lib/x86_64-linux-gnu/libcuda.so.1 (0x00007f)\n",
    )
    mp._verify_l4_cuda_driver_linkage(fake_bin)

    monkeypatch.setattr(mp, "_sh", lambda *_a, **_kw: "\tlibcuda.so.1 => not found\n")
    with pytest.raises(RuntimeError, match="could not find real NVIDIA driver"):
        mp._verify_l4_cuda_driver_linkage(fake_bin)

    monkeypatch.setattr(mp, "_sh", lambda *_a, **_kw: "\tlibcuda.so.1 => /usr/local/cuda/lib64/stubs/libcuda.so\n")
    with pytest.raises(RuntimeError, match="resolved CUDA stubs"):
        mp._verify_l4_cuda_driver_linkage(fake_bin)

    # 7. _resolve_prebuilt_assets refuses to compile on L4 if binaries are missing.
    work = tmp_path / "work"
    (work / "base_hf").mkdir(parents=True)
    (work / "base_hf/config.json").write_text("{}", encoding="utf-8")
    (work / "llama.cpp").mkdir(parents=True)
    (work / "llama.cpp/convert_hf_to_gguf.py").write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Refusing to compile on L4 GPU"):
        mp._resolve_prebuilt_assets(work)


def test_train_val_zero_overlap_leakage_guard():
    # 1. Synthetic exact-duplicate leakage must fail strictly
    leaked_train = [
        {"id": "t0", "family": "invoice", "messages": [{"role": "assistant", "content": "Done. Delivered output/bill.xlsx."}]},
    ]
    leaked_val = [
        {"id": "v0", "family": "invoice", "messages": [{"role": "assistant", "content": "Done. Delivered output/bill.xlsx."}]},
    ]
    with pytest.raises(ValueError, match="exact_duplicate_assistant_turns=1"):
        check_train_val_leakage(leaked_train, leaked_val, strict=True)

    # 2. If the old pilot split exists on disk, verify the guard catches its 7 exact duplicates & family leak
    old_train_path = Path("/var/tmp/spark-rl-iteration1/pilot/expert/train_sft.jsonl")
    old_val_path = Path("/var/tmp/spark-rl-iteration1/pilot/expert/val_sft.jsonl")
    if old_train_path.is_file() and old_val_path.is_file():
        old_train = [json.loads(l) for l in old_train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        old_val = [json.loads(l) for l in old_val_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        old_report = check_train_val_leakage(old_train, old_val, strict=False)
        assert old_report["passed"] is False
        assert old_report["exact_duplicate_count"] == 7
        assert old_report["max_similarity"] == 1.0
        with pytest.raises(ValueError, match="leakage check FAILED"):
            check_train_val_leakage(old_train, old_val, strict=True)

        # New split must pass strictly with 0 exact dups, 0 near dups, and disjoint families
        new_split = build_non_overlapping_split(old_train_path, old_val_path)
        rep = new_split["leakage_report"]
        assert rep["passed"] is True
        assert rep["exact_duplicate_count"] == 0
        assert rep["near_duplicate_count"] == 0
        assert rep["family_overlap"] == []
        assert rep["max_similarity"] < 0.75
        assert set(TRAIN_FAMILIES).isdisjoint(set(HELD_OUT_FAMILIES))
        assert len(new_split["val_task_rows"]) == 4
        assert len(new_split["general_val_probes"]) == 12
        assert len(new_split["general_distill_rows"]) == 112

        # Deployment-mode split trains on all 8 families; general probes stay strictly held out.
        full_split = build_non_overlapping_split(old_train_path, old_val_path, train_all_families=True)
        assert len(full_split["train_task_rows"]) == 64
        assert len(full_split["val_task_rows"]) == 16
        assert len(full_split["general_distill_rows"]) == 112
        assert full_split["leakage_report"]["general_probe_strict_passed"] is True
        assert full_split["leakage_report"]["task_val_shares_training_templates"] is True
    else:
        # Always verify built-in general distillation corpus vs held-out general probes has zero leakage
        gen_rep = check_train_val_leakage(
            build_general_distillation_corpus(),
            build_held_out_general_probes(),
            strict=True,
        )
        assert gen_rep["passed"] is True
        assert gen_rep["exact_duplicate_count"] == 0

    # Expanded corpus must be large, unique, and leak-free even without the pilot files on disk
    corpus = build_general_distillation_corpus()
    assert len(corpus) == 112
    assert len({r["id"] for r in corpus}) == 112
    probe_rep = check_train_val_leakage(corpus, build_held_out_general_probes(), strict=True)
    assert probe_rep["passed"] is True
    assert probe_rep["max_similarity"] < 0.75
    for row in corpus:
        for msg in row["messages"]:
            content = msg.get("content") or ""
            assert "from json import json" not in content
            assert "load_dict(" not in content


def test_teacher_distillation_kl_loss_step_and_python_sanity():
    torch.manual_seed(42)
    teacher = TinySparkForCausalLM(TinySpark2_5Config(intermediate_size=512))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = TinySparkForCausalLM(TinySpark2_5Config(intermediate_size=256))
    student.train()

    ids = torch.randint(0, 256, (1, 20), dtype=torch.long)
    labels = ids.clone()
    labels[:, :10] = -100

    with torch.no_grad():
        # Scale teacher logits to simulate a sharp pretrained distribution (not uniform random init)
        t_logits = teacher(input_ids=ids).logits * 6.0

    # 1. Self-KL is ~0 and chunked KL matches full-sequence KL identically
    self_kl = chunked_kl_divergence(t_logits, t_logits, temperature=2.0, chunk_size=4)
    assert math.isclose(float(self_kl.item()), 0.0, abs_tol=1e-5)

    s_logits0 = student(input_ids=ids).logits
    kl_chunked = chunked_kl_divergence(s_logits0[:, :-1, :], t_logits[:, :-1, :], temperature=2.0, chunk_size=5)
    kl_full = chunked_kl_divergence(s_logits0[:, :-1, :], t_logits[:, :-1, :], temperature=2.0, chunk_size=64)
    assert torch.allclose(kl_chunked, kl_full, atol=1e-5)

    # 2. Gradient descent steps with compute_distill_step_loss strictly decrease pure KL and hybrid total loss
    opt = torch.optim.AdamW(student.parameters(), lr=2e-3)
    kl_losses = []
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        s_logits = student(input_ids=ids).logits
        loss, metrics = compute_distill_step_loss(
            s_logits, t_logits, labels=None, temperature=2.0, alpha_kl=1.0, chunk_size=6
        )
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        kl_losses.append(metrics["kl_loss"])
    assert kl_losses[-1] < kl_losses[0], f"Expected KL loss to decrease, got {kl_losses}"

    hybrid_loss, hybrid_metrics = compute_distill_step_loss(
        student(input_ids=ids).logits, t_logits, labels=labels, temperature=2.0, alpha_kl=0.85, chunk_size=6
    )
    assert torch.isfinite(hybrid_loss) and hybrid_metrics["ce_loss"] > 0.0

    # 3. Python sanity probe catches Attempt-3's exact broken import hallucination
    bad_code = "```python\nfrom json import json, load_dict\ndata = load_dict(json.load(open('inputs/metrics.json')))\n```"
    bad_res = check_python_sanity_output(bad_code)
    assert bad_res["passed"] is False
    assert "from json import json" in bad_res["reason"]

    good_code = (
        "```python\nimport json\nfrom pathlib import Path\n"
        "data = json.loads(Path('inputs/metrics.json').read_text())\n"
        "top = sorted(data, key=lambda d: (-d['cost'], d['team']))[:2]\n"
        "Path('output/top.json').write_text(json.dumps(top))\n```"
    )
    good_res = check_python_sanity_output(good_code)
    assert good_res["passed"] is True

    # Undefined-name regression (Attempt 10 SFT code used os/inputs without defining/importing them).
    undef = "```python\nimport json\nprint(os.getcwd())\nprint(inputs)\n```"
    undef_res = check_python_sanity_output(undef)
    assert undef_res["passed"] is False and undef_res["reason"].startswith("undefined_name:")
    from scripts.pruning.distill_data import find_undefined_names

    assert find_undefined_names("import json\nprint(json.dumps(payload))") == ["payload"]
    # Every code block in the general corpus/probes must be free of undefined names.
    from scripts.pruning.distill_data import build_held_out_general_probes, extract_python_block

    for row in build_general_distillation_corpus() + build_held_out_general_probes():
        for m in row["messages"]:
            if m["role"] == "assistant" and "```python" in (m.get("content") or ""):
                assert find_undefined_names(extract_python_block(m["content"])) == [], row["id"]


def test_python_runtime_health_gate_and_docx_coverage():
    import sys

    # Required modules must explicitly cover python-docx + section.py deps (typing_extensions, lxml) & skill runtime
    for mod in ("docx", "docx.oxml.section", "typing_extensions", "lxml.etree", "jsonschema", "duckdb", "openpyxl", "pptx", "pypdf", "pdfplumber"):
        assert mod in REQUIRED_RUNTIME_IMPORTS

    # Missing module must fail loudly before any benchmark starts
    with pytest.raises(RuntimeError, match="health gate FAILED"):
        verify_python_runtime(sys.executable, run_as_nobody=False, required_imports=("__definitely_missing_pkg_xyz__",))

    # Ensure modal_prune._ensure_harness_env invokes ensure_skill_python_venv(..., run_as_nobody=True)
    modal_src = (Path(__file__).resolve().parent / "modal_prune.py").read_text(encoding="utf-8")
    assert "ensure_skill_python_venv" in modal_src
    assert "run_as_nobody=True" in modal_src
    assert "/pilot/pruning/eval_suite.py" in modal_src
    assert "def run_benchmark_only" in modal_src
    assert "benchmark_only: bool = False" in modal_src

    # Regression for Attempt 4 nobody venv failure: PYTHONPATH is stripped and pip ignores /pkg packages.
    clean = clean_python_env({"PYTHONPATH": "/pkg", "PYTHONHOME": "/x", "PATH": "/usr/bin", "PYTHONNOUSERSITE": "0"})
    assert "PYTHONPATH" not in clean and "PYTHONHOME" not in clean
    assert clean["PYTHONNOUSERSITE"] == "1" and clean["PATH"] == "/usr/bin"
    es_src = (Path(__file__).resolve().parent / "eval_suite.py").read_text(encoding="utf-8")
    assert "--isolated" in es_src and "--ignore-installed" in es_src
    assert "-u" in es_src and "PYTHONPATH" in es_src
    # Regression for Attempt 5: Modal mounts loop_a at /pilot/loop_a, not the Mac /var/tmp path.
    assert "SPARK_LOOP_A_DIR" in es_src
    assert "SPARK_LOOP_A_DIR" in modal_src
    re_src = (Path(__file__).resolve().parent / "recover_and_export.py").read_text(encoding="utf-8")
    assert '"--loop-a-dir"' in re_src
    assert "timeout=180" in es_src

    # Real-SFT data path: modal SFT prefers train_real_sft.jsonl; builder covers all 8 families.
    assert "train_real_sft.jsonl" in modal_src and "val_real_sft.jsonl" in modal_src
    from scripts.pruning.build_real_sft import BUGGY_TRANSFORMS

    assert set(BUGGY_TRANSFORMS) == set(TRAIN_FAMILIES) | set(HELD_OUT_FAMILIES)

    # Colab/T4 runner: no Modal import, fp16 fallback on CUDA without bf16, bundled data paths.
    from scripts.pruning import colab_runner as cr
    from scripts.pruning.recover_and_export import select_compute_dtype

    cr_src = (Path(__file__).resolve().parent / "colab_runner.py").read_text(encoding="utf-8")
    assert "import modal" not in cr_src and "from modal" not in cr_src
    assert "precision_check" in cr_src and "select_compute_dtype" in cr_src
    assert select_compute_dtype() == torch.float32  # CPU fallback in local tests
    data_dir = Path(__file__).resolve().parent / "data"
    assert (data_dir / "train_sft.jsonl").is_file() and (data_dir / "train_real_sft.jsonl").is_file()
    resolved = cr.resolve_data_paths(data_dir, "sft")
    assert resolved["train_recovery"].name == "train_real_mixed_sft.jsonl"
    assert resolved["val_recovery"].name == "val_real_sft.jsonl"
    mixed_lines = [l for l in resolved["train_recovery"].read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(mixed_lines) == 184
    assert "build_held_out_general_probes" in (Path(__file__).resolve().parent / "recover_and_export.py").read_text(encoding="utf-8")
    assert "best_combined_nll" in (Path(__file__).resolve().parent / "recover_and_export.py").read_text(encoding="utf-8")
    parser = cr.build_parser()
    parsed = parser.parse_args(["run", "--work-dir", "/tmp/x", "--mode", "sft", "--precision-check"])
    assert parsed.mode == "sft" and parsed.precision_check is True
    # Mac admin benchmark: 12 new variants covering the 4 held-out families.
    from scripts.pruning import bench_mac_admin as bma
    assert len(bma.BENCH_SPECS) == 12
    assert {f for f, _ in bma.BENCH_SPECS} >= bma.HELD_OUT_FAMILIES
    assert bma._semantic_equal.__name__ == "_semantic_equal"
    from scripts.pruning import colab_bench as cb
    assert "build-t4" in Path("scripts/pruning/colab_bench.py").read_text()
    assert "--wall-ms" in Path("scripts/pruning/colab_bench.py").read_text()
    # Fixes from T4 check: precision-check-only implies check, T4 bf16 emulation rejected,
    # base/llama paths default outside Drive work-dir, data contains no personal username.
    assert "if args.precision_check_only:\n            args.precision_check = True" in cr_src
    assert "including_emulation=False" in (Path(__file__).resolve().parent / "prune_spark.py").read_text(encoding="utf-8")
    assert "including_emulation=False" in cr_src or "select_compute_dtype" in cr_src
    defaults = parser.parse_args(["run", "--work-dir", "/tmp/x"])
    assert defaults.base_hf == "/content/base_hf" and defaults.llama_dir == "/content/llama.cpp"
    from scripts.pruning.build_real_sft import _sanitize_paths

    assert _sanitize_paths("/Users/alice/Library/x.py") == "/home/user/Library/x.py"
    for name in ("train_real_sft.jsonl", "val_real_sft.jsonl"):
        text = (data_dir / name).read_text(encoding="utf-8")
        assert "teddyburtonburger" not in text
    assert "/home/user" in (data_dir / "train_real_sft.jsonl").read_text(encoding="utf-8")

    # Mac admin synthetic SFT data: 20 families (4 held out), >=96 CoT train (16 error-fix + distilled base), 44 val, +112 mixed.
    mac_train = data_dir / "train_mac_admin_sft.jsonl"
    mac_val = data_dir / "val_mac_admin_sft.jsonl"
    mac_mixed = data_dir / "train_mac_admin_mixed_sft.jsonl"
    assert mac_train.is_file() and mac_val.is_file() and mac_mixed.is_file()
    rows = [json.loads(l) for l in mac_train.read_text(encoding="utf-8").splitlines() if l.strip()]
    vrows = [json.loads(l) for l in mac_val.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) >= 96 and len({r["family"] for r in rows}) == 16
    assert sum(r["id"].endswith("-errorfix") for r in rows) == 16
    assert len(vrows) == 44
    assert len([l for l in mac_mixed.read_text(encoding="utf-8").splitlines() if l.strip()]) == len(rows) + 112

    def _asig(rec):
        return "\n".join(
            json.dumps(
                {"content": m.get("content") or "", "tool_calls": m.get("tool_calls") or [], "reasoning": m.get("reasoning_content") or ""},
                sort_keys=True,
                ensure_ascii=False,
            )
            for m in rec["messages"]
            if m.get("role") == "assistant"
        )

    train_prompts = {r["prompt"] for r in rows}
    val_prompts = {r["prompt"] for r in vrows}
    assert len(train_prompts) == len(rows) and len(val_prompts) == 44
    assert train_prompts.isdisjoint(val_prompts)
    assert {_asig(r) for r in rows}.isdisjoint({_asig(r) for r in vrows})
    assert len({_asig(r) for r in rows}) == len(rows)
    per_fam = Counter(r["family"] for r in rows if not r["id"].endswith("-errorfix"))
    assert min(per_fam.values()) >= 5
    held_out = {r["family"] for r in vrows} - {r["family"] for r in rows}
    assert held_out == {"plist_audit", "log_rotation", "broken_symlink_audit", "archive_by_month"}
    assert len({r["messages"][-1]["content"] for r in rows}) >= 80
    assert all("/private/var/folders" not in m["content"] for r in rows for m in r["messages"] if m["role"] == "system")
    assert "teddyburtonburger" not in mac_train.read_text(encoding="utf-8") + mac_val.read_text(encoding="utf-8")
    # Mixed files must carry the fixed general rows (undefined names removed), not stale copies.
    for name in ("train_mac_admin_mixed_sft.jsonl", "train_real_mixed_sft.jsonl"):
        mixed_rows = [json.loads(l) for l in (data_dir / name).read_text(encoding="utf-8").splitlines() if l.strip()]
        by_id = {r["id"]: r for r in mixed_rows}
        assert 'items = ["a", "b"' in by_id["distill2-py-12"]["messages"][2]["content"]
        assert 'payload = {"ok": True' in by_id["distill2-json-08"]["messages"][2]["content"]
        assert "items = [{'k': 'b'" in by_id["distill-ops-06"]["messages"][2]["content"]
    for r in rows[:5]:
        assert any(m.get("tool_calls") for m in r["messages"])
    override = cr.resolve_data_paths(data_dir, "sft", train_data=str(mac_mixed), val_data=str(mac_val))
    assert override["train_recovery"] == mac_mixed.resolve() and override["val_recovery"] == mac_val.resolve()
    parsed_override = parser.parse_args(
        ["run", "--work-dir", "/tmp/x", "--train-data", str(mac_mixed), "--val-data", str(mac_val)]
    )
    assert parsed_override.train_data == str(mac_mixed)
    # pip repair must use the venv's own python and pass --isolated --ignore-installed
    import subprocess as _subprocess

    calls = []
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(es, "verify_python_runtime", lambda *a, **kw: {"ok": True})
        monkeypatch.setattr(_subprocess, "run", lambda cmd, **kw: calls.append(cmd))
        es.ensure_skill_python_venv("/tmp/venv-fake", "/tmp/repo-fake", run_as_nobody=False)
        pip_calls = [c for c in calls if "pip" in c]
        assert pip_calls, f"expected pip install call, got {calls}"
        assert "--isolated" in pip_calls[-1] and "--ignore-installed" in pip_calls[-1]
        assert pip_calls[-1][0].endswith("/bin/python")
    finally:
        monkeypatch.undo()


def test_modal_cpu_ram_gpu_cost_accounting(monkeypatch):
    import importlib
    import sys
    import types

    class _FakeImage:
        def __getattr__(self, _name):
            return lambda *a, **kw: self

    class _FakeApp:
        def __init__(self, _name):
            pass

        def function(self, *a, **kw):
            return lambda fn: fn

        def local_entrypoint(self, *a, **kw):
            return lambda fn: fn

    fake_modal = types.ModuleType("modal")
    fake_modal.App = _FakeApp  # type: ignore[attr-defined]
    fake_modal.Volume = SimpleNamespace(from_name=lambda *a, **kw: SimpleNamespace(reload=lambda: None, commit=lambda: None))  # type: ignore[attr-defined]
    fake_modal.Image = SimpleNamespace(from_registry=lambda *a, **kw: _FakeImage())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    sys.modules.pop("scripts.pruning.modal_prune", None)
    mp = importlib.import_module("scripts.pruning.modal_prune")

    # CPU-only 16 vCPU + 32 GiB for 1 hour -> $0 GPU, >$1.00 CPU+RAM
    cpu_1h = mp.estimate_modal_cost_usd(3600, gpu=None, cpu=16, memory_mib=32768)
    assert cpu_1h["gpu_usd"] == 0.0
    assert math.isclose(cpu_1h["cpu_usd"] + cpu_1h["memory_usd"], cpu_1h["total_usd"], abs_tol=1e-3)
    assert 0.95 < cpu_1h["total_usd"] < 1.10

    # L4 + 8 vCPU + 32 GiB for 1 hour -> includes GPU ($0.80) + CPU ($0.3776) + RAM ($0.256) = ~$1.4336 (~1.79x GPU-only)
    l4_1h = mp.estimate_modal_cost_usd(3600, gpu="L4", cpu=8, memory_mib=32768)
    assert l4_1h["gpu_usd"] == 0.80
    assert l4_1h["cpu_usd"] > 0.35
    assert l4_1h["memory_usd"] > 0.20
    assert math.isclose(l4_1h["gpu_usd"] + l4_1h["cpu_usd"] + l4_1h["memory_usd"], l4_1h["total_usd"], abs_tol=1e-3)
    assert l4_1h["total_usd"] > 1.7 * l4_1h["gpu_usd"]

    with pytest.raises(ValueError):
        mp.estimate_modal_cost_usd(-10, gpu="L4", cpu=8, memory_mib=32768)
    with pytest.raises(ValueError):
        mp.estimate_modal_cost_usd(60, gpu="UNKNOWN_GPU", cpu=8, memory_mib=32768)


def test_colab_bench_cli_subparser_and_saved_server(tmp_path, monkeypatch):
    from scripts.pruning import colab_bench as cb

    # Regression for Bug 2: main() previously called r.parse_args() on the subparser, rejecting "run".
    parsed = cb.parse_args(
        [
            "run",
            "--work-dir",
            str(tmp_path / "work"),
            "--model",
            f"attempt11={tmp_path / 'a11.gguf'}",
            "--limit",
            "6",
            "--quantize-timeout",
            "1500",
        ]
    )
    assert parsed.cmd == "run"
    assert parsed.work_dir == str(tmp_path / "work")
    assert parsed.model == [f"attempt11={tmp_path / 'a11.gguf'}"]
    assert parsed.limit == 6
    assert parsed.quantize_timeout == 1500

    # Also accept flag-only invocation (no regression if someone omits the `run` subcommand).
    parsed_no_sub = cb.parse_args(["--work-dir", str(tmp_path / "work"), "--limit", "3"])
    assert parsed_no_sub.cmd == "run"
    assert parsed_no_sub.limit == 3
    assert parsed_no_sub.quantize_timeout >= 900

    # Verify main(["run", ...]) parses cleanly and reaches ensure_repo without argparse exit.
    reached: list[Path] = []
    monkeypatch.setattr(cb, "ensure_repo", lambda repo_dir, setup: (_ for _ in ()).throw(RuntimeError(f"reached:{repo_dir}:{setup}")))
    with pytest.raises(RuntimeError, match="reached:"):
        cb.main(["run", "--work-dir", str(tmp_path / "work"), "--repo-dir", str(tmp_path / "repo")])
    assert not reached

    # Saved llama-server binary skips cloning/building even when build=False.
    saved = tmp_path / "saved-llama-server"
    saved.write_text("#!/bin/sh\n", encoding="utf-8")
    assert cb.ensure_server(tmp_path / "missing-llama", build=False, server_bin=saved) == saved.resolve()
    with pytest.raises(FileNotFoundError, match="Saved llama-server binary missing"):
        cb.ensure_server(tmp_path / "missing-llama", build=False, server_bin=tmp_path / "nope")


def test_colab_bench_ensure_repo_without_ensurepip(tmp_path, monkeypatch):
    import hashlib
    import subprocess as _subprocess

    from scripts.pruning import colab_bench as cb

    # Source must never invoke bare `python -m venv <dir>` without `--without-pip`.
    src = (Path(__file__).resolve().parent / "colab_bench.py").read_text(encoding="utf-8")
    assert '["-m", "venv", str(' not in src
    assert '"-m", "venv", str(venv)' not in src
    assert "--without-pip" in src

    repo = tmp_path / "repo"
    (repo / "packages/core/src/engine").mkdir(parents=True)
    (repo / "packages/core/src/engine/engine.js").write_text("// stub\n", encoding="utf-8")
    (repo / "node_modules").mkdir()
    (repo / "resources/python").mkdir(parents=True)
    (repo / "resources/python/requirements.in").write_text("openpyxl>=3.1,<4\n", encoding="utf-8")
    lock_bytes = b"openpyxl==3.1.5\n"
    (repo / "resources/python/requirements.lock").write_bytes(lock_bytes)

    # Plant a partial/broken venv (simulating a previous failed ensurepip run that left bin/python behind).
    stale_py = repo / ".bench-venv/bin/python"
    stale_py.parent.mkdir(parents=True)
    stale_py.write_text("stale", encoding="utf-8")

    calls: list[list[str]] = []

    def fake_run(cmd, *, cwd=None, timeout=None, check=True, env=None):
        calls.append(list(cmd))
        if "-m" in cmd and "venv" in cmd:
            assert "--without-pip" in cmd, f"venv must pass --without-pip to avoid ensurepip: {cmd}"
            vdir = Path(cmd[-1])
            (vdir / "bin").mkdir(parents=True, exist_ok=True)
            (vdir / "bin/python").write_text("fresh", encoding="utf-8")
        return _subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(cb, "ensure_node", lambda: None)
    monkeypatch.setattr(cb, "run", fake_run)

    cb.ensure_repo(repo, setup=True)
    assert any("--without-pip" in c for c in calls), f"expected venv --without-pip call, got {calls}"
    pip_calls = [c for c in calls if "pip" in c and "--python" in c and "install" in c]
    assert pip_calls, f"expected host pip --python install call, got {calls}"
    assert stale_py.read_text(encoding="utf-8") == "fresh"
    assert (repo / ".bench-venv/.bench-venv-ready").is_file()
    marker = json.loads((repo / ".bench-venv/.sparkaceharness-lock.json").read_text(encoding="utf-8"))
    assert marker["sha256"] == hashlib.sha256(lock_bytes).hexdigest()

    # Re-running setup=True on a ready venv skips recreating/reinstalling.
    calls.clear()
    cb.ensure_repo(repo, setup=True)
    assert calls == []

    # Fallback path: if `venv --without-pip` fails and `uv` is unavailable, fall back to `virtualenv`.
    venv2 = tmp_path / "venv-fallback"
    fb_calls: list[list[str]] = []

    def fake_run_fallback(cmd, *, cwd=None, timeout=None, check=True, env=None):
        fb_calls.append(list(cmd))
        if "-m" in cmd and "venv" in cmd:
            return _subprocess.CompletedProcess(cmd, 1)
        if "-m" in cmd and "virtualenv" in cmd and "--version" in cmd:
            return _subprocess.CompletedProcess(cmd, 1)
        if "-m" in cmd and "virtualenv" in cmd and "-p" in cmd:
            vdir = Path(cmd[-1])
            (vdir / "bin").mkdir(parents=True, exist_ok=True)
            (vdir / "bin/python").write_text("ve-py", encoding="utf-8")
        return _subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(cb, "run", fake_run_fallback)
    monkeypatch.setattr(cb.shutil, "which", lambda _name: None)
    cb.ensure_bench_venv(venv2, repo)
    assert any("virtualenv" in c and "install" in c for c in fb_calls), f"expected virtualenv install, got {fb_calls}"
    assert any("-m" in c and "virtualenv" in c and "-p" in c for c in fb_calls), f"expected virtualenv create, got {fb_calls}"
    assert any(c[0].endswith("/bin/python") and "pip" in c and "install" in c for c in fb_calls)


def test_export_gguf_quantize_timeout_configurable_and_adequate(tmp_path, monkeypatch):
    import inspect
    import subprocess as _subprocess

    from scripts.pruning import colab_bench as cb
    from scripts.pruning import recover_and_export as re_mod

    sig = inspect.signature(re_mod.export_gguf)
    assert "quantize_timeout" in sig.parameters
    assert sig.parameters["quantize_timeout"].default >= 900

    hf_dir = tmp_path / "hf"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(
        json.dumps({"intermediate_size": 5632, "num_hidden_layers": 2, "layer_types": ["sliding_attention", "full_attention"]}),
        encoding="utf-8",
    )
    llama_dir = tmp_path / "llama"
    (llama_dir / "build/bin").mkdir(parents=True)
    (llama_dir / "convert_hf_to_gguf.py").write_text("# stub\n", encoding="utf-8")
    qbin = llama_dir / "build/bin/llama-quantize"
    qbin.write_text("#!/bin/sh\n", encoding="utf-8")
    out_gguf = tmp_path / "out/base-Q4_K_M.gguf"

    seen: list[tuple[list[str], int | None]] = []

    def fake_run_cmd(cmd, *, cwd=None, timeout=None, check=True, env=None):
        seen.append((list(cmd), timeout))
        if str(qbin) == str(cmd[0]):
            Path(cmd[2]).write_bytes(b"GGUF" + b"\x00" * 32)
        return _subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(re_mod, "run_cmd", fake_run_cmd)
    info = re_mod.export_gguf(
        hf_dir=hf_dir,
        llama_dir=llama_dir,
        gguf_out=out_gguf,
        llama_quantize_bin=qbin,
        enforce_size_gate=False,
        quantize_timeout=1800,
    )
    q_calls = [(c, t) for c, t in seen if str(qbin) == str(c[0])]
    assert len(q_calls) == 1 and q_calls[0][1] == 1800
    assert info["gguf_bytes"] == 36

    # colab_bench.ensure_base_gguf forwards quantize_timeout to export_gguf.
    forwarded: list[int | None] = []
    monkeypatch.setattr(
        "scripts.pruning.colab_runner.ensure_base_hf",
        lambda base_hf, download: hf_dir,
    )
    monkeypatch.setattr(
        "scripts.pruning.colab_runner.ensure_quantize_binary",
        lambda llama_d, build: qbin,
    )
    monkeypatch.setattr(
        re_mod,
        "export_gguf",
        lambda **kw: (forwarded.append(kw.get("quantize_timeout")), Path(kw["gguf_out"]).write_bytes(b"GGUF"))[0] or {},
    )
    work2 = tmp_path / "work2"
    work2.mkdir()
    cb.ensure_base_gguf(work2, hf_dir, llama_dir, download=False, build_quantize=False, quantize_timeout=1500)
    assert forwarded == [1500]


def test_bench_mac_admin_trace_dump_verifier_diff_and_timeout_salvage(tmp_path, monkeypatch):
    import subprocess as _subprocess

    from scripts.pruning import bench_mac_admin as bma

    # Verify bench_bridge.mjs captures native kernel sessions/conversation.jsonl and gateway warnings.
    bridge_src = (Path(__file__).resolve().parent / "bench_bridge.mjs").read_text(encoding="utf-8")
    assert "conversation.jsonl" in bridge_src
    assert "sessionEntries" in bridge_src
    assert "gatewayWarnings" in bridge_src

    spec = bma.build_task("json_merge", 500)
    try:
        # 1) Fake bridge that writes a wrong merged JSON, omits conflicts JSON, and emits full sessionEntries.
        fake_bridge = tmp_path / "fake_bridge.mjs"
        fake_bridge.write_text(
            """
import fs from 'node:fs';
import path from 'node:path';
const [ws, prompt, record] = process.argv.slice(2);
const expectedKeys = Object.keys(JSON.parse(process.env.FAKE_EXPECTED_FILES));
const firstOut = expectedKeys[0];
fs.writeFileSync(path.join(ws, firstOut), JSON.stringify({ wrong: true }) + '\\n');
const payload = {
  status: 'ok',
  error: null,
  conversationId: '00000000-0000-4000-8000-000000000001',
  limits: { wallMs: 180000, steps: 35, tokens: 300000 },
  runFinished: { type: 'run.finished', runId: 'r1' },
  phases: [{ phase: 'model', detail: null }],
  interactions: [],
  gatewayWarnings: ['[gateway] test warning'],
  messages: [{ id: 'm1', role: 'assistant', parts: [{ type: 'text', text: 'done' }] }],
  sessionEntries: [
    {
      type: 'message',
      timestamp: 1000,
      message: {
        role: 'assistant',
        stopReason: 'toolUse',
        usage: { input: 100, output: 25, cacheRead: 10, cacheWrite: 0, totalTokens: 135 },
        content: [
          { type: 'thinking', thinking: 'inspect files' },
          { type: 'toolCall', id: 'tc1', name: 'bash', arguments: { command: 'ls inputs' } },
        ],
      },
    },
    {
      type: 'message',
      timestamp: 1001,
      message: {
        role: 'toolResult',
        toolCallId: 'tc1',
        toolName: 'bash',
        isError: true,
        content: [{ type: 'text', text: 'ls: missing' }],
      },
    },
    {
      type: 'compaction',
      id: 'cmp1',
      tokensBefore: 24000,
      firstKeptEntryId: 'e1',
      summary: 'compacted summary',
    },
    {
      type: 'message',
      timestamp: 1002,
      message: {
        role: 'assistant',
        stopReason: 'stop',
        usage: { input: 150, output: 15, cacheRead: 50, cacheWrite: 0, totalTokens: 215 },
        content: [{ type: 'text', text: 'Finished task.' }],
      },
    },
  ],
};
fs.writeFileSync(record, JSON.stringify(payload));
""".strip() + "\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("FAKE_EXPECTED_FILES", json.dumps({k: True for k in sorted(spec["expected"])}))

        # Opt-in check: without trace_dir, no trace_path is emitted.
        row_no_trace = bma.run_task(
            spec,
            "base",
            bridge_path=fake_bridge,
            wall_ms=180000,
            max_steps=35,
            timeout=30,
        )
        assert "trace_path" not in row_no_trace
        assert row_no_trace["steps"] == 2
        assert row_no_trace["tool_calls"] == 1
        assert row_no_trace["tool_errors"] == 1
        assert row_no_trace["stop_reasons"] == ["toolUse", "stop"]

        # With trace_dir, writes full structured trace + verifier diffs.
        trace_dir = tmp_path / "traces"
        row = bma.run_task(
            spec,
            "attempt11",
            bridge_path=fake_bridge,
            wall_ms=180000,
            max_steps=35,
            timeout=30,
            trace_dir=trace_dir,
        )
        assert row["passed"] is False
        trace_file = Path(row["trace_path"])
        assert trace_file.is_file()
        assert trace_file.parent == trace_dir / "attempt11"
        tr = json.loads(trace_file.read_text(encoding="utf-8"))
        assert tr["summary"]["step_count"] == 2
        assert tr["summary"]["tool_call_count"] == 1
        assert tr["summary"]["tool_error_count"] == 1
        assert tr["summary"]["compaction_count"] == 1
        assert tr["summary"]["stop_reasons"] == ["toolUse", "stop"]
        assert tr["summary"]["token_totals"] == {"input": 250, "output": 40, "cache_read": 60, "cache_write": 0, "total": 350}
        assert tr["steps"][0]["thinking"] == "inspect files"
        assert tr["steps"][0]["tool_calls"][0]["result"]["is_error"] is True
        assert tr["gateway_warnings"] == ["[gateway] test warning"]
        exp_keys = sorted(spec["expected"].keys())
        assert tr["verifier"]["diffs"][exp_keys[0]]["status"] == "wrong"
        assert "--- expected/" in tr["verifier"]["diffs"][exp_keys[0]]["diff"]
        assert tr["verifier"]["diffs"][exp_keys[1]]["status"] == "missing"

        # 2) Timeout salvage: bridge writes live kernel session jsonl then hangs past timeout.
        hang_bridge = tmp_path / "hang_bridge.mjs"
        hang_bridge.write_text(
            """
import fs from 'node:fs';
import path from 'node:path';
const [ws] = process.argv.slice(2);
const sdir = path.join(ws, '..', 'runtime-data', 'conversations', '00000000-0000-4000-8000-000000000002', 'sessions');
fs.mkdirSync(sdir, { recursive: true });
fs.writeFileSync(
  path.join(sdir, 'conversation.jsonl'),
  JSON.stringify({
    type: 'message',
    message: { role: 'assistant', stopReason: 'length', usage: { input: 20, output: 10 }, content: [{ type: 'thinking', thinking: 'looping...' }] },
  }) + '\\n',
);
setTimeout(() => {}, 60000);
""".strip() + "\n",
            encoding="utf-8",
        )
        row_to = bma.run_task(
            spec,
            "attempt11",
            bridge_path=hang_bridge,
            wall_ms=1000,
            max_steps=5,
            timeout=1,
            trace_dir=trace_dir / "timeout-case",
        )
        assert row_to["status"] == "timeout"
        tr_to = json.loads(Path(row_to["trace_path"]).read_text(encoding="utf-8"))
        assert tr_to["summary"]["step_count"] == 1
        assert tr_to["summary"]["stop_reasons"] == ["length"]
        assert tr_to["steps"][0]["thinking"] == "looping..."
    finally:
        shutil.rmtree(spec["ref_root"], ignore_errors=True)


def test_colab_bench_libcuda_fallback_and_trace_dir_passthrough(tmp_path, monkeypatch):
    import os as _os
    import subprocess as _subprocess

    from scripts.pruning import colab_bench as cb

    # 1) When libcuda.so.1 exists without libcuda.so, prepare_cuda_driver_cmake_env creates a symlink dir
    #    and prepends it to CMAKE_LIBRARY_PATH while preserving prior entries.
    drv_dir = tmp_path / "drv"
    drv_dir.mkdir()
    so1 = drv_dir / "libcuda.so.1"
    so1.write_bytes(b"ELF")
    env, tmp_dir = cb.prepare_cuda_driver_cmake_env(
        {"CMAKE_LIBRARY_PATH": "/existing/lib"},
        driver_dirs=[drv_dir],
        stub_patterns=[],
    )
    try:
        assert tmp_dir is not None and tmp_dir.is_dir()
        link = tmp_dir / "libcuda.so"
        assert link.is_symlink() and Path(_os.readlink(link)) == so1
        assert env["CMAKE_LIBRARY_PATH"] == f"{tmp_dir}{_os.pathsep}/existing/lib"
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # 2) When libcuda.so already exists, no temp dir is created.
    (drv_dir / "libcuda.so").write_bytes(b"ELF")
    env2, tmp_dir2 = cb.prepare_cuda_driver_cmake_env(
        {"CMAKE_LIBRARY_PATH": "/existing/lib"},
        driver_dirs=[drv_dir],
        stub_patterns=[],
    )
    assert tmp_dir2 is None
    assert env2["CMAKE_LIBRARY_PATH"] == "/existing/lib"

    # 3) ensure_server passes cmake_env to cmake configure & build and cleans up temp symlink dir afterwards.
    llama_dir = tmp_path / "llama"
    llama_dir.mkdir()
    (llama_dir / "convert_hf_to_gguf.py").write_text("# stub\n", encoding="utf-8")
    drv_only_so1 = tmp_path / "drv_cuda13"
    drv_only_so1.mkdir()
    (drv_only_so1 / "libcuda.so.1").write_bytes(b"ELF")
    monkeypatch.setattr(cb, "DEFAULT_CUDA_DRIVER_DIRS", (str(drv_only_so1),))
    monkeypatch.setattr(cb, "DEFAULT_CUDA_STUB_PATTERNS", ())
    monkeypatch.delenv("CMAKE_LIBRARY_PATH", raising=False)

    seen_cmake: list[tuple[list[str], str | None, bool]] = []

    def fake_run(cmd, *, cwd=None, timeout=None, check=True, env=None):
        clp = env.get("CMAKE_LIBRARY_PATH") if env else None
        has_link = bool(clp and (Path(clp.split(_os.pathsep)[0]) / "libcuda.so").is_symlink())
        seen_cmake.append((list(cmd), clp, has_link))
        if "--build" in cmd:
            srv = llama_dir / "build-t4/bin/llama-server"
            srv.parent.mkdir(parents=True, exist_ok=True)
            srv.write_text("#!/bin/sh\n", encoding="utf-8")
        return _subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(cb, "run", fake_run)
    srv = cb.ensure_server(llama_dir, build=True)
    assert srv.is_file()
    assert len(seen_cmake) == 2
    assert all(has_link for _, _, has_link in seen_cmake), f"cmake must see libcuda.so symlink: {seen_cmake}"
    created_tmp = Path(seen_cmake[0][1].split(_os.pathsep)[0])
    assert not created_tmp.exists(), "temp libcuda symlink dir must be cleaned up after build"

    # 4) --trace-dir parses and is forwarded by colab_bench.py to bench_mac_admin.py.
    parsed = cb.parse_args(["run", "--work-dir", str(tmp_path / "w"), "--trace-dir", str(tmp_path / "tr")])
    assert parsed.trace_dir == str(tmp_path / "tr")
    cb_src = (Path(__file__).resolve().parent / "colab_bench.py").read_text(encoding="utf-8")
    assert '"--trace-dir"' in cb_src


def test_cot_hygiene_guard_and_custom_kl_split_and_colab_runner_flags(tmp_path):
    from scripts.pruning import colab_runner as cr
    from scripts.pruning.distill_data import build_non_overlapping_split, check_cot_hygiene_output

    # 1) CoT hygiene guard catches all Attempt 11 failure modes and accepts clean CoT.
    good_think = (
        "Let me diagnose why len(cfg.get('overrides')) raises TypeError. When the key 'overrides' is "
        "missing or mapped to null, dict.get returns None, and calling len(None) fails. Instead of "
        "retrying the same script, I should default to an empty list via (cfg.get('overrides') or []) "
        "and verify the merged JSON file before reporting."
    )
    ok_res = check_cot_hygiene_output(f"{good_think}\n</think>\nUse `(cfg.get('overrides') or [])` and verify output.")
    assert ok_res["passed"] is True, ok_res

    bad_collapsed = check_cot_hygiene_output("I will fix it.\n</think>\nFixed.")
    assert bad_collapsed["passed"] is False and bad_collapsed["reason"].startswith("collapsed_cot:")

    bad_unclosed = check_cot_hygiene_output(good_think + " still thinking without closing tag")
    assert bad_unclosed["passed"] is False and bad_unclosed["reason"] == "missing_closing_think_tag"

    bad_leak = check_cot_hygiene_output(f"{good_think}\n</think>\nAnswer </think> leaked")
    assert bad_leak["passed"] is False and bad_leak["reason"].startswith("leaked_extra_think_tag:")

    bad_tool_in_think = check_cot_hygiene_output(f"{good_think} <tool_call>bash</tool_call>\n</think>\nDone.")
    assert bad_tool_in_think["passed"] is False and bad_tool_in_think["reason"] == "tool_call_inside_think"

    bad_echo = check_cot_hygiene_output(f"{good_think}\n</think>\n{good_think}")
    assert bad_echo["passed"] is False and bad_echo["reason"] == "think_equals_text_echo"

    # 2) build_non_overlapping_split supports custom Mac-admin datasets without losing rows or duplicating general rows.
    tr_path = tmp_path / "train_mac.jsonl"
    va_path = tmp_path / "val_mac.jsonl"
    tr_rows = [
        {
            "id": "mac-csv_cleanup-100",
            "family": "csv_cleanup",
            "split": "train",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "clean inputs/a.csv"},
                {
                    "role": "assistant",
                    "reasoning_content": "Inspect inputs/a.csv, normalize emails, and deduplicate.",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": {"command": "head -n 5 inputs/a.csv"}}}],
                    "content": "Deduplicated 7 CSV rows into 6 lowercase unique email records in output/cleaned.csv and wrote output/counts.json.",
                },
            ],
        },
        {
            "id": "distill-dup-check",
            "family": "general_distill",
            "split": "train_distill",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "general q"},
                {"role": "assistant", "content": "general a"},
            ],
        },
    ]
    va_rows = [
        {
            "id": "mac-csv_cleanup-300",
            "family": "csv_cleanup",
            "split": "val",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "clean inputs/other_contacts.csv"},
                {
                    "role": "assistant",
                    "reasoning_content": "Check contacts headers and lowercase email deduplication.",
                    "content": "Normalized inputs/other_contacts.csv into output/deduped.csv with 5 unique addresses.",
                },
            ],
        },
        {
            "id": "mac-plist_audit-400",
            "family": "plist_audit",
            "split": "val",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "parse plists in inputs/agents"},
                {
                    "role": "assistant",
                    "reasoning_content": "Parse XML LaunchAgent property lists using Python plistlib.",
                    "tool_calls": [{"id": "c9", "type": "function", "function": {"name": "bash", "arguments": {"command": "python3 -c 'import plistlib; print(1)'"}}}],
                    "content": "Parsed 3 LaunchAgent property lists from inputs/agents and wrote label and ProgramArguments metadata to output/agents.json.",
                },
            ],
        },
    ]
    tr_path.write_text("".join(json.dumps(r) + "\n" for r in tr_rows), encoding="utf-8")
    va_path.write_text("".join(json.dumps(r) + "\n" for r in va_rows), encoding="utf-8")

    split_strict = build_non_overlapping_split(tr_path, va_path, train_all_families=False)
    assert len(split_strict["train_task_rows"]) == 1
    assert [r["family"] for r in split_strict["val_task_rows"]] == ["plist_audit"]
    assert split_strict["leakage_report"]["passed"] is True
    assert split_strict["leakage_report"]["custom_dataset"] is True

    split_all = build_non_overlapping_split(tr_path, va_path, train_all_families=True)
    assert len(split_all["train_task_rows"]) == 1
    assert len(split_all["val_task_rows"]) == 2
    assert split_all["leakage_report"]["exact_duplicate_count"] == 0
    assert split_all["leakage_report"]["general_probe_strict_passed"] is True

    # 3) colab_runner passes --train-data/--val-data and Attempt 12 SFT+KL flags to recover_kl_distill.
    parsed = cr.build_parser().parse_args([
        "run",
        "--work-dir", str(tmp_path / "work"),
        "--mode", "kl_distill",
        "--train-data", str(tr_path),
        "--val-data", str(va_path),
        "--alpha-kl-task", "0.80",
        "--min-cot-chars", "140",
        "--llama-quantize", "/tmp/llama-quantize",
    ])
    assert parsed.mode == "kl_distill"
    assert parsed.alpha_kl_task == 0.80
    assert parsed.min_cot_chars == 140
    assert parsed.llama_quantize == "/tmp/llama-quantize"
    cr_src = (Path(__file__).resolve().parent / "colab_runner.py").read_text(encoding="utf-8")
    assert 'train_data=paths["train_recovery"]' in cr_src
    assert 'val_data=paths["val_recovery"]' in cr_src


def test_mac_admin_prompt_contracts_fail_old_and_pass_fixed(tmp_path):
    import random as _random

    from scripts.pruning import bench_mac_admin as bma
    from scripts.pruning import build_mac_admin_sft as bms

    # 1) Regression: exact old underspecified prompts from commit 146c8d5 / TRACE_AUDIT_REPORT.md MUST fail.
    old_underspecified_prompts = {
        "organize_downloads": (
            "Sort the files in inputs/inbox_332x by type: copy them into output/by_type/documents, images, "
            "archives, code, media, or other, and write output/index.json mapping each source path to its destination. Never modify inputs/."
        ),
        "csv_cleanup": (
            "Deduplicate inputs/leads.csv by lowercased email keeping first occurrence, sort by email, and save "
            "output/cleaned.csv and row-count JSON output/counts.json. Never modify inputs/."
        ),
        "json_merge": (
            "Combine the JSON files in inputs/conf_wivn (sorted, later wins) into output/merged_pg2.json, and "
            "record conflicting overrides in output/conflicts_7f0.json. Never modify inputs/."
        ),
        "search_content": (
            "Find every line with FIXME under inputs/texts_56 and save structured JSON matches to output/hits.json. Never modify inputs/."
        ),
        "log_rotation": (
            "Split inputs/logs/app.log so the newest 60 lines go to output/app.log and older lines to output/app.log.1; "
            "save counts as JSON in output/rotate_report.json. Never modify inputs/."
        ),
        "broken_symlink_audit": (
            "Audit symlinks under inputs/links and save every dangling/broken link path as sorted JSON in output/broken_symlinks.json. Never modify inputs/."
        ),
        "large_files_report": (
            "List files in inputs/tree of size >= 500000 bytes in output/large_files.md as Markdown bullets sorted largest first. Never modify inputs/."
        ),
        "disk_usage_report": (
            "Measure each direct subfolder of inputs/data recursively and list them largest-first in output/usage_abc.md as Markdown bullets. Never modify inputs/."
        ),
        "permissions_audit": (
            "Report executable and world-writable flags for every file in inputs/scripts as JSON in output/permissions.json. Never modify inputs/."
        ),
        "archive_old_files": (
            "Archive old files from inputs/oldfiles older than 2026-01-01: copy them to output/archive/ and save a JSON manifest to output/archive_manifest.json. Never modify inputs/."
        ),
        "zip_backup": (
            "Zip inputs/notes into output/notes_backup.zip and save a SHA-256 checksum map as output/checksums.json. Never modify inputs/."
        ),
        "plist_audit": (
            "Summarize the LaunchAgent plists in inputs/LaunchAgents as JSON in output/plist_summary.json with file, label and program keys. Never modify inputs/."
        ),
        "system_info_report": (
            "Write output/system_info_abc.md containing a short Mac system report covering OS, Architecture, Memory using safe read-only commands."
        ),
    }
    for fam, old_prompt in old_underspecified_prompts.items():
        missing = bms.check_prompt_contract(fam, old_prompt)
        assert missing, f"Old underspecified prompt for {fam} should fail contract check!"

    # 2) Every prompt variant (0 and 1) of ALL 20 builders must pass check_prompt_contract.
    for fam, builder in bms.BUILDERS.items():
        seen_prompts: set[str] = set()
        for seed in range(1, 20):
            ws = tmp_path / f"{fam}_{seed}"
            (ws / "inputs").mkdir(parents=True)
            (ws / "output").mkdir(parents=True)
            task = builder(ws, _random.Random(seed))
            missing = bms.check_prompt_contract(fam, task["prompt"])
            assert missing == [], f"{fam} seed={seed} missing contract phrases: {missing}\nprompt={task['prompt']}"
            seen_prompts.add(task["prompt"].split("inputs/")[0])
        assert len(seen_prompts) >= 1

    # 3) All 12 benchmark specs in bench_mac_admin.py pass contract check and build valid expected outputs.
    for fam, seed in bma.BENCH_SPECS:
        spec = bma.build_task(fam, seed)
        try:
            body = spec["prompt"].split("\n", 1)[1]
            missing = bms.check_prompt_contract(fam, body)
            assert missing == [], f"BENCH_SPEC {fam}-{seed} missing contract phrases: {missing}"
            assert spec["expected"], f"BENCH_SPEC {fam}-{seed} produced no expected outputs"
        finally:
            shutil.rmtree(spec["ref_root"], ignore_errors=True)


def test_attempt12_mac_admin_dataset_hygiene_and_cot_stats():
    from scripts.pruning import build_mac_admin_sft as bms
    from scripts.pruning.distill_data import build_non_overlapping_split

    data_dir = Path(__file__).resolve().parent / "data"
    train_path = data_dir / "train_mac_admin_sft.jsonl"
    val_path = data_dir / "val_mac_admin_sft.jsonl"
    mixed_path = data_dir / "train_mac_admin_mixed_sft.jsonl"
    report_path = data_dir / "mac_admin_data_report.json"

    train = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    val = [json.loads(l) for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    mixed = [json.loads(l) for l in mixed_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    report = json.loads(report_path.read_text(encoding="utf-8"))

    trained_families = [f for f in bms.BUILDERS if f not in bms.HELD_OUT_FAMILIES]
    checked = bms.validate_split(train, val, trained_families)
    assert checked["train_val_prompt_overlap"] == 0
    assert checked["train_val_assistant_overlap"] == 0
    assert checked["personal_path_hits"] == 0
    assert checked["think_tag_leaks"] == 0
    assert checked["think_equals_text_count"] == 0
    assert checked["identical_retry_count"] == 0
    assert checked["ast_syntax_errors"] == 0
    assert checked["undefined_name_errors"] == 0

    # CoT must not be collapsed (Attempt 11 had mean 15.1 / median 10.0 reasoning tokens).
    assert checked["train_reasoning_tokens_per_turn"]["mean"] >= 100.0
    assert checked["train_reasoning_tokens_per_turn"]["median"] >= 90.0
    assert checked["train_total_assistant_tokens_per_turn"]["mean"] >= 200.0

    # Realistic error-fix coverage across all 16 trained families + clean distilled Base trace(s).
    err_rows = [r for r in train if r["id"].endswith("-errorfix")]
    assert len(err_rows) == len(trained_families)
    distilled_rows = [r for r in train if r.get("source") == "distilled_base_m5"]
    assert len(distilled_rows) >= 1
    for dr in distilled_rows:
        assert dr["family"] not in bms.HELD_OUT_FAMILIES
        assert int(dr["id"].rsplit("-", 1)[-1]) < 300

    # Balanced mix with 112 general rows and zero-leakage compatibility with KL distillation split.
    assert len(mixed) == len(train) + 112
    assert report["train_rows"] == len(train)
    assert report["val_rows"] == len(val)
    split_strict = build_non_overlapping_split(train_path, val_path, train_all_families=False)
    assert split_strict["leakage_report"]["passed"] is True
    assert len(split_strict["val_task_rows"]) == 12
    split_all = build_non_overlapping_split(train_path, val_path, train_all_families=True)
    assert split_all["leakage_report"]["exact_duplicate_count"] == 0
    assert split_all["leakage_report"]["general_probe_strict_passed"] is True


def test_single_device_map_pins_gpu0_and_no_auto_device_map_remains(tmp_path, monkeypatch):
    import re as _re
    import sys
    import types

    from scripts.pruning import colab_runner as cr
    from scripts.pruning import prune_spark as ps
    from scripts.pruning import recover_and_export as re_mod

    # 1) Static regression guard: ZERO device_map="auto" anywhere in scripts/pruning/*.py (outside tests).
    pruning_dir = Path(__file__).resolve().parent
    auto_re = _re.compile(r"""(?:device_map\s*=|["']device_map["']\s*:)\s*["']auto["']""")
    offenders: list[str] = []
    for py_file in sorted(pruning_dir.glob("*.py")):
        if py_file.name == "test_pruning.py":
            continue
        for lineno, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), start=1):
            if auto_re.search(line):
                offenders.append(f"{py_file.name}:{lineno}: {line.strip()}")
    assert offenders == [], f"Found forbidden device_map='auto' in pruning scripts: {offenders}"

    # 2) single_device_map pins to {"": 0} on CUDA (never "auto") and "cpu" on CPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert ps.single_device_map() == {"": 0}
    assert ps.single_device_map(1) == {"": 1}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert ps.single_device_map() == "cpu"

    # 3) Behavioral regression: every loader (precision_check, prune_spark, val-NLL loaders) passes {"": 0} on CUDA.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "Tesla T4")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **_kw: False)

    seen_device_maps: list[tuple[str, object]] = []

    class _StopAfterLoad(RuntimeError):
        pass

    class _FakeAutoModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            seen_device_maps.append((str(path), kwargs.get("device_map")))
            raise _StopAfterLoad("captured_device_map")

    class _FakeAutoTok:
        @classmethod
        def from_pretrained(cls, _path, **_kwargs):
            return SimpleNamespace(chat_template="x", eos_token_id=1)

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForCausalLM = _FakeAutoModel  # type: ignore[attr-defined]
    fake_tf.AutoTokenizer = _FakeAutoTok  # type: ignore[attr-defined]
    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = object  # type: ignore[attr-defined]
    fake_peft.get_peft_model = lambda m, _c: m  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    dummy_data = tmp_path / "train_sft.jsonl"
    dummy_data.write_text('{"id":"r0","messages":[]}\n', encoding="utf-8")

    # a) colab_runner.precision_check
    with pytest.raises(_StopAfterLoad):
        cr.precision_check(tmp_path / "base_prec", dummy_data)
    # b) prune_spark.run_pruning_pipeline
    with pytest.raises(_StopAfterLoad):
        ps.run_pruning_pipeline(tmp_path / "base_prune", dummy_data, tmp_path / "out_prune")
    # c) recover_and_export.evaluate_val_nll_comparison
    monkeypatch.setattr(re_mod, "encode_sft_records", lambda *_a, **_kw: [{"id": "v0", "input_ids": [1, 2], "assistant_mask": [0, 1]}])
    with pytest.raises(_StopAfterLoad):
        re_mod.evaluate_val_nll_comparison(tmp_path / "base_val1", dummy_data, tmp_path / "val1.json")
    # d) recover_and_export.evaluate_non_overlapping_val_nll
    monkeypatch.setattr(
        re_mod,
        "build_non_overlapping_split",
        lambda *_a, **_kw: {
            "val_task_rows": [{"id": "t0", "messages": []}],
            "general_val_probes": [{"id": "p0", "messages": []}],
            "leakage_report": {"passed": True},
        },
    )
    monkeypatch.setattr(re_mod, "_encode_records_list", lambda *_a, **_kw: [{"id": "v0", "input_ids": [1, 2], "assistant_mask": [0, 1]}])
    with pytest.raises(_StopAfterLoad):
        re_mod.evaluate_non_overlapping_val_nll(tmp_path / "base_val2", dummy_data, dummy_data, tmp_path / "val2.json")

    assert len(seen_device_maps) == 4
    for label, dm in seen_device_maps:
        assert dm == {"": 0}, f"Loader {label} passed device_map={dm!r} instead of {{'': 0}}"


def test_recovery_guard_aborts_rejected_export_unless_overridden(tmp_path, monkeypatch):
    import sys
    import types

    from scripts.pruning import colab_runner as cr
    from scripts.pruning import recover_and_export as re_mod

    # 1) CLI flags exist and default safely to allow_rejected_export=False.
    cr_args = cr.build_parser().parse_args(["run", "--work-dir", str(tmp_path / "w"), "--mode", "kl_distill"])
    assert cr_args.allow_rejected_export is False
    assert cr_args.cot_max_new_tokens >= 1024
    cr_args_ov = cr.build_parser().parse_args([
        "run", "--work-dir", str(tmp_path / "w"), "--mode", "kl_distill",
        "--allow-rejected-export", "--cot-max-new-tokens", "1280", "--eval-every", "8",
    ])
    assert cr_args_ov.allow_rejected_export is True
    assert cr_args_ov.cot_max_new_tokens == 1280
    assert cr_args_ov.eval_every == 8

    re_args = re_mod.parse_args([
        "distill",
        "--base-hf", str(tmp_path / "b"),
        "--pruned-dir", str(tmp_path / "p"),
        "--train-data", str(tmp_path / "tr.jsonl"),
        "--val-data", str(tmp_path / "va.jsonl"),
        "--adapter-dir", str(tmp_path / "a"),
        "--merged-dir", str(tmp_path / "m"),
    ])
    assert re_args.allow_rejected_export is False
    assert re_args.cot_max_new_tokens == re_mod.COT_PROBE_MAX_NEW_TOKENS

    # 2) colab_runner.run_pipeline aborts and SKIPS export_gguf when recover_kl_distill raises RecoveryGuardError.
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train_sft.jsonl").write_text("{}\n", encoding="utf-8")
    (data_dir / "val_sft.jsonl").write_text("{}\n", encoding="utf-8")
    base_hf = tmp_path / "base_hf"
    base_hf.mkdir()
    (base_hf / "config.json").write_text("{}", encoding="utf-8")
    qbin = tmp_path / "llama-quantize"
    qbin.write_text("#!/bin/sh\n", encoding="utf-8")
    work = tmp_path / "work_abort"
    (work / "pruned_hf").mkdir(parents=True)
    (work / "pruned_hf/config.json").write_text("{}", encoding="utf-8")

    export_calls: list[dict] = []
    monkeypatch.setattr(re_mod, "export_gguf", lambda **kw: (export_calls.append(kw), {"gguf_bytes": 123})[1])
    monkeypatch.setattr(re_mod, "evaluate_non_overlapping_val_nll", lambda **_kw: {"ok": True})

    orig_recover_kl_distill = re_mod.recover_kl_distill

    def _fail_guard(**_kw):
        raise re_mod.RecoveryGuardError(
            "Recovery guard FAILED (final_step_guard_not_met)",
            meta={"merged_from": "final_step_guard_not_met", "guard_passed": False, "export_skipped": True},
        )

    monkeypatch.setattr(re_mod, "recover_kl_distill", _fail_guard)
    args_abort = cr.build_parser().parse_args([
        "run",
        "--work-dir", str(work),
        "--data-dir", str(data_dir),
        "--base-hf", str(base_hf),
        "--llama-dir", str(tmp_path),
        "--llama-quantize", str(qbin),
        "--mode", "kl_distill",
        "--skip-prune",
    ])
    with pytest.raises(re_mod.RecoveryGuardError, match="final_step_guard_not_met"):
        cr.run_pipeline(args_abort)
    assert export_calls == [], "export_gguf must NOT run when recovery guard fails"
    rep = json.loads((work / "PRUNING_REPORT.json").read_text(encoding="utf-8"))
    assert rep["status"] == "failed_guard"
    assert rep["pruned_gguf"]["skipped"] is True
    assert rep["recovery"]["merged_from"] == "final_step_guard_not_met"

    # 3) --skip-recover on an existing rejected merged_hf refuses export by default, and exports with --allow-rejected-export.
    work2 = tmp_path / "work_reuse"
    (work2 / "pruned_hf").mkdir(parents=True)
    (work2 / "pruned_hf/config.json").write_text("{}", encoding="utf-8")
    (work2 / "merged_hf").mkdir(parents=True)
    (work2 / "merged_hf/config.json").write_text("{}", encoding="utf-8")
    (work2 / "merged_hf/recovery_meta.json").write_text(
        json.dumps({"merged_from": "final_step_guard_not_met", "guard_passed": False}),
        encoding="utf-8",
    )
    args_reuse_blocked = cr.build_parser().parse_args([
        "run", "--work-dir", str(work2), "--data-dir", str(data_dir),
        "--base-hf", str(base_hf), "--llama-dir", str(tmp_path), "--llama-quantize", str(qbin),
        "--mode", "kl_distill", "--skip-prune", "--skip-recover", "--skip-val-nll",
    ])
    with pytest.raises(re_mod.RecoveryGuardError, match="Refusing to export rejected checkpoint"):
        cr.run_pipeline(args_reuse_blocked)
    assert export_calls == []

    args_reuse_override = cr.build_parser().parse_args([
        "run", "--work-dir", str(work2), "--data-dir", str(data_dir),
        "--base-hf", str(base_hf), "--llama-dir", str(tmp_path), "--llama-quantize", str(qbin),
        "--mode", "kl_distill", "--skip-prune", "--skip-recover", "--skip-val-nll", "--allow-rejected-export",
    ])
    res_ov = cr.run_pipeline(args_reuse_override)
    assert res_ov["status"] == "succeeded"
    assert len(export_calls) == 1

    # 4) End-to-end recover_kl_distill unit test: 0 accepted checkpoints raises RecoveryGuardError (no merge),
    #    while allow_rejected_export=True merges and returns guard_passed=False.
    monkeypatch.setattr(re_mod, "recover_kl_distill", orig_recover_kl_distill)
    cfg = TinySpark2_5Config(intermediate_size=256, num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"])

    class _FakePeftWrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.config = m.config
            self.saved_dirs: list[Path] = []

        def enable_input_require_grads(self):
            pass

        def forward(self, input_ids, use_cache=False):
            return self.m(input_ids=input_ids, use_cache=use_cache)

        def save_pretrained(self, d, **_kw):
            Path(d).mkdir(parents=True, exist_ok=True)
            (Path(d) / "adapter_model.safetensors").write_bytes(b"ADAPTER")
            self.saved_dirs.append(Path(d))

        def merge_and_unload(self):
            return self.m

    class _FakeBaseModel(TinySparkForCausalLM):
        def gradient_checkpointing_enable(self):
            pass

        def enable_input_require_grads(self):
            pass

        def save_pretrained(self, d, **_kw):
            Path(d).mkdir(parents=True, exist_ok=True)
            (Path(d) / "model.safetensors").write_bytes(b"MERGED")

    class _FakeTok:
        chat_template = "x"
        eos_token_id = 1

        def save_pretrained(self, d):
            Path(d).mkdir(parents=True, exist_ok=True)

    merge_called: list[str] = []

    class _FakePeftModel:
        @classmethod
        def from_pretrained(cls, base_m, adir):
            merge_called.append(str(adir))
            return _FakePeftWrap(base_m)

    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = lambda **kw: kw  # type: ignore[attr-defined]
    fake_peft.PeftModel = _FakePeftModel  # type: ignore[attr-defined]
    fake_peft.get_peft_model = lambda m, _c: _FakePeftWrap(m)  # type: ignore[attr-defined]

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeBaseModel(cfg))  # type: ignore[attr-defined]
    fake_tf.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeTok())  # type: ignore[attr-defined]
    fake_tf.get_cosine_schedule_with_warmup = lambda opt, **_kw: torch.optim.lr_scheduler.LambdaLR(opt, lambda _s: 1.0)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        re_mod,
        "build_non_overlapping_split",
        lambda *_a, **_kw: {
            "train_task_rows": [{"id": "t0", "family": "f1", "messages": [{"role": "assistant", "content": "ok"}]}],
            "general_distill_rows": [{"id": "g0", "family": "gen", "messages": [{"role": "assistant", "content": "ok"}]}],
            "val_task_rows": [{"id": "vt0", "family": "f2", "messages": [{"role": "assistant", "content": "ok"}]}],
            "general_val_probes": [{"id": "vp0", "family": "gp", "messages": [{"role": "assistant", "content": "ok"}]}],
            "leakage_report": {"exact_duplicate_count": 0, "max_similarity": 0.1, "passed": True},
        },
    )
    sample_enc = [{"id": "s0", "family": "f", "split": "s", "input_ids": [1, 2, 3, 4, 5, 6], "assistant_mask": [0, 0, 0, 1, 1, 1], "labels": [-100, -100, -100, 4, 5, 6]}]
    monkeypatch.setattr(re_mod, "_encode_records_list", lambda *_a, **_kw: list(sample_enc))
    # Teacher passes python_sanity (1st call per recover_kl_distill), student fails every checkpoint
    sanity_calls = {"n": 0}

    def _teacher_ok_student_fail(m, *_a, **_kw):
        sanity_calls["n"] += 1
        if isinstance(m, _FakePeftWrap):
            return {
                "passed": False,
                "reason": "syntax_error",
                "raw_output": "```python\ndef broken(\n```",
                "checks": [
                    {"passed": False, "reason": "syntax_error", "gen_tokens": 12, "truncated": False, "raw_output": "```python\ndef broken(\n```"}
                ],
            }
        return {
            "passed": True,
            "reason": "ok",
            "raw_output": "```python\nimport json\n```",
            "checks": [
                {"passed": True, "reason": "ok", "gen_tokens": 8, "truncated": False, "raw_output": "```python\nimport json\n```"}
            ],
        }

    monkeypatch.setattr(re_mod, "run_python_json_sanity_probe", _teacher_ok_student_fail)
    monkeypatch.setattr(
        re_mod,
        "run_cot_hygiene_probe",
        lambda *_a, **_kw: {"passed": True, "reason": "ok", "thinking_chars": 300, "thinking_tokens": 80, "answer_chars": 50, "answer_tokens": 12},
    )

    pruned_dir = tmp_path / "pruned_e2e"
    pruned_dir.mkdir()
    merged_dir = tmp_path / "merged_e2e"
    with pytest.raises(re_mod.RecoveryGuardError, match="final_step_guard_not_met"):
        re_mod.recover_kl_distill(
            tmp_path / "base_e2e",
            pruned_dir,
            tmp_path / "tr.jsonl",
            tmp_path / "va.jsonl",
            tmp_path / "adapter_e2e",
            merged_dir,
            epochs=1.0,
            grad_accum=2,
            allow_rejected_export=False,
        )
    assert merge_called == [], "Rejected checkpoint must NOT be merged when allow_rejected_export=False"
    assert not (merged_dir / "model.safetensors").exists()
    saved_meta = json.loads((merged_dir / "recovery_meta.json").read_text(encoding="utf-8"))
    assert saved_meta["guard_passed"] is False and saved_meta["export_skipped"] is True
    assert saved_meta["teacher_baseline"]["python_sanity"]["passed"] is True
    assert saved_meta["eval_history"][0]["python_sanity_raw_output"].startswith("```python")
    assert saved_meta["eval_history"][0]["python_sanity_checks"][0]["reason"] == "syntax_error"

    # With allow_rejected_export=True, merge proceeds and records guard_passed=False, allow_rejected_export=True.
    meta_ov = re_mod.recover_kl_distill(
        tmp_path / "base_e2e",
        pruned_dir,
        tmp_path / "tr.jsonl",
        tmp_path / "va.jsonl",
        tmp_path / "adapter_e2e2",
        tmp_path / "merged_e2e2",
        epochs=1.0,
        grad_accum=2,
        allow_rejected_export=True,
    )
    assert len(merge_called) == 1
    assert meta_ov["guard_passed"] is False
    assert meta_ov["allow_rejected_export"] is True
    assert meta_ov["export_skipped"] is False


def test_cot_hygiene_probe_calibrated_cap_and_teacher_self_check(tmp_path, monkeypatch):
    import inspect
    import sys
    import types

    from scripts.pruning import recover_and_export as re_mod

    # 1) Default cap must be calibrated well above the broken 384-token Attempt-12 cap (unpassable even by base).
    assert re_mod.COT_PROBE_MAX_NEW_TOKENS >= 1024
    sig = inspect.signature(re_mod.run_cot_hygiene_probe)
    assert sig.parameters["max_new_tokens"].default == re_mod.COT_PROBE_MAX_NEW_TOKENS

    # 2) A base-like response with 450 thinking tokens + </think> + concise answer fails at 384 and passes at default 1024.
    think_words = ["reason"] * 450
    ans_words = ["Use", "`cfg.get('overrides') or []`", "so", "None", "falls", "back", "to", "empty."]
    full_tokens = think_words + ["</think>"] + ans_words

    class _MockTok:
        eos_token_id = 0

        def __init__(self, accept_effort: bool = True):
            self.accept_effort = accept_effort
            self.seen_effort: list[object] = []

        def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True, enable_thinking=True, **kw):
            if not self.accept_effort and "thinking_effort" in kw:
                raise TypeError("unexpected keyword argument 'thinking_effort'")
            self.seen_effort.append(kw.get("thinking_effort"))
            return "PROMPT"

        def __call__(self, _prompt, return_tensors="pt"):
            class _Enc(dict):
                def __init__(self):
                    t = torch.tensor([[1, 2]], dtype=torch.long)
                    super().__init__(input_ids=t)
                    self.input_ids = t

                def to(self, _dev):
                    return self

            return _Enc()

        def decode(self, ids, skip_special_tokens=False):
            n = len(ids)
            return " ".join(full_tokens[:n])

        def encode(self, text, add_special_tokens=False):
            return text.split()

    class _MockGenModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(use_cache=True)

        def generate(self, input_ids, max_new_tokens=16, **_kw):
            n_gen = min(len(full_tokens), int(max_new_tokens))
            gen = torch.arange(10, 10 + n_gen, dtype=torch.long).unsqueeze(0)
            return torch.cat([input_ids, gen], dim=1)

    m = _MockGenModel()
    tok_with_effort = _MockTok(accept_effort=True)
    # Old 384 cap fails with missing_closing_think_tag
    res_old_cap = re_mod.run_cot_hygiene_probe(m, tok_with_effort, max_new_tokens=384)
    assert res_old_cap["passed"] is False and res_old_cap["reason"] == "missing_closing_think_tag"
    # New calibrated default cap (1024) passes cleanly and requests thinking_effort="low"
    res_new_cap = re_mod.run_cot_hygiene_probe(m, tok_with_effort)
    assert res_new_cap["passed"] is True, res_new_cap
    assert res_new_cap["max_new_tokens"] == re_mod.COT_PROBE_MAX_NEW_TOKENS
    assert tok_with_effort.seen_effort[-1] == "low"
    # Tokenizer without thinking_effort kwarg falls back gracefully
    tok_no_effort = _MockTok(accept_effort=False)
    res_fb = re_mod.run_cot_hygiene_probe(m, tok_no_effort)
    assert res_fb["passed"] is True and tok_no_effort.seen_effort == [None]

    # 3) Teacher self-check: recover_kl_distill fails fast BEFORE training if unmodified base teacher fails CoT probe.
    cfg = TinySpark2_5Config(intermediate_size=256, num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"])
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda *_a, **_kw: TinySparkForCausalLM(cfg))  # type: ignore[attr-defined]
    fake_tf.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *_a, **_kw: SimpleNamespace(chat_template="x", eos_token_id=1))  # type: ignore[attr-defined]
    fake_tf.get_cosine_schedule_with_warmup = lambda opt, **_kw: opt  # type: ignore[attr-defined]
    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = object  # type: ignore[attr-defined]
    fake_peft.PeftModel = object  # type: ignore[attr-defined]
    fake_peft.get_peft_model = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Must fail before loading student"))  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        re_mod,
        "build_non_overlapping_split",
        lambda *_a, **_kw: {
            "train_task_rows": [{"id": "t0", "family": "f1", "messages": []}],
            "general_distill_rows": [],
            "val_task_rows": [{"id": "vt0", "family": "f2", "messages": []}],
            "general_val_probes": [{"id": "vp0", "family": "gp", "messages": []}],
            "leakage_report": {"exact_duplicate_count": 0, "max_similarity": 0.1, "passed": True},
        },
    )
    sample_enc = [{"id": "s0", "family": "f", "split": "s", "input_ids": [1, 2, 3, 4], "assistant_mask": [0, 0, 1, 1], "labels": [-100, -100, 3, 4]}]
    monkeypatch.setattr(re_mod, "_encode_records_list", lambda *_a, **_kw: list(sample_enc))
    monkeypatch.setattr(
        re_mod,
        "run_python_json_sanity_probe",
        lambda *_a, **_kw: {"passed": True, "reason": "ok", "raw_output": "import json", "checks": []},
    )
    monkeypatch.setattr(
        re_mod,
        "run_cot_hygiene_probe",
        lambda *_a, **_kw: {"passed": False, "reason": "missing_closing_think_tag", "thinking_tokens": 384},
    )
    with pytest.raises(RuntimeError, match="CoT hygiene probe self-check FAILED on unmodified base teacher"):
        re_mod.recover_kl_distill(
            tmp_path / "b",
            tmp_path / "p",
            tmp_path / "tr.jsonl",
            tmp_path / "va.jsonl",
            tmp_path / "a",
            tmp_path / "m",
            enable_cot_guard=True,
        )

    # 4) FP16 GradScaler protection: verify recover_kl_distill wires GradScaler and fp32 LoRA master weights.
    re_src = (Path(__file__).resolve().parent / "recover_and_export.py").read_text(encoding="utf-8")
    assert "torch.amp.GradScaler" in re_src
    assert "scaler.unscale_(optimizer)" in re_src
    assert "p.data = p.data.float()" in re_src


def test_python_sanity_probe_calibration_parser_teacher_self_check_and_history_logging(tmp_path, monkeypatch):
    import inspect
    import sys
    import types

    from scripts.pruning import colab_runner as cr
    from scripts.pruning import distill_data as dd
    from scripts.pruning import recover_and_export as re_mod

    # 1) Calibrated token cap (>=256, fixing tight 160 cap where base used 145/160 tokens)
    #    and explicit self-contained import wording on every prompt (fixing Attempt 13 load_config failure).
    assert re_mod.PYTHON_SANITY_MAX_NEW_TOKENS >= 256
    sig = inspect.signature(re_mod.run_python_json_sanity_probe)
    assert sig.parameters["max_new_tokens"].default == re_mod.PYTHON_SANITY_MAX_NEW_TOKENS
    assert "import" in re_mod.SANITY_SYSTEM_PROMPT.lower()
    assert "self-contained" in re_mod.SANITY_SYSTEM_PROMPT.lower()
    for p in re_mod.SANITY_PROMPTS:
        assert "import" in p.lower() and "self-contained" in p.lower(), f"Underspecified sanity prompt: {p}"

    # 2) Parser regression: extract_python_block strips <think>...</think> and unclosed opening fences.
    with_think = "<think>Check `json` import first.</think>\n```python\nimport json\ndef load_config(p):\n    return json.load(open(p))\n```"
    assert dd.check_python_sanity_output(with_think)["passed"] is True
    unclosed_valid = "```python\nimport json\ndef load_config(path):\n    with open(path) as f:\n        return json.load(f)\n"
    assert dd.extract_python_block(unclosed_valid).startswith("import json")
    assert dd.check_python_sanity_output(unclosed_valid)["passed"] is True
    unclosed_truncated = "```python\nimport json\ndef load_config(path):\n    return json.loads('unterminated"
    trunc_res = dd.check_python_sanity_output(unclosed_truncated)
    assert trunc_res["passed"] is False and trunc_res["reason"].startswith("syntax_error:")
    assert not trunc_res["code"].startswith("```")

    # 3) Token cap regression: a valid 175-token fenced snippet is truncated at old 160-token cap
    #    (failing with syntax_error) and passes at default calibrated 256-token cap, with gen_tokens/truncated recorded.
    # Build a synthetic token stream of 175 tokens: opening fence + import json + helper lines + closing fence.
    body_lines = [f"x_{i} = {i}" for i in range(165)]
    tok_stream = ["```python\n", "import json\n", "def load_config(path):\n"] + [f"    {ln}\n" for ln in body_lines] + [
        "    with open(path, 'r') as f:\n",
        "        return json.load(f)\n",
        "```\n",
    ]
    assert len(tok_stream) > 160 and len(tok_stream) <= 256

    class _MockPyTok:
        eos_token_id = 0

        def apply_chat_template(self, messages, **_kw):
            return "PROMPT"

        def __call__(self, _prompt, return_tensors="pt"):
            class _Enc(dict):
                def __init__(self):
                    t = torch.tensor([[1, 2]], dtype=torch.long)
                    super().__init__(input_ids=t)
                    self.input_ids = t

                def to(self, _dev):
                    return self

            return _Enc()

        def decode(self, ids, skip_special_tokens=True):
            return "".join(tok_stream[: len(ids)])

    class _MockPyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(use_cache=True)

        def generate(self, input_ids, max_new_tokens=16, **_kw):
            n_gen = min(len(tok_stream), int(max_new_tokens))
            gen = torch.arange(10, 10 + n_gen, dtype=torch.long).unsqueeze(0)
            return torch.cat([input_ids, gen], dim=1)

    m = _MockPyModel()
    tok = _MockPyTok()
    res_160 = re_mod.run_python_json_sanity_probe(m, tok, max_new_tokens=160)
    assert res_160["checks"][0]["truncated"] is True
    assert res_160["checks"][0]["gen_tokens"] == 160
    assert res_160["max_new_tokens"] == 160

    res_default = re_mod.run_python_json_sanity_probe(m, tok)
    assert res_default["passed"] is True, res_default
    assert res_default["max_new_tokens"] == re_mod.PYTHON_SANITY_MAX_NEW_TOKENS
    assert res_default["checks"][0]["truncated"] is False
    assert res_default["checks"][0]["gen_tokens"] == len(tok_stream)
    assert len(res_default["raw_output"]) <= 1000

    # 4) CLI flags exist on both recover_and_export.py and colab_runner.py.
    cr_parsed = cr.build_parser().parse_args([
        "run", "--work-dir", str(tmp_path / "w"), "--mode", "kl_distill", "--python-sanity-max-new-tokens", "320",
    ])
    assert cr_parsed.python_sanity_max_new_tokens == 320
    re_parsed = re_mod.parse_args([
        "distill", "--base-hf", str(tmp_path / "b"), "--pruned-dir", str(tmp_path / "p"),
        "--train-data", str(tmp_path / "tr.jsonl"), "--val-data", str(tmp_path / "va.jsonl"),
        "--adapter-dir", str(tmp_path / "a"), "--merged-dir", str(tmp_path / "m"),
        "--python-sanity-max-new-tokens", "320",
    ])
    assert re_parsed.python_sanity_max_new_tokens == 320

    # 5) Teacher baseline self-check: recover_kl_distill fails fast BEFORE loading student if base teacher fails python_sanity.
    cfg = TinySpark2_5Config(intermediate_size=256, num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"])
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda *_a, **_kw: TinySparkForCausalLM(cfg))  # type: ignore[attr-defined]
    fake_tf.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *_a, **_kw: SimpleNamespace(chat_template="x", eos_token_id=1))  # type: ignore[attr-defined]
    fake_tf.get_cosine_schedule_with_warmup = lambda opt, **_kw: opt  # type: ignore[attr-defined]
    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = object  # type: ignore[attr-defined]
    fake_peft.PeftModel = object  # type: ignore[attr-defined]
    fake_peft.get_peft_model = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Must fail before loading student"))  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        re_mod,
        "build_non_overlapping_split",
        lambda *_a, **_kw: {
            "train_task_rows": [{"id": "t0", "family": "f1", "messages": []}],
            "general_distill_rows": [],
            "val_task_rows": [{"id": "vt0", "family": "f2", "messages": []}],
            "general_val_probes": [{"id": "vp0", "family": "gp", "messages": []}],
            "leakage_report": {"exact_duplicate_count": 0, "max_similarity": 0.1, "passed": True},
        },
    )
    sample_enc = [{"id": "s0", "family": "f", "split": "s", "input_ids": [1, 2, 3, 4], "assistant_mask": [0, 0, 1, 1], "labels": [-100, -100, 3, 4]}]
    monkeypatch.setattr(re_mod, "_encode_records_list", lambda *_a, **_kw: list(sample_enc))
    monkeypatch.setattr(
        re_mod,
        "run_python_json_sanity_probe",
        lambda *_a, **_kw: {"passed": False, "reason": "missing_valid_json_import", "raw_output": "def load_config(path): return json.load(open(path))", "checks": []},
    )
    monkeypatch.setattr(
        re_mod,
        "run_cot_hygiene_probe",
        lambda *_a, **_kw: {"passed": True, "reason": "ok", "thinking_tokens": 200},
    )
    with pytest.raises(RuntimeError, match="Python sanity probe self-check FAILED on unmodified base teacher"):
        re_mod.recover_kl_distill(
            tmp_path / "b",
            tmp_path / "p",
            tmp_path / "tr.jsonl",
            tmp_path / "va.jsonl",
            tmp_path / "a",
            tmp_path / "m",
            enable_cot_guard=True,
        )


def test_pure_kl_alpha_1_0_and_ffn6144_support(tmp_path, monkeypatch):
    import sys
    import types

    from scripts.pruning import colab_runner as cr
    from scripts.pruning import recover_and_export as re_mod

    # 1) ffn6144 (24x256) passes Q4_K alignment and size gate on Spark-X2.6-1.7B config.
    full_cfg = SimpleNamespace(
        hidden_size=2048,
        intermediate_size=6656,
        num_hidden_layers=28,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=256,
        vocab_size=131072,
        tie_word_embeddings=True,
        headwise_attn_output_gate=True,
        layer_types=["full_attention" if i % 4 == 3 else "sliding_attention" for i in range(28)],
    )
    plan_6144 = validate_pruning_plan(full_cfg, target_intermediate_size=6144, drop_swa_layers=0)
    assert plan_6144.target_intermediate_size == 6144
    assert plan_6144.target_num_layers == 28
    est_6144 = estimate_param_and_gguf_bytes(full_cfg, target_intermediate_size=6144, target_num_layers=28)
    assert est_6144.pruned_params == 1_619_576_832
    assert est_6144.param_reduction_pct == 5.16
    assert est_6144.passes_size_gate is True
    assert est_6144.estimated_pruned_q4km_bytes < BASE_Q4_K_M_BYTES

    # 2) CLI parsers accept --alpha-kl-task 1.0 and --target-intermediate-size 6144.
    cr_args = cr.build_parser().parse_args([
        "run", "--work-dir", str(tmp_path / "w"), "--mode", "kl_distill",
        "--target-intermediate-size", "6144", "--alpha-kl-task", "1.0",
    ])
    assert cr_args.target_intermediate_size == 6144
    assert cr_args.alpha_kl_task == 1.0
    re_args = re_mod.parse_args([
        "distill", "--base-hf", str(tmp_path / "b"), "--pruned-dir", str(tmp_path / "p"),
        "--train-data", str(tmp_path / "tr.jsonl"), "--val-data", str(tmp_path / "va.jsonl"),
        "--adapter-dir", str(tmp_path / "a"), "--merged-dir", str(tmp_path / "m"),
        "--alpha-kl-task", "1.0",
    ])
    assert re_args.alpha_kl_task == 1.0

    # 3) compute_distill_step_loss with alpha_kl=1.0 ignores labels (0% synthetic CE).
    torch.manual_seed(7)
    s_logits = torch.randn(1, 8, 32, requires_grad=True)
    t_logits = torch.randn(1, 8, 32)
    labels = torch.tensor([[-100, -100, 1, 2, 3, 4, 5, 6]], dtype=torch.long)
    loss_pure, m_pure = compute_distill_step_loss(s_logits, t_logits, labels=labels, temperature=2.0, alpha_kl=1.0)
    assert m_pure["ce_loss"] == 0.0
    assert math.isclose(m_pure["loss"], m_pure["kl_loss"], rel_tol=1e-6)
    loss_pure.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()

    # 4) recover_kl_distill(..., alpha_kl_task=1.0) runs cleanly with labels=None on every row and ce_count=0.
    cfg = TinySpark2_5Config(intermediate_size=256, num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"])
    seen_labels: list[object] = []
    orig_step_loss = re_mod.compute_distill_step_loss

    def _spy_step_loss(sl, tl, labels=None, **kw):
        seen_labels.append(labels)
        return orig_step_loss(sl, tl, labels=labels, **kw)

    class _FakePeftWrap(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.config = inner.config

        def enable_input_require_grads(self):
            pass

        def forward(self, **kw):
            return self.inner(**kw)

        def save_pretrained(self, dst, **_kw):
            Path(dst).mkdir(parents=True, exist_ok=True)
            (Path(dst) / "adapter_model.safetensors").write_bytes(b"ok")

        def merge_and_unload(self):
            return self.inner

    class _FakeModel(TinySparkForCausalLM):
        def gradient_checkpointing_enable(self):
            pass

        def enable_input_require_grads(self):
            pass

        def save_pretrained(self, dst, **_kw):
            Path(dst).mkdir(parents=True, exist_ok=True)
            (Path(dst) / "config.json").write_text(json.dumps(self.config.to_dict()), encoding="utf-8")

    class _FakeTok:
        chat_template = "x"
        eos_token_id = 1

        def save_pretrained(self, dst):
            Path(dst).mkdir(parents=True, exist_ok=True)

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeModel(cfg))  # type: ignore[attr-defined]
    fake_tf.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeTok())  # type: ignore[attr-defined]

    class _DummySched:
        def step(self):
            pass

        def get_last_lr(self):
            return [4e-5]

    fake_tf.get_cosine_schedule_with_warmup = lambda *_a, **_kw: _DummySched()  # type: ignore[attr-defined]
    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = lambda **_kw: SimpleNamespace(**_kw)  # type: ignore[attr-defined]
    fake_peft.get_peft_model = lambda m, _c: _FakePeftWrap(m)  # type: ignore[attr-defined]
    fake_peft.PeftModel = SimpleNamespace(from_pretrained=lambda m, _d: _FakePeftWrap(m))  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(re_mod, "compute_distill_step_loss", _spy_step_loss)
    monkeypatch.setattr(
        re_mod,
        "build_non_overlapping_split",
        lambda *_a, **_kw: {
            "train_task_rows": [{"id": "t0", "family": "f1", "messages": [{"role": "assistant", "reasoning_content": "think", "content": "ok"}]}],
            "general_distill_rows": [{"id": "g0", "family": "gen", "messages": []}],
            "val_task_rows": [{"id": "vt0", "family": "f2", "messages": []}],
            "general_val_probes": [{"id": "vp0", "family": "gp", "messages": []}],
            "leakage_report": {"exact_duplicate_count": 0, "max_similarity": 0.1, "passed": True},
        },
    )
    sample_enc = [{"id": "s0", "family": "f", "split": "s", "input_ids": [1, 2, 3, 4], "assistant_mask": [0, 0, 1, 1], "labels": [-100, -100, 3, 4]}]
    monkeypatch.setattr(re_mod, "_encode_records_list", lambda *_a, **_kw: list(sample_enc))
    monkeypatch.setattr(
        re_mod,
        "run_python_json_sanity_probe",
        lambda *_a, **_kw: {"passed": True, "reason": "ok", "code": "import json", "raw_output": "import json", "checks": []},
    )
    monkeypatch.setattr(
        re_mod,
        "run_cot_hygiene_probe",
        lambda *_a, **_kw: {"passed": True, "reason": "ok", "thinking_chars": 200, "thinking_tokens": 50},
    )

    pruned_dir = tmp_path / "pruned_kl1"
    pruned_dir.mkdir()
    merged_dir = tmp_path / "merged_kl1"
    meta = re_mod.recover_kl_distill(
        tmp_path / "base_kl1",
        pruned_dir,
        tmp_path / "tr.jsonl",
        tmp_path / "va.jsonl",
        tmp_path / "adapter_kl1",
        merged_dir,
        epochs=1.0,
        grad_accum=2,
        alpha_kl_task=1.0,
    )
    assert meta["alpha_kl_task"] == 1.0
    assert meta["guard_passed"] is True
    assert len(seen_labels) == 2 and all(lb is None for lb in seen_labels)


def test_colab_bench_seed_passthrough_and_wrapt_isolation(tmp_path):
    from scripts.pruning import colab_bench as cb

    # Default build_llama_server_cmd omits --seed; passing seed=101 appends it cleanly.
    cmd_default = build_llama_server_cmd("/bin/llama-server", "/tmp/m.gguf", port=18080)
    assert "--seed" not in cmd_default
    cmd_seeded = build_llama_server_cmd("/bin/llama-server", "/tmp/m.gguf", port=18080, seed=101)
    idx = cmd_seeded.index("--seed")
    assert cmd_seeded[idx + 1] == "101"

    parsed = cb.parse_args(["run", "--work-dir", str(tmp_path / "w"), "--seed", "202"])
    assert parsed.seed == 202
    parsed_none = cb.parse_args(["run", "--work-dir", str(tmp_path / "w")])
    assert parsed_none.seed is None

    cb_src = (Path(__file__).resolve().parent / "colab_bench.py").read_text(encoding="utf-8")
    assert "seed=args.seed" in cb_src
    assert '"PYTHONNOUSERSITE": "1"' in cb_src
    assert 'env.pop("PYTHONSTARTUP", None)' in cb_src








