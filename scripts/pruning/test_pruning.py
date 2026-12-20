#!/usr/bin/env python3
"""Local $0 CPU unit tests for the Spark-X2.6-1.7B deep pruning & recovery pipeline.

Run with:
    /opt/homebrew/bin/python3.13 -m pytest scripts/pruning/test_pruning.py -v
"""

from __future__ import annotations

import ast
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from scripts.pruning.prune_spark import (
    BASE_Q4_K_M_BYTES,
    NEW_BNB_CAST,
    OLD_BNB_CAST,
    Q4_K_ALIGNMENT,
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
    compute_assistant_nll,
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
    mock_tpl = f"prefix\n{SPARK_GENERATION_HEAD}body\n{SPARK_GENERATION_TAIL}\nsuffix"
    tagged = inject_generation_tags(mock_tpl)
    assert "{%- generation %}" in tagged
    assert "{%- endgeneration %}" in tagged
    # Idempotent
    assert inject_generation_tags(tagged) == tagged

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
