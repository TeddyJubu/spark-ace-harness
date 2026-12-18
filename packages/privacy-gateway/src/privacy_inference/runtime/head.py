"""The released BiGRU + EfficientGlobalPointer inference head.

Layer names and numerical operations match the trained head. No training-data
module, model path, task counter, CRF, loss function, or remote helper is needed.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import nn

LABELS = ("person", "organization", "contact", "address", "identifier",
          "account", "secret", "amount", "ratio", "date")
DEFAULT_THRESHOLD = 0.0
MAX_SPAN_LENGTH = 315


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(config)
    expected = dict(method="bigru_global_pointer", input_dim=2052,
                    projection_dim=256, gru_hidden_dim=128,
                    inner_dim=64, dropout=0.1, max_span_length=315)
    for key, value in expected.items():
        require(result.get(key) == value, f"Incompatible trained-head setting: {key}")
    require(tuple(result.get("labels", LABELS)) == LABELS, "The ordered ten labels must match the trained weights")
    return result


class CharacterEncoder(nn.Module):
    def __init__(self, config: Mapping[str, Any]):
        super().__init__()
        self.norm = nn.LayerNorm(config["input_dim"], elementwise_affine=False)
        self.project = nn.Sequential(nn.Linear(config["input_dim"], config["projection_dim"]), nn.GELU())
        self.gru = nn.GRU(config["projection_dim"], config["gru_hidden_dim"],
                          batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(config["dropout"])
        self.output_dim = config["gru_hidden_dim"] * 2

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if not features.shape[0]:
            return features.new_empty((0, self.output_dim))
        value = self.project(self.norm(features))
        encoded, _ = self.gru(value[None])
        return self.dropout(encoded[0])


def sinusoidal_rope(values: torch.Tensor) -> torch.Tensor:
    require(values.ndim == 2 and values.shape[1] % 2 == 0, "RoPE expects [N, even_dim]")
    length, dimensions = values.shape
    positions = torch.arange(length, dtype=torch.float32, device=values.device)
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(
        0, dimensions, 2, dtype=torch.float32, device=values.device) / dimensions)
    angles = positions[:, None] * frequencies[None, :]
    cosine, sine = angles.cos(), angles.sin()
    even, odd = values[:, 0::2], values[:, 1::2]
    return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1).flatten(-2)


class EfficientGlobalPointer(nn.Module):
    def __init__(self, input_dim: int, inner_dim: int, dropout: float):
        super().__init__()
        self.inner_dim = inner_dim
        self.norm = nn.LayerNorm(input_dim, elementwise_affine=False)
        self.dropout = nn.Dropout(dropout)
        self.qk = nn.Linear(input_dim, 2 * inner_dim)
        self.type_bias = nn.Linear(2 * inner_dim, 2 * len(LABELS))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=features.device.type, enabled=False):
            shared = self.qk(self.dropout(self.norm(features)))
            query, key = shared[:, 0::2], shared[:, 1::2]
            query, key = sinusoidal_rope(query), sinusoidal_rope(key)
            common = torch.einsum("id,jd->ij", query, key) / math.sqrt(self.inner_dim)
            bias = self.type_bias(shared).transpose(0, 1) / 2
            return common[None] + bias[0::2, :, None] + bias[1::2, None, :]


def full_pair_mask(logits: torch.Tensor, max_span_length: int) -> torch.Tensor:
    require(logits.ndim == 3 and logits.shape[0] == len(LABELS) and logits.shape[1] == logits.shape[2],
            "Span scores must be [10,N,N]")
    n = logits.shape[1]
    start = torch.arange(n, device=logits.device)[:, None]
    end = torch.arange(n, device=logits.device)[None, :]
    return (start <= end) & (end-start+1 <= max_span_length)


def greedy_flat_spans(logits: torch.Tensor, allowed: torch.Tensor,
                      threshold: float) -> list[tuple[int, int, str]]:
    selected = ((logits > threshold) & allowed[None]).nonzero(as_tuple=False)
    if not selected.numel():
        return []
    scores = logits[tuple(selected.T)].float().cpu().tolist()
    entries = selected.cpu().tolist()
    candidates = sorted(((score, start, end+1, LABELS[label])
                         for score, (label, start, end) in zip(scores, entries)),
                        key=lambda item: (-item[0], item[1], item[2], item[3]))
    occupied, output = set(), []
    for _, start, end, label in candidates:
        if any(position in occupied for position in range(start, end)):
            continue
        output.append((start, end, label))
        occupied.update(range(start, end))
    return sorted(output)


class BiGRUGlobalPointerHead(nn.Module):
    def __init__(self, config: Mapping[str, Any]):
        super().__init__()
        self.config = validate_config(config)
        self.encoder = CharacterEncoder(self.config)
        self.pointer = EfficientGlobalPointer(self.encoder.output_dim,
                                              self.config["inner_dim"], self.config["dropout"])

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        require(features.ndim == 2 and features.shape[1] == self.config["input_dim"],
                "Expected [characters,2052] features")
        with torch.autocast(device_type=features.device.type, enabled=False):
            return {"spans": self.pointer(self.encoder(features.float()))}

    @torch.no_grad()
    def decode(self, logits: dict[str, torch.Tensor],
               threshold: float = DEFAULT_THRESHOLD) -> list[tuple[int, int, str]]:
        require(math.isfinite(threshold), "Threshold must be finite")
        scores = logits["spans"].float()
        return greedy_flat_spans(scores, full_pair_mask(scores, self.config["max_span_length"]), threshold)


def create_head(config: Mapping[str, Any]) -> BiGRUGlobalPointerHead:
    return BiGRUGlobalPointerHead(config)
