from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


def init_keras_he_uniform(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def dense_relu(in_features: int, out_features: int) -> nn.Sequential:
    layer = nn.Sequential(nn.Linear(in_features, out_features), nn.ReLU())
    layer.apply(init_keras_he_uniform)
    return layer


def build_dense_dropout_model(
    input_dim: int,
    n_layers: int,
    width: int,
    dropout: float,
) -> nn.Sequential:
    """PyTorch equivalent of SeFT's Dense/Dropout stack."""

    layers: list[nn.Module] = []
    current_dim = input_dim
    for _ in range(n_layers):
        layers.append(dense_relu(current_dim, width))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        current_dim = width
    return nn.Sequential(*layers)


def build_dense_dropout_with_output(
    input_dim: int,
    n_layers: int,
    width: int,
    dropout: float,
    output_dim: int,
) -> nn.Sequential:
    layers = list(build_dense_dropout_model(input_dim, n_layers, width, dropout))
    layers.append(dense_relu(width if n_layers > 0 else input_dim, output_dim))
    return nn.Sequential(*layers)


def segment_sum(data: Tensor, segment_ids: Tensor, num_segments: int | None = None) -> Tensor:
    if data.shape[0] != segment_ids.shape[0]:
        raise ValueError("data and segment_ids must have the same first dimension.")
    if num_segments is None:
        num_segments = int(segment_ids.max().item()) + 1 if segment_ids.numel() > 0 else 0

    output = data.new_zeros((num_segments, *data.shape[1:]))
    if data.numel() == 0:
        return output

    index_shape = (segment_ids.shape[0],) + (1,) * (data.dim() - 1)
    index = segment_ids.view(index_shape).expand_as(data)
    return output.scatter_add(0, index, data)


def segment_mean(data: Tensor, segment_ids: Tensor, num_segments: int | None = None) -> Tensor:
    summed = segment_sum(data, segment_ids, num_segments)
    counts = segment_sum(torch.ones_like(data), segment_ids, num_segments).clamp_min(1.0)
    return summed / counts


def segment_softmax(data: Tensor, segment_ids: Tensor, eps: float = 1e-7) -> Tensor:
    """Numerically stable softmax over rows that share a segment id."""

    output = torch.zeros_like(data)
    for segment in torch.unique(segment_ids):
        mask = segment_ids == segment
        values = data[mask]
        values = values - values.max(dim=0, keepdim=True).values.detach()
        numerator = values.exp()
        output[mask] = numerator / (numerator.sum(dim=0, keepdim=True) + eps)
    return output


class SegmentAggregation(nn.Module):
    def __init__(self, aggregation_fn: str = "sum"):
        super().__init__()
        if aggregation_fn not in {"sum", "mean"}:
            raise ValueError("Only sum and mean segment aggregations are supported.")
        self.aggregation_fn = aggregation_fn

    def forward(self, data: Tensor, segment_ids: Tensor, num_segments: int | None = None) -> Tensor:
        if self.aggregation_fn == "sum":
            return segment_sum(data, segment_ids, num_segments)
        return segment_mean(data, segment_ids, num_segments)
