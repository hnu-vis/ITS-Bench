from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from layers.SeFT.set_utils import (
    SegmentAggregation,
    build_dense_dropout_model,
    build_dense_dropout_with_output,
    init_keras_he_uniform,
    segment_softmax,
)


class PositionalEncoding(nn.Module):
    def __init__(self, max_time: float = 100.0, n_dim: int = 4):
        super().__init__()
        if n_dim < 0:
            raise ValueError("n_dim must be non-negative.")
        self.max_time = float(max_time)
        self.n_dim = int(n_dim)
        self.num_timescales = self.n_dim // 2
        if self.num_timescales > 0:
            timescales = self.max_time ** torch.linspace(0, 1, self.num_timescales)
            self.register_buffer("timescales", timescales)
        else:
            self.register_buffer("timescales", torch.empty(0))

    @property
    def output_dim(self) -> int:
        return self.num_timescales * 2

    def forward(self, times: Tensor) -> Tensor:
        if self.output_dim == 0:
            return times.new_zeros((*times.shape[:-1], 0))
        scaled_time = times / self.timescales.view(*([1] * (times.dim() - 1)), -1)
        return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=-1)


class SetAttentionLayer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_layers: int = 2,
        width: int = 128,
        latent_width: int = 128,
        dot_prod_dim: int = 64,
        n_heads: int = 4,
        attn_dropout: float = 0.3,
    ):
        super().__init__()
        self.dot_prod_dim = int(dot_prod_dim)
        self.attn_dropout = float(attn_dropout)
        self.n_heads = int(n_heads)

        self.psi = build_dense_dropout_with_output(
            input_dim=input_dim,
            n_layers=n_layers,
            width=width,
            dropout=0.0,
            output_dim=latent_width,
        )
        self.psi_aggregation = SegmentAggregation("mean")
        self.rho = nn.Linear(latent_width, latent_width)
        init_keras_he_uniform(self.rho)

        self.W_k = nn.Parameter(torch.empty(latent_width + input_dim, self.dot_prod_dim * self.n_heads))
        self.W_q = nn.Parameter(torch.zeros(self.n_heads, self.dot_prod_dim))
        nn.init.kaiming_uniform_(self.W_k, nonlinearity="relu")

    def forward(self, inputs: Tensor, segment_ids: Tensor, num_segments: int) -> list[Tensor]:
        encoded = self.psi(inputs)
        agg = self.psi_aggregation(encoded, segment_ids, num_segments)
        agg = F.relu(self.rho(agg))
        agg_scattered = agg[segment_ids]

        combined = torch.cat([inputs, agg_scattered], dim=-1)
        keys = torch.matmul(combined, self.W_k).view(-1, self.n_heads, self.dot_prod_dim)
        preattn = (keys * self.W_q.unsqueeze(0)).sum(dim=-1) / math.sqrt(float(self.dot_prod_dim))

        if self.training and self.attn_dropout > 0:
            mask = torch.rand_like(preattn) < self.attn_dropout
            preattn = preattn.masked_fill(mask, -1e9)

        return [segment_softmax(preattn[:, head : head + 1], segment_ids) for head in range(self.n_heads)]


class DeepSetAttentionEncoder(nn.Module):
    """PyTorch port of SeFT's DeepSetAttentionModel encoder path."""

    def __init__(
        self,
        n_modalities: int,
        n_phi_layers: int,
        phi_width: int,
        n_psi_layers: int,
        psi_width: int,
        psi_latent_width: int,
        dot_prod_dim: int,
        n_heads: int,
        attn_dropout: float,
        latent_width: int,
        phi_dropout: float,
        n_rho_layers: int,
        rho_width: int,
        rho_dropout: float,
        max_timescale: float,
        n_positional_dims: int,
        demo_dim: int = 1,
    ):
        super().__init__()
        self.n_modalities = int(n_modalities)
        self.latent_width = int(latent_width)
        self.n_heads = int(n_heads)
        self.demo_dim = int(demo_dim)

        self.positional_encoding = PositionalEncoding(max_timescale, n_positional_dims)
        self.input_dim = self.positional_encoding.output_dim + 1 + self.n_modalities

        self.demo_encoder = nn.Sequential(
            nn.Linear(self.demo_dim, phi_width),
            nn.ReLU(),
            nn.Linear(phi_width, self.input_dim),
        )
        self.demo_encoder.apply(init_keras_he_uniform)

        self.phi = build_dense_dropout_with_output(
            input_dim=self.input_dim,
            n_layers=n_phi_layers,
            width=phi_width,
            dropout=phi_dropout,
            output_dim=latent_width,
        )
        self.attention = SetAttentionLayer(
            input_dim=self.input_dim,
            n_layers=n_psi_layers,
            width=psi_width,
            latent_width=psi_latent_width,
            dot_prod_dim=dot_prod_dim,
            n_heads=n_heads,
            attn_dropout=attn_dropout,
        )
        self.aggregation = SegmentAggregation("sum")
        self.rho = build_dense_dropout_model(
            input_dim=latent_width * n_heads,
            n_layers=n_rho_layers,
            width=rho_width,
            dropout=rho_dropout,
        )
        self.output_dim = rho_width if n_rho_layers > 0 else latent_width * n_heads

    def forward(self, x: Tensor, x_mark: Tensor, x_mask: Tensor | None = None) -> Tensor:
        return self.encode_padded(x, x_mark, x_mask)

    def encode_padded(self, x: Tensor, x_mark: Tensor, x_mask: Tensor | None = None) -> Tensor:
        batch_size, seq_len, n_modalities = x.shape
        if n_modalities != self.n_modalities:
            raise ValueError(f"Expected {self.n_modalities} variables, got {n_modalities}.")

        x = torch.nan_to_num(x.float())
        x_mask = torch.ones_like(x) if x_mask is None else x_mask.float()
        x_mark = x_mark.float()
        if x_mark.ndim == 2:
            x_mark = x_mark.unsqueeze(-1)
        x_mark = x_mark[..., :1]

        obs_batch, obs_time, obs_var = (x_mask > 0).nonzero(as_tuple=True)
        obs_times = x_mark[obs_batch, obs_time]
        obs_values = x[obs_batch, obs_time, obs_var].unsqueeze(-1)
        obs_features = torch.cat(
            [
                self.positional_encoding(obs_times),
                obs_values,
                F.one_hot(obs_var.long(), self.n_modalities).to(dtype=x.dtype),
            ],
            dim=-1,
        )

        demo_encoded = self.demo_encoder(x.new_zeros(batch_size, self.demo_dim))
        elements: list[Tensor] = []
        segment_parts: list[Tensor] = []
        for batch_idx in range(batch_size):
            elements.append(demo_encoded[batch_idx : batch_idx + 1])
            in_batch = obs_batch == batch_idx
            if in_batch.any():
                elements.append(obs_features[in_batch])
            count = 1 + int(in_batch.sum().item())
            segment_parts.append(torch.full((count,), batch_idx, dtype=torch.long, device=x.device))

        collected_values = torch.cat(elements, dim=0)
        segment_ids = torch.cat(segment_parts, dim=0)

        encoded = self.phi(collected_values)
        attentions = self.attention(collected_values, segment_ids, batch_size)
        weighted_values = [encoded * attention for attention in attentions]
        aggregated_values = self.aggregation(torch.cat(weighted_values, dim=-1), segment_ids, batch_size)
        return self.rho(aggregated_values)


class DeepSetAttentionForecast(nn.Module):
    def __init__(
        self,
        n_modalities: int,
        n_phi_layers: int,
        phi_width: int,
        n_psi_layers: int,
        psi_width: int,
        psi_latent_width: int,
        dot_prod_dim: int,
        n_heads: int,
        attn_dropout: float,
        latent_width: int,
        phi_dropout: float,
        n_rho_layers: int,
        rho_width: int,
        rho_dropout: float,
        max_timescale: float,
        n_positional_dims: int,
    ):
        super().__init__()
        self.n_modalities = int(n_modalities)
        self.encoder = DeepSetAttentionEncoder(
            n_modalities=n_modalities,
            n_phi_layers=n_phi_layers,
            phi_width=phi_width,
            n_psi_layers=n_psi_layers,
            psi_width=psi_width,
            psi_latent_width=psi_latent_width,
            dot_prod_dim=dot_prod_dim,
            n_heads=n_heads,
            attn_dropout=attn_dropout,
            latent_width=latent_width,
            phi_dropout=phi_dropout,
            n_rho_layers=n_rho_layers,
            rho_width=rho_width,
            rho_dropout=rho_dropout,
            max_timescale=max_timescale,
            n_positional_dims=n_positional_dims,
        )
        self.positional_encoding = self.encoder.positional_encoding
        head_input_dim = self.encoder.output_dim + self.positional_encoding.output_dim + self.n_modalities
        self.forecast_head = nn.Sequential(
            nn.Linear(head_input_dim, rho_width),
            nn.ReLU(),
            nn.Dropout(rho_dropout),
            nn.Linear(rho_width, 1),
        )
        self.forecast_head.apply(init_keras_he_uniform)

    def forward(self, x: Tensor, x_mark: Tensor, x_mask: Tensor | None, y_mark: Tensor) -> Tensor:
        context = self.encoder.encode_padded(x, x_mark, x_mask)

        if y_mark.ndim == 2:
            y_mark = y_mark.unsqueeze(-1)
        y_mark = y_mark.float()[..., :1]
        batch_size, pred_len = y_mark.shape[:2]

        target_time = self.positional_encoding(y_mark).unsqueeze(2).expand(-1, -1, self.n_modalities, -1)
        target_var = F.one_hot(
            torch.arange(self.n_modalities, device=x.device),
            self.n_modalities,
        ).to(dtype=x.dtype)
        target_var = target_var.view(1, 1, self.n_modalities, self.n_modalities).expand(batch_size, pred_len, -1, -1)
        context = context.view(batch_size, 1, 1, -1).expand(-1, pred_len, self.n_modalities, -1)

        decoder_input = torch.cat([context, target_time, target_var], dim=-1)
        return self.forecast_head(decoder_input).squeeze(-1)
