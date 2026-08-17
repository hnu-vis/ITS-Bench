from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from layers.SeFT import DeepSetAttentionForecast


class SeFT(nn.Module):
    """Benchmark adapter for the PyTorch SeFT implementation."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.features = getattr(args, "features", "M")

        d_model = int(getattr(args, "d_model", 128))
        n_layers = int(getattr(args, "n_layers", 3))
        n_heads = int(getattr(args, "n_heads", 1))
        dropout = float(getattr(args, "dropout", 0.0))
        te_dim = int(getattr(args, "te_dim", 4))

        if n_heads <= 0:
            raise ValueError("--n_heads must be positive for SeFT.")
        if d_model <= 0:
            raise ValueError("--d_model must be positive for SeFT.")

        self.model = DeepSetAttentionForecast(
            n_modalities=int(args.enc_in),
            n_phi_layers=n_layers,
            phi_width=d_model,
            n_psi_layers=max(1, int(getattr(args, "e_layers", 2))),
            psi_width=d_model,
            psi_latent_width=d_model,
            dot_prod_dim=int(getattr(args, "d_k", d_model)),
            n_heads=n_heads,
            attn_dropout=dropout,
            latent_width=d_model,
            phi_dropout=dropout,
            n_rho_layers=n_layers,
            rho_width=d_model,
            rho_dropout=dropout,
            max_timescale=100.0,
            n_positional_dims=te_dim,
        )

    def forward(
        self,
        x: Tensor,
        x_mark: Tensor | None = None,
        x_mask: Tensor | None = None,
        y: Tensor | None = None,
        y_mark: Tensor | None = None,
        y_mask: Tensor | None = None,
        **kwargs,
    ) -> dict[str, Tensor]:
        if y is None:
            raise ValueError("SeFT requires y from the benchmark batch to shape the forecast output.")
        if x_mark is None:
            x_mark = torch.linspace(0, 1, x.shape[1], device=x.device, dtype=x.dtype).view(1, -1, 1).expand(x.shape[0], -1, -1)
        if y_mark is None:
            y_mark = torch.linspace(0, 1, y.shape[1], device=y.device, dtype=y.dtype).view(1, -1, 1).expand(y.shape[0], -1, -1)
        if x_mask is None:
            x_mask = torch.ones_like(x)
        if y_mask is None:
            y_mask = torch.ones_like(y)

        pred = self.model(x=x, x_mark=x_mark, x_mask=x_mask, y_mark=y_mark)
        f_dim = -1 if self.features == "MS" else 0
        return {
            "pred": pred[:, :, f_dim:],
            "true": y[:, :, f_dim:],
            "mask": y_mask[:, :, f_dim:],
        }


