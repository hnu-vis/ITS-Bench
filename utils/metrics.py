"""Masked metrics for irregular time-series forecasting."""

from __future__ import annotations

import torch
from torch import Tensor


def masked_mae(pred: Tensor, true: Tensor, mask: Tensor) -> Tensor:
    error = torch.abs(pred - true) * mask
    return error.sum() / mask.sum().clamp_min(1.0)


def masked_mse(pred: Tensor, true: Tensor, mask: Tensor) -> Tensor:
    error = torch.square(pred - true) * mask
    return error.sum() / mask.sum().clamp_min(1.0)


def masked_rmse(pred: Tensor, true: Tensor, mask: Tensor) -> Tensor:
    return torch.sqrt(masked_mse(pred, true, mask))


def metric(pred: Tensor, true: Tensor, mask: Tensor) -> dict[str, float]:
    mae = masked_mae(pred, true, mask)
    mse = masked_mse(pred, true, mask)
    rmse = torch.sqrt(mse)
    return {"mae": mae.item(), "mse": mse.item(), "rmse": rmse.item()}
