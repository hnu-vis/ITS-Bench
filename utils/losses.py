"""Loss factory for ITSF experiments."""

from __future__ import annotations

from collections.abc import Callable

from torch import Tensor

from utils.metrics import masked_mae, masked_mse


LossFn = Callable[[Tensor, Tensor, Tensor], Tensor]
MODEL_LOSS_NAMES = {"model"}


def is_model_loss(name: str) -> bool:
    return name.lower() in MODEL_LOSS_NAMES


def get_loss(name: str) -> LossFn:
    key = name.lower()
    if key in {"mse", "masked_mse"}:
        return masked_mse
    if key in {"mae", "masked_mae", "l1"}:
        return masked_mae
    if is_model_loss(key):
        raise ValueError("Model-defined loss should be read from outputs['loss'], not built by get_loss().")
    raise ValueError(f"Unknown loss: {name}")
