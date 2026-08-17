"""Analytic multi-scale process used by Synthetic-Multiscale."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def _prepare(times: np.ndarray, latent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(times, dtype=np.float64)
    effects = np.asarray(latent, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if effects.ndim == 1:
        effects = effects[None, :]
    if values.shape[0] != effects.shape[0] or effects.shape[1] < 3:
        raise ValueError("times and three-dimensional latent effects must share a batch dimension")
    return values, effects


def evaluate(times: np.ndarray, latent: np.ndarray, _: Mapping[str, Any] | None = None) -> np.ndarray:
    """Evaluate the continuous three-channel ground truth at arbitrary times."""

    values, effects = _prepare(times, latent)
    t = values
    z1 = effects[:, 0:1]
    z2 = effects[:, 1:2]
    z3 = effects[:, 2:3]
    g0 = 0.25 * z1 + 0.18 * t + 0.32 * np.sin(2.0 * np.pi * 1.25 * t + 0.20 * z2)
    gh = 0.14 * (1.0 + 0.08 * z1) * np.sin(2.0 * np.pi * 8.0 * t + 0.25 * z3)
    center = 0.72 + 0.025 * np.tanh(z3)
    gb = 0.30 * (1.0 + 0.06 * z2) * np.exp(-np.square(t - center) / (2.0 * 0.055**2))
    y1 = g0 + gh + gb
    y2 = 0.75 * g0 - 0.80 * gh + 0.65 * gb + 0.08 * np.cos(2.0 * np.pi * 2.5 * t)
    y3 = (
        -0.45 * g0
        + 0.55 * gh
        - 0.70 * gb
        + 0.12 * t
        + 0.10 * np.sin(2.0 * np.pi * 0.75 * t + 0.30 * z1)
    )
    return np.stack([y1, y2, y3], axis=-1).astype(np.float32)


LATENT_DIM = 3

__all__ = ["LATENT_DIM", "evaluate"]
