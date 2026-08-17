"""Analytic regime-transition process used by Synthetic-Regime."""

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
    if values.shape[0] != effects.shape[0] or effects.shape[1] < 2:
        raise ValueError("times and two-dimensional latent effects must share a batch dimension")
    return values, effects


def _smoothstep(values: np.ndarray, start: float = 0.58, end: float = 0.68) -> np.ndarray:
    scaled = np.clip((values - start) / (end - start), 0.0, 1.0)
    return np.square(scaled) * (3.0 - 2.0 * scaled)


def evaluate(times: np.ndarray, latent: np.ndarray, _: Mapping[str, Any] | None = None) -> np.ndarray:
    """Evaluate the continuous three-channel ground truth at arbitrary times."""

    values, effects = _prepare(times, latent)
    t = values[..., None]
    z1 = effects[:, None, 0:1]
    z2 = effects[:, None, 1:2]
    baseline = np.concatenate(
        [
            0.10 * z1 + 0.015 * np.sin(2.0 * np.pi * t),
            0.10 * z2 + 0.012 * np.cos(2.0 * np.pi * t),
            0.07 * (z1 - z2) + 0.010 * np.sin(4.0 * np.pi * t),
        ],
        axis=-1,
    )
    origin = 0.64
    periodic = np.concatenate(
        [
            (0.48 + 0.04 * z2) * np.sin(2.0 * np.pi * 6.0 * (t - origin)),
            (0.44 + 0.04 * z1) * np.cos(2.0 * np.pi * 5.0 * (t - origin)),
            (0.40 + 0.03 * (z1 + z2)) * np.sin(2.0 * np.pi * 4.0 * (t - origin)),
        ],
        axis=-1,
    )
    return (baseline + _smoothstep(t) * periodic).astype(np.float32)


LATENT_DIM = 2

__all__ = ["LATENT_DIM", "evaluate"]
