"""Irregular target-time designs used by the optional constructed datasets."""

from __future__ import annotations

import math

import numpy as np


def mixture_density(
    unit_times: np.ndarray,
    alpha: float,
    beta_a: float = 10.0,
    beta_b: float = 60.0,
) -> np.ndarray:
    """Evaluate alpha * Beta(a,b) + (1-alpha) * Uniform on [0,1]."""

    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must lie in [0, 1)")
    values = np.asarray(unit_times, dtype=np.float64)
    clipped = np.clip(values, 0.0, 1.0)
    log_normalizer = math.lgamma(beta_a + beta_b) - math.lgamma(beta_a) - math.lgamma(beta_b)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = np.exp(
            log_normalizer
            + (beta_a - 1.0) * np.log(clipped)
            + (beta_b - 1.0) * np.log1p(-clipped)
        )
    beta = np.where((values > 0.0) & (values < 1.0), beta, 0.0)
    density = alpha * beta + (1.0 - alpha)
    if not np.isfinite(density).all() or (density <= 0.0).any():
        raise ValueError("sampling density must be positive and finite")
    return density


def sample_continuous_mixture(
    rng: np.random.Generator,
    num_samples: int,
    num_targets: int,
    alpha: float,
    beta_a: float = 10.0,
    beta_b: float = 60.0,
) -> np.ndarray:
    """Draw sorted, strictly unique float32 timestamps for analytic curves."""

    output = np.empty((num_samples, num_targets), dtype=np.float32)
    for row_index in range(num_samples):
        for _ in range(100):
            values = rng.random(num_targets)
            choose_beta = rng.random(num_targets) < alpha
            values[choose_beta] = rng.beta(beta_a, beta_b, int(choose_beta.sum()))
            candidate = np.sort(values).astype(np.float32)
            if np.unique(candidate).size == num_targets:
                output[row_index] = candidate
                break
        else:
            raise RuntimeError("failed to draw unique float32 continuous timestamps")
    return output


def sample_grid_mixture(
    rng: np.random.Generator,
    unit_grid: np.ndarray,
    num_samples: int,
    num_targets: int,
    alpha: float,
    beta_a: float = 10.0,
    beta_b: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted sampling without replacement from a regular future grid."""

    grid = np.asarray(unit_grid, dtype=np.float32)
    if num_targets > grid.size:
        raise ValueError("num_targets cannot exceed the semi-synthetic future grid")
    probability = mixture_density(grid, alpha, beta_a, beta_b)
    probability /= probability.sum()
    indices = np.empty((num_samples, num_targets), dtype=np.int64)
    for row in range(num_samples):
        indices[row] = np.sort(
            rng.choice(grid.size, num_targets, replace=False, p=probability)
        )
    return grid[indices], indices


__all__ = ["mixture_density", "sample_continuous_mixture", "sample_grid_mixture"]
