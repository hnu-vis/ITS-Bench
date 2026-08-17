"""Small, dependency-light one-dimensional temporal KDE utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


Bandwidth = Literal["silverman", "scott"] | float
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class DensityConfig:
    bandwidth: Bandwidth = "silverman"
    density_epsilon: float = 1e-8
    grid_size: int = 512
    domain: tuple[float, float] = (0.0, 1.0)

    def validate(self) -> None:
        lower, upper = self.domain
        if not np.isfinite([lower, upper]).all() or upper <= lower:
            raise ValueError("density domain must contain two finite increasing values")
        if not np.isfinite(self.density_epsilon) or self.density_epsilon <= 0:
            raise ValueError("density_epsilon must be finite and positive")
        if self.grid_size < 32:
            raise ValueError("density grid_size must be at least 32")
        if isinstance(self.bandwidth, str):
            if self.bandwidth not in {"silverman", "scott"}:
                raise ValueError("bandwidth must be silverman, scott, or a positive float")
        elif not np.isfinite(self.bandwidth) or float(self.bandwidth) <= 0:
            raise ValueError("fixed bandwidth must be finite and positive")


class GaussianKDE1D:
    """Gaussian KDE with Scott, robust Silverman, or fixed bandwidth.

    Timestamp events are deduplicated deliberately: a wide variable mask must
    not turn one timestamp into several sampling events.
    """

    def __init__(self, samples: ArrayLike, config: DensityConfig) -> None:
        config.validate()
        values = np.asarray(samples, dtype=np.float64).reshape(-1)
        values = np.unique(values[np.isfinite(values)])
        if values.size == 0:
            raise ValueError("KDE requires at least one finite timestamp")
        lower, upper = config.domain
        tolerance = max(1.0, upper - lower) * 1e-7
        if values.min() < lower - tolerance or values.max() > upper + tolerance:
            raise ValueError(f"timestamps fall outside density domain {config.domain}")
        self.samples = np.clip(values, lower, upper)
        self.config = config
        self.bandwidth = self._select_bandwidth(config.bandwidth)

    def _select_bandwidth(self, bandwidth: Bandwidth) -> float:
        if not isinstance(bandwidth, str):
            return float(bandwidth)
        n = self.samples.size
        width = self.config.domain[1] - self.config.domain[0]
        if n < 2:
            return max(width / 20.0, 1e-6)
        std = float(np.std(self.samples, ddof=1))
        if bandwidth == "scott":
            scale = std
            factor = n ** (-1.0 / 5.0)
        else:
            q25, q75 = np.quantile(self.samples, [0.25, 0.75])
            robust_scale = float((q75 - q25) / 1.34)
            positive_scales = [value for value in (std, robust_scale) if value > 0]
            scale = min(positive_scales) if positive_scales else 0.0
            factor = 0.9 * n ** (-1.0 / 5.0)
        fallback = width / max(20.0, 2.0 * n)
        return max(scale * factor, fallback, 1e-6)

    def evaluate(self, points: ArrayLike, *, chunk_size: int = 8192) -> FloatArray:
        query = np.asarray(points, dtype=np.float64)
        flat = query.reshape(-1)
        result = np.empty(flat.size, dtype=np.float64)
        normalizer = self.bandwidth * np.sqrt(2.0 * np.pi) * self.samples.size
        for start in range(0, flat.size, chunk_size):
            stop = min(start + chunk_size, flat.size)
            z = (flat[start:stop, None] - self.samples[None, :]) / self.bandwidth
            result[start:stop] = np.exp(-0.5 * z * z).sum(axis=1) / normalizer
        return result.reshape(query.shape)


class GlobalMixtureDensity:
    """Equal-sample mixture p_T = S^-1 sum_s p_s, interpolated on a grid."""

    def __init__(self, sample_kdes: list[GaussianKDE1D], config: DensityConfig) -> None:
        if not sample_kdes:
            raise ValueError("global temporal density requires at least one sample KDE")
        config.validate()
        self.config = config
        self.grid = np.linspace(config.domain[0], config.domain[1], config.grid_size)
        accumulator = np.zeros(config.grid_size, dtype=np.float64)
        for kde in sample_kdes:
            accumulator += kde.evaluate(self.grid)
        self.density = accumulator / len(sample_kdes)

    def evaluate(self, points: ArrayLike) -> FloatArray:
        values = np.asarray(points, dtype=np.float64)
        return np.interp(values, self.grid, self.density).astype(np.float64, copy=False)


def normalize_forecast_times(
    times: ArrayLike,
    interval: tuple[float, float],
    *,
    tolerance: float = 1e-6,
) -> FloatArray:
    """Map a shared protocol-level future interval to [0, 1]."""

    values = np.asarray(times, dtype=np.float64)
    lower, upper = interval
    if not np.isfinite([lower, upper]).all() or upper <= lower:
        raise ValueError("forecast interval must contain two finite increasing values")
    normalized = (values - lower) / (upper - lower)
    finite = np.isfinite(normalized)
    if finite.any() and (normalized[finite].min() < -tolerance or normalized[finite].max() > 1 + tolerance):
        raise ValueError("timestamps fall outside the configured forecast interval")
    return np.clip(normalized, 0.0, 1.0)


__all__ = [
    "Bandwidth",
    "DensityConfig",
    "GaussianKDE1D",
    "GlobalMixtureDensity",
    "normalize_forecast_times",
]
