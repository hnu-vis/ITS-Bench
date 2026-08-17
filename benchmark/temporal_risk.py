"""Sample-wise observed, global-time, and continuous-time risk estimators."""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .temporal_density import DensityConfig, GaussianKDE1D, GlobalMixtureDensity


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
METRIC_NAMES = (
    "obs_mse",
    "obs_mae",
    "global_mse",
    "global_mae",
    "ct_mse",
    "ct_mae",
    "gap_dep",
    "gap_time",
)


@dataclass(frozen=True)
class ForecastSample:
    times: ArrayLike
    prediction: ArrayLike
    target: ArrayLike
    mask: ArrayLike
    sample_id: str | int | None = None


@dataclass(frozen=True)
class TemporalRiskConfig:
    bandwidth: str | float = "silverman"
    density_epsilon: float = 1e-8
    density_grid_size: int = 512
    weight_clip: Literal["none", "value", "quantile"] = "none"
    weight_clip_value: float | None = None
    weight_clip_quantile: float | None = None
    gap_tolerance: float = 1e-10
    time_normalization: str = "protocol_future_interval_to_[0,1]"
    aggregation_strategy: str = "sample-wise_then_sample_mean"

    def validate(self) -> None:
        DensityConfig(self.bandwidth, self.density_epsilon, self.density_grid_size).validate()
        if self.weight_clip not in {"none", "value", "quantile"}:
            raise ValueError("weight_clip must be none, value, or quantile")
        if self.weight_clip == "value" and (
            self.weight_clip_value is None
            or not np.isfinite(self.weight_clip_value)
            or self.weight_clip_value <= 0
        ):
            raise ValueError("weight_clip_value must be positive when value clipping is enabled")
        if self.weight_clip == "quantile" and (
            self.weight_clip_quantile is None
            or not 0 < self.weight_clip_quantile <= 1
        ):
            raise ValueError("weight_clip_quantile must lie in (0, 1]")
        if not np.isfinite(self.gap_tolerance) or self.gap_tolerance < 0:
            raise ValueError("gap_tolerance must be finite and non-negative")


@dataclass
class _PreparedSample:
    sample_id: str | int | None
    times: FloatArray
    squared_error: FloatArray
    absolute_error: FloatArray
    mask: BoolArray
    kde: GaussianKDE1D


def _prepare(sample: ForecastSample, density_config: DensityConfig) -> _PreparedSample:
    prediction, target = np.broadcast_arrays(
        np.asarray(sample.prediction, dtype=np.float64),
        np.asarray(sample.target, dtype=np.float64),
    )
    if prediction.ndim == 1:
        prediction = prediction[:, None]
        target = target[:, None]
    if prediction.ndim != 2:
        raise ValueError("each prediction and target must have shape [time, variable]")
    try:
        mask = np.broadcast_to(np.asarray(sample.mask, dtype=bool), prediction.shape).copy()
    except ValueError as exc:
        raise ValueError("sample mask is not broadcastable to prediction") from exc
    times = np.asarray(sample.times, dtype=np.float64).reshape(-1)
    if times.size != prediction.shape[0]:
        raise ValueError("the timestamp count must match the prediction time dimension")
    row_valid = mask.any(axis=1)
    if not row_valid.any():
        raise ValueError(f"sample {sample.sample_id!r} contains no valid targets")
    if not np.isfinite(times[row_valid]).all():
        raise ValueError("valid target timestamps must be finite")
    if not np.isfinite(prediction[mask]).all() or not np.isfinite(target[mask]).all():
        raise ValueError("valid predictions and targets must be finite")
    error = prediction - target
    return _PreparedSample(
        sample_id=sample.sample_id,
        times=times,
        squared_error=error * error,
        absolute_error=np.abs(error),
        mask=mask,
        kde=GaussianKDE1D(times[row_valid], density_config),
    )


def _clip(weights: FloatArray, config: TemporalRiskConfig) -> FloatArray:
    if config.weight_clip == "none":
        return weights
    if config.weight_clip == "value":
        threshold = float(config.weight_clip_value)
    else:
        threshold = float(np.quantile(weights, float(config.weight_clip_quantile)))
    return np.minimum(weights, threshold)


def _weighted_mean(loss: FloatArray, mask: BoolArray, temporal_weights: FloatArray) -> float:
    weights = np.broadcast_to(temporal_weights[:, None], loss.shape)[mask]
    denominator = float(weights.sum())
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("self-normalized importance denominator is not positive and finite")
    return float(np.dot(loss[mask], weights) / denominator)


def _weight_diagnostics(weights: list[FloatArray]) -> dict[str, float]:
    flat = np.concatenate(weights)
    ess = [float(value.sum() ** 2 / np.square(value).sum()) for value in weights]
    return {
        "mean_weight": float(flat.mean()),
        "max_weight": float(flat.max()),
        "weight_std": float(flat.std()),
        "effective_sample_size": float(np.mean(ess)),
        "min_effective_sample_size": float(np.min(ess)),
    }


def evaluate_temporal_risks(
    samples: list[ForecastSample],
    config: TemporalRiskConfig | None = None,
    *,
    sample_density_values: list[ArrayLike] | None = None,
    global_density_values: list[ArrayLike] | None = None,
) -> dict[str, object]:
    """Compute all eight benchmark outputs.

    Density overrides are intended for analytic unit tests and known sampling
    designs. Production evaluation leaves them unset and uses per-sample KDEs.
    """

    config = config or TemporalRiskConfig()
    config.validate()
    if not samples:
        raise ValueError("temporal risk evaluation requires at least one sample")
    density_config = DensityConfig(config.bandwidth, config.density_epsilon, config.density_grid_size)
    prepared = [_prepare(sample, density_config) for sample in samples]
    if sample_density_values is not None and len(sample_density_values) != len(prepared):
        raise ValueError("sample density override count does not match samples")
    if global_density_values is not None and len(global_density_values) != len(prepared):
        raise ValueError("global density override count does not match samples")
    global_density = None if global_density_values is not None else GlobalMixtureDensity(
        [sample.kde for sample in prepared], density_config
    )

    per_sample: list[dict[str, float | str | int | None]] = []
    sample_densities: list[FloatArray] = []
    global_densities: list[FloatArray] = []
    global_weights: list[FloatArray] = []
    ct_weights: list[FloatArray] = []

    for index, sample in enumerate(prepared):
        row_valid = sample.mask.any(axis=1)
        active_times = sample.times[row_valid]
        p_sample = (
            sample.kde.evaluate(active_times)
            if sample_density_values is None
            else np.asarray(sample_density_values[index], dtype=np.float64).reshape(-1)
        )
        p_global = (
            global_density.evaluate(active_times)
            if global_density_values is None
            else np.asarray(global_density_values[index], dtype=np.float64).reshape(-1)
        )
        if p_sample.size != active_times.size or p_global.size != active_times.size:
            raise ValueError("density values must match the number of valid timestamp rows")
        if not np.isfinite(p_sample).all() or not np.isfinite(p_global).all():
            raise ValueError("density values must be finite")
        p_sample = np.maximum(p_sample, config.density_epsilon)
        p_global = np.maximum(p_global, config.density_epsilon)

        w_global = _clip(p_global / p_sample, config)
        w_ct = _clip(1.0 / p_sample, config)
        expanded_global = np.zeros(sample.times.size, dtype=np.float64)
        expanded_ct = np.zeros(sample.times.size, dtype=np.float64)
        expanded_global[row_valid] = w_global
        expanded_ct[row_valid] = w_ct

        obs_mse = float(sample.squared_error[sample.mask].mean())
        obs_mae = float(sample.absolute_error[sample.mask].mean())
        row = {
            "sample_id": sample.sample_id,
            "obs_mse": obs_mse,
            "obs_mae": obs_mae,
            "global_mse": _weighted_mean(sample.squared_error, sample.mask, expanded_global),
            "global_mae": _weighted_mean(sample.absolute_error, sample.mask, expanded_global),
            "ct_mse": _weighted_mean(sample.squared_error, sample.mask, expanded_ct),
            "ct_mae": _weighted_mean(sample.absolute_error, sample.mask, expanded_ct),
        }
        per_sample.append(row)
        sample_densities.append(p_sample)
        global_densities.append(p_global)
        global_weights.append(w_global)
        ct_weights.append(w_ct)

    metrics = {
        name: float(np.mean([float(row[name]) for row in per_sample]))
        for name in ("obs_mse", "obs_mae", "global_mse", "global_mae", "ct_mse", "ct_mae")
    }
    metrics["gap_dep"] = metrics["obs_mse"] - metrics["global_mse"]
    metrics["gap_time"] = metrics["global_mse"] - metrics["ct_mse"]
    decomposition_error = abs(
        (metrics["obs_mse"] - metrics["ct_mse"])
        - (metrics["gap_dep"] + metrics["gap_time"])
    )
    if decomposition_error > config.gap_tolerance:
        warnings.warn(
            f"gap decomposition error {decomposition_error:.3e} exceeds tolerance {config.gap_tolerance:.3e}",
            RuntimeWarning,
            stacklevel=2,
        )

    density_flat = np.concatenate(sample_densities)
    return {
        **metrics,
        "density_diagnostics": {
            "min_density": float(density_flat.min()),
            "max_density": float(density_flat.max()),
            "mean_density": float(density_flat.mean()),
            "min_global_density": float(np.concatenate(global_densities).min()),
            "max_global_density": float(np.concatenate(global_densities).max()),
        },
        "importance_weight_diagnostics": {
            "global": _weight_diagnostics(global_weights),
            "continuous_time": _weight_diagnostics(ct_weights),
        },
        "gap_decomposition_error": decomposition_error,
        "metric_config": asdict(config),
        "num_samples": len(prepared),
        "per_sample": per_sample,
    }


def complete_metric_result(payload: object) -> bool:
    """Return whether a persisted JSON payload has all finite benchmark metrics."""

    if not isinstance(payload, dict):
        return False
    try:
        return all(np.isfinite(float(payload[name])) for name in METRIC_NAMES)
    except (KeyError, TypeError, ValueError):
        return False


__all__ = [
    "METRIC_NAMES",
    "ForecastSample",
    "TemporalRiskConfig",
    "complete_metric_result",
    "evaluate_temporal_risks",
]
