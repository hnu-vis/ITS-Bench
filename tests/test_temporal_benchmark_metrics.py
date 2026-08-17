from __future__ import annotations

import numpy as np

from benchmark.temporal_density import DensityConfig, GaussianKDE1D
from benchmark.temporal_risk import ForecastSample, TemporalRiskConfig, evaluate_temporal_risks


def _sample(times, errors, mask=None, sample_id=None):
    errors = np.asarray(errors, dtype=float)
    if errors.ndim == 1:
        errors = errors[:, None]
    if mask is None:
        mask = np.ones_like(errors, dtype=bool)
    return ForecastSample(
        times=np.asarray(times, dtype=float),
        prediction=errors,
        target=np.zeros_like(errors),
        mask=mask,
        sample_id=sample_id,
    )


def test_observation_risk_is_direct_sample_wise_mse_and_mae():
    samples = [
        _sample([0.1, 0.9], [1.0, 3.0]),
        _sample([0.2, 0.4, 0.6, 0.8], [2.0, 2.0, 2.0, 2.0]),
    ]
    result = evaluate_temporal_risks(samples)
    assert np.isclose(result["obs_mse"], ((1 + 9) / 2 + 4) / 2)
    assert np.isclose(result["obs_mae"], ((1 + 3) / 2 + 2) / 2)
    # This differs from flattening all six points, which protects E_X reduction.
    assert not np.isclose(result["obs_mse"], (1 + 9 + 4 * 4) / 6)


def test_uniform_sampling_makes_all_risks_equal():
    samples = [_sample([0.1, 0.3, 0.5, 0.7], [1, 2, 3, 4]), _sample([0.2, 0.4], [2, 5])]
    ones = [np.ones(4), np.ones(2)]
    result = evaluate_temporal_risks(samples, sample_density_values=ones, global_density_values=ones)
    for suffix in ("mse", "mae"):
        assert np.isclose(result[f"obs_{suffix}"], result[f"global_{suffix}"])
        assert np.isclose(result[f"obs_{suffix}"], result[f"ct_{suffix}"])
    assert abs(result["gap_dep"]) < 1e-12
    assert abs(result["gap_time"]) < 1e-12


def test_shared_nonuniform_sampling_has_zero_dependence_gap_but_time_gap():
    sample = _sample([0.1, 0.3, 0.7, 0.9], [1, 1, 3, 3])
    density = [np.array([3.0, 3.0, 1.0, 1.0])]
    result = evaluate_temporal_risks(
        [sample], sample_density_values=density, global_density_values=density
    )
    assert np.isclose(result["obs_mse"], result["global_mse"])
    assert abs(result["gap_dep"]) < 1e-12
    assert not np.isclose(result["global_mse"], result["ct_mse"])


def test_same_continuous_error_different_sampling_is_corrected_by_target_density():
    # Quadrature-like deterministic draws with known densities. Both samples
    # have the same l(t)=t continuous error curve but different p_s.
    quantiles = (np.arange(2000) + 0.5) / 2000
    times_a = np.sqrt(quantiles)  # p_A(t)=2t
    times_b = 1 - np.sqrt(1 - quantiles)  # p_B(t)=2(1-t)
    samples = [
        _sample(times_a, np.sqrt(times_a), sample_id="A"),
        _sample(times_b, np.sqrt(times_b), sample_id="B"),
    ]
    p_a = np.maximum(2 * times_a, 1e-8)
    p_b = np.maximum(2 * (1 - times_b), 1e-8)
    p_global_a = np.ones_like(times_a)
    p_global_b = np.ones_like(times_b)
    result = evaluate_temporal_risks(
        samples,
        sample_density_values=[p_a, p_b],
        global_density_values=[p_global_a, p_global_b],
    )
    per_sample = {row["sample_id"]: row for row in result["per_sample"]}
    assert abs(per_sample["A"]["obs_mse"] - per_sample["B"]["obs_mse"]) > 0.25
    assert np.isclose(per_sample["A"]["global_mse"], per_sample["B"]["global_mse"], atol=1e-2)
    assert np.isclose(per_sample["A"]["ct_mse"], per_sample["B"]["ct_mse"], atol=1e-2)


def test_mask_padding_and_variable_mask_do_not_create_timestamp_events():
    times = np.array([0.1, 0.4, 0.7, 0.99])
    prediction = np.array([[1.0, 100.0], [2.0, 3.0], [100.0, 4.0], [999.0, 999.0]])
    mask = np.array([[1, 0], [1, 1], [0, 1], [0, 0]], dtype=bool)
    sample = ForecastSample(times, prediction, np.zeros_like(prediction), mask, "masked")
    result = evaluate_temporal_risks([sample])
    assert np.isclose(result["obs_mse"], (1 + 4 + 9 + 16) / 4)

    expected = GaussianKDE1D([0.1, 0.4, 0.7], DensityConfig()).evaluate([0.1, 0.4, 0.7])
    assert np.isclose(result["density_diagnostics"]["min_density"], expected.min())
    assert result["num_samples"] == 1


def test_gap_decomposition_is_signed_and_exact():
    sample = _sample([0.1, 0.3, 0.8], [1, 2, 5])
    result = evaluate_temporal_risks(
        [sample],
        sample_density_values=[np.array([3.0, 2.0, 0.5])],
        global_density_values=[np.array([1.0, 1.0, 1.0])],
    )
    assert np.isclose(
        result["obs_mse"] - result["ct_mse"],
        result["gap_dep"] + result["gap_time"],
    )
    assert result["gap_decomposition_error"] < 1e-12


def test_density_bandwidth_rules_and_weight_clipping_are_configurable():
    values = np.linspace(0.1, 0.9, 10)
    for bandwidth in ("silverman", "scott", 0.075):
        kde = GaussianKDE1D(values, DensityConfig(bandwidth=bandwidth))
        assert kde.bandwidth > 0
        assert np.all(kde.evaluate(values) > 0)

    sample = _sample([0.1, 0.5, 0.9], [1, 2, 3])
    result = evaluate_temporal_risks(
        [sample],
        TemporalRiskConfig(weight_clip="value", weight_clip_value=10.0),
        sample_density_values=[np.array([1e-9, 1.0, 1.0])],
        global_density_values=[np.ones(3)],
    )
    assert result["importance_weight_diagnostics"]["global"]["max_weight"] <= 10.0
