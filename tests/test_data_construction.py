from __future__ import annotations

import numpy as np

from data_construction import synthetic_multiscale, synthetic_regime
from data_construction.sampling import (
    mixture_density,
    sample_continuous_mixture,
    sample_grid_mixture,
)


def test_analytic_generators_are_deterministic_and_finite():
    times = np.linspace(0.0, 1.0, 1001)[None, :]
    for generator, latent in (
        (synthetic_regime, np.array([[0.3, -0.5]])),
        (synthetic_multiscale, np.array([[0.3, -0.5, 0.7]])),
    ):
        first = generator.evaluate(times, latent)
        second = generator.evaluate(times, latent)
        np.testing.assert_array_equal(first, second)
        assert first.shape == (1, 1001, 3)
        assert np.isfinite(first).all()


def test_irregular_timestamp_designs_are_reproducible_and_unique():
    first = sample_continuous_mixture(np.random.default_rng(12026), 8, 16, 0.99)
    second = sample_continuous_mixture(np.random.default_rng(12026), 8, 16, 0.99)
    np.testing.assert_array_equal(first, second)
    assert all(np.unique(row).size == row.size for row in first)

    grid = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    sampled, indices = sample_grid_mixture(np.random.default_rng(12026), grid, 8, 16, 0.9)
    assert sampled.shape == indices.shape == (8, 16)
    assert all(np.unique(row).size == row.size for row in indices)
    assert np.all(mixture_density(grid, 0.99) > 0.0)
