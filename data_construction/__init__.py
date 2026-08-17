"""Optional synthetic and semi-synthetic dataset construction code."""

from . import synthetic_multiscale, synthetic_regime
from .semi_synthetic import load_complete_regular_table, make_bundle_arrays

__all__ = [
    "load_complete_regular_table",
    "make_bundle_arrays",
    "synthetic_multiscale",
    "synthetic_regime",
]
