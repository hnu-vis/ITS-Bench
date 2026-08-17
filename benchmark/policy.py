"""Dataset inclusion policy for the real irregular-time benchmark."""

from __future__ import annotations


# All four datasets packaged for review are naturally irregular and included.
EXCLUDED_REGULAR_DERIVED_DATASETS: frozenset[str] = frozenset()


def dataset_is_included(dataset: str) -> bool:
    return dataset not in EXCLUDED_REGULAR_DERIVED_DATASETS


__all__ = ["EXCLUDED_REGULAR_DERIVED_DATASETS", "dataset_is_included"]
