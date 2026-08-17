"""Semi-synthetic windows derived from complete regular forecasting tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd


def _derived_seed(base: int, *parts: int) -> int:
    sequence = np.random.SeedSequence([int(base), *map(int, parts)])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _window_starts(start: int, stop: int, window: int, count: int) -> np.ndarray:
    last = stop - window
    if last < start:
        raise ValueError("split is too short for the requested semi-synthetic window")
    capacity = last - start + 1
    if capacity < count:
        raise ValueError("split does not contain enough distinct window starts")
    values = np.rint(np.linspace(start, last, count)).astype(np.int64)
    if len(np.unique(values)) != count:
        raise RuntimeError("deterministic window selection produced duplicate starts")
    return values


def load_complete_regular_table(path: str | Path) -> tuple[np.ndarray, list[str]]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    frame = pd.read_csv(source)
    if "date" in frame.columns:
        frame = frame.drop(columns=["date"])
    frame = frame.apply(pd.to_numeric, errors="coerce")
    if frame.isna().any().any():
        missing = int(frame.isna().sum().sum())
        raise ValueError(f"raw regular table contains {missing} missing values: {source}")
    values = frame.to_numpy(dtype=np.float64)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError(f"regular table has no usable variables: {source}")
    return values, list(frame.columns)


def make_bundle_arrays(
    dataset_name: str,
    raw_path: str | Path,
    config: Mapping[str, Any],
    dataset_index: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Create deterministic train/val/test irregular windows from one regular table."""

    values, columns = load_complete_regular_table(raw_path)
    data = config["data"]
    n_rows = len(values)
    train_end = int(n_rows * float(data["train_ratio"]))
    val_end = train_end + int(n_rows * float(data["val_ratio"]))
    mean = values[:train_end].mean(axis=0)
    scale = values[:train_end].std(axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    normalized = ((values - mean) / scale).astype(np.float32)

    history = int(data["semi_history_length"])
    future = int(data["semi_future_length"])
    window = history + future
    context_count = int(data["num_context_points"])
    target_count = int(data["num_train_target_points"])
    split_specs = {
        "train": (0, train_end, int(data["num_train"]), 10),
        "val": (train_end, val_end, int(data["num_val"]), 20),
        "test": (val_end, n_rows, int(data["num_test"]), 30),
    }
    arrays: dict[str, np.ndarray] = {}
    base_seed = int(config["seed"])
    denominator = float(window - 1)
    reference_unit = np.linspace(0.0, 1.0, future, dtype=np.float32)
    reference_model = ((history + np.arange(future)) / denominator).astype(np.float32)

    for split, (lower, upper, count, split_part) in split_specs.items():
        starts = _window_starts(lower, upper, window, count)
        rng = np.random.default_rng(_derived_seed(base_seed, dataset_index, split_part))
        context_indices = np.empty((count, context_count), dtype=np.int64)
        target_indices = np.empty((count, target_count), dtype=np.int64)
        context_values = np.empty((count, context_count, normalized.shape[1]), dtype=np.float32)
        target_values = np.empty((count, target_count, normalized.shape[1]), dtype=np.float32)
        reference_values = np.empty((count, future, normalized.shape[1]), dtype=np.float32)
        for row, start in enumerate(starts):
            c_idx = np.sort(rng.choice(history, context_count, replace=False))
            t_idx = np.sort(rng.choice(future, target_count, replace=False))
            context_indices[row] = c_idx
            target_indices[row] = t_idx
            context_values[row] = normalized[start + c_idx]
            target_values[row] = normalized[start + history + t_idx]
            reference_values[row] = normalized[start + history : start + window]
        arrays[f"{split}_starts"] = starts
        arrays[f"{split}_context_times"] = (context_indices / denominator).astype(np.float32)
        arrays[f"{split}_context_values"] = context_values
        arrays[f"{split}_target_times"] = ((history + target_indices) / denominator).astype(np.float32)
        arrays[f"{split}_target_values"] = target_values
        arrays[f"{split}_latent"] = np.empty((count, 0), dtype=np.float32)
        if split == "test":
            arrays["reference_values"] = reference_values

    arrays["reference_unit_times"] = reference_unit
    arrays["reference_model_times"] = reference_model
    metadata = {
        "dataset": dataset_name,
        "data_type": "semi_synthetic",
        "n_variables": int(normalized.shape[1]),
        "variable_names": columns,
        "raw_path": str(Path(raw_path).resolve()),
        "raw_num_rows": n_rows,
        "split_ranges": {"train": [0, train_end], "val": [train_end, val_end], "test": [val_end, n_rows]},
        "scaler_mean": mean.tolist(),
        "scaler_scale": scale.tolist(),
        "history_length": history,
        "future_length": future,
    }
    return arrays, metadata


__all__ = ["load_complete_regular_table", "make_bundle_arrays"]
