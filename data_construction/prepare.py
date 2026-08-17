"""Standalone construction entry point; it is not called by run_all.sh."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from . import synthetic_multiscale, synthetic_regime
from .sampling import sample_continuous_mixture, sample_grid_mixture
from .semi_synthetic import make_bundle_arrays


SYNTHETIC_GENERATORS = {
    "Synthetic-Regime": synthetic_regime,
    "Synthetic-Multiscale": synthetic_multiscale,
}


def derived_seed(base: int, *parts: int) -> int:
    sequence = np.random.SeedSequence([int(base), *map(int, parts)])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _save_npz(path: Path, arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(
        temporary,
        **arrays,
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    temporary.replace(path)


def make_synthetic_arrays(
    name: str,
    *,
    seed: int,
    num_train: int,
    num_val: int,
    num_test: int,
    num_context: int,
    num_train_targets: int,
    context_end: float,
    context_noise_sigma: float,
    reference_grid_size: int,
    dataset_index: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Construct one analytic three-channel dataset at arbitrary timestamps."""

    generator = SYNTHETIC_GENERATORS[name]
    split_specs = {
        "train": (num_train, 10),
        "val": (num_val, 20),
        "test": (num_test, 30),
    }
    arrays: dict[str, np.ndarray] = {}
    for split, (count, split_part) in split_specs.items():
        rng = np.random.default_rng(derived_seed(seed, dataset_index, split_part))
        latent = rng.normal(size=(count, generator.LATENT_DIM)).astype(np.float32)
        context_times = np.sort(
            rng.uniform(0.0, context_end, size=(count, num_context)), axis=1
        ).astype(np.float32)
        context_values = generator.evaluate(context_times, latent)
        context_values += rng.normal(
            0.0, context_noise_sigma, size=context_values.shape
        ).astype(np.float32)
        target_unit = np.sort(rng.random((count, num_train_targets)), axis=1).astype(np.float32)
        target_times = (context_end + (1.0 - context_end) * target_unit).astype(np.float32)
        arrays[f"{split}_starts"] = np.arange(count, dtype=np.int64)
        arrays[f"{split}_context_times"] = context_times
        arrays[f"{split}_context_values"] = context_values
        arrays[f"{split}_target_times"] = target_times
        arrays[f"{split}_target_values"] = generator.evaluate(target_times, latent)
        arrays[f"{split}_latent"] = latent

    reference_unit = np.linspace(0.0, 1.0, reference_grid_size, dtype=np.float32)
    reference_model = (context_end + (1.0 - context_end) * reference_unit).astype(np.float32)
    reference_matrix = np.broadcast_to(
        reference_model[None, :], (num_test, reference_grid_size)
    )
    arrays["reference_unit_times"] = reference_unit
    arrays["reference_model_times"] = reference_model
    arrays["reference_values"] = generator.evaluate(reference_matrix, arrays["test_latent"])
    metadata = {
        "dataset": name,
        "data_type": "synthetic",
        "generator": "baseline_then_periodic"
        if name == "Synthetic-Regime"
        else "analytic_multiscale",
        "n_variables": 3,
        "latent_dim": generator.LATENT_DIM,
        "context_interval": [0.0, context_end],
        "future_interval": [context_end, 1.0],
        "seed": seed,
    }
    return arrays, metadata


def _semi_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "seed": args.seed,
        "data": {
            "num_train": args.num_train,
            "num_val": args.num_val,
            "num_test": args.num_test,
            "num_context_points": args.num_context_points,
            "num_train_target_points": args.num_train_target_points,
            "semi_history_length": args.semi_history_length,
            "semi_future_length": args.semi_future_length,
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
        },
    }


def _write_test_designs(
    name: str,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    args: argparse.Namespace,
    dataset_index: int,
) -> None:
    for alpha_index, alpha in enumerate(args.alphas, start=1):
        rng = np.random.default_rng(derived_seed(args.seed, 700, dataset_index, alpha_index))
        if metadata["data_type"] == "synthetic":
            unit_times = sample_continuous_mixture(
                rng,
                args.num_test,
                args.num_test_target_points,
                alpha,
                args.beta_a,
                args.beta_b,
            )
            lower, upper = map(float, metadata["future_interval"])
            model_times = (lower + (upper - lower) * unit_times).astype(np.float32)
            targets = SYNTHETIC_GENERATORS[name].evaluate(model_times, arrays["test_latent"])
            grid_indices = np.full(unit_times.shape, -1, dtype=np.int64)
        else:
            unit_times, grid_indices = sample_grid_mixture(
                rng,
                arrays["reference_unit_times"],
                args.num_test,
                args.num_test_target_points,
                alpha,
                args.beta_a,
                args.beta_b,
            )
            model_times = arrays["reference_model_times"][grid_indices].astype(np.float32)
            rows = np.arange(args.num_test)[:, None]
            targets = arrays["reference_values"][rows, grid_indices]
        _save_npz(
            args.output_dir / "test_timestamps" / f"{name}_alpha_{alpha:.2f}.npz",
            {
                "sample_ids": np.arange(args.num_test, dtype=np.int64),
                "unit_times": unit_times,
                "model_times": model_times,
                "target_values": targets.astype(np.float32),
                "grid_indices": grid_indices,
            },
            {
                "dataset": name,
                "data_type": metadata["data_type"],
                "alpha": alpha,
                "beta_a": args.beta_a,
                "beta_b": args.beta_b,
                "seed": args.seed,
                "sampling": "continuous_mixture"
                if metadata["data_type"] == "synthetic"
                else "weighted_without_replacement",
            },
        )


def prepare_synthetic(args: argparse.Namespace) -> None:
    for dataset_index, name in enumerate(SYNTHETIC_GENERATORS, start=1):
        arrays, metadata = make_synthetic_arrays(
            name,
            seed=args.seed,
            num_train=args.num_train,
            num_val=args.num_val,
            num_test=args.num_test,
            num_context=args.num_context_points,
            num_train_targets=args.num_train_target_points,
            context_end=args.synthetic_context_end,
            context_noise_sigma=args.context_noise_sigma,
            reference_grid_size=args.synthetic_reference_grid_size,
            dataset_index=dataset_index,
        )
        _save_npz(args.output_dir / "data" / f"{name}.npz", arrays, metadata)
        _write_test_designs(name, arrays, metadata, args, dataset_index)


def prepare_semi_synthetic(args: argparse.Namespace) -> None:
    raw_paths = {"ETTm1": args.ettm1_csv, "Weather": args.weather_csv}
    missing = [name for name, path in raw_paths.items() if path is None]
    if missing:
        raise ValueError(
            "semi-synthetic construction requires "
            + ", ".join(f"--{name.lower()}-csv" for name in missing)
        )
    config = _semi_config(args)
    for dataset_index, (name, raw_path) in enumerate(raw_paths.items(), start=3):
        assert raw_path is not None
        arrays, metadata = make_bundle_arrays(name, raw_path, config, dataset_index)
        metadata = {**metadata, "seed": args.seed}
        _save_npz(args.output_dir / "data" / f"{name}.npz", arrays, metadata)
        _write_test_designs(name, arrays, metadata, args, dataset_index)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optionally construct the two analytic and two semi-synthetic datasets."
    )
    parser.add_argument("--kind", choices=["synthetic", "semi-synthetic", "all"], required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("optional_generated_data"))
    parser.add_argument("--ettm1-csv", type=Path)
    parser.add_argument("--weather-csv", type=Path)
    parser.add_argument("--seed", type=int, default=12026)
    parser.add_argument("--num-train", type=int, default=512)
    parser.add_argument("--num-val", type=int, default=128)
    parser.add_argument("--num-test", type=int, default=128)
    parser.add_argument("--num-context-points", type=int, default=16)
    parser.add_argument("--num-train-target-points", type=int, default=30)
    parser.add_argument("--num-test-target-points", type=int, default=128)
    parser.add_argument("--context-noise-sigma", type=float, default=0.002)
    parser.add_argument("--synthetic-context-end", type=float, default=0.5)
    parser.add_argument("--synthetic-reference-grid-size", type=int, default=4001)
    parser.add_argument("--semi-history-length", type=int, default=96)
    parser.add_argument("--semi-future-length", type=int, default=512)
    parser.add_argument("--train-ratio", type=float, default=0.6)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.5, 0.9, 0.99])
    parser.add_argument("--beta-a", type=float, default=10.0)
    parser.add_argument("--beta-b", type=float, default=60.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.kind in {"synthetic", "all"}:
        prepare_synthetic(args)
    if args.kind in {"semi-synthetic", "all"}:
        prepare_semi_synthetic(args)


if __name__ == "__main__":
    main()
