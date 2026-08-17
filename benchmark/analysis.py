"""Aggregate raw benchmark results and analyze rank/Gap changes."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.inventory import ROOT, SEEDS
from benchmark.policy import EXCLUDED_REGULAR_DERIVED_DATASETS
from benchmark.temporal_risk import METRIC_NAMES, complete_metric_result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields or ["dataset", "model"])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_raw(results_root: Path, *, include_excluded_datasets: bool = False) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted((results_root / "raw").glob("*/*/seed_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not complete_metric_result(payload):
            continue
        if not include_excluded_datasets and str(payload.get("dataset")) in EXCLUDED_REGULAR_DERIVED_DATASETS:
            continue
        payload["result_path"] = str(path)
        records.append(payload)
    return records


def aggregate(records: list[dict[str, Any]], results_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        grouped[(str(record["dataset"]), str(record["model"]))][int(record["seed"])] = record
    long_rows: list[dict[str, Any]] = []
    wide_rows: list[dict[str, Any]] = []
    for (dataset, model), seed_records in sorted(grouped.items()):
        wide: dict[str, Any] = {"dataset": dataset, "model": model, "num_seeds": len(seed_records)}
        for metric in METRIC_NAMES:
            values = [float(seed_records[seed][metric]) for seed in SEEDS if seed in seed_records]
            row: dict[str, Any] = {"dataset": dataset, "model": model, "metric": metric}
            for seed in SEEDS:
                row[f"seed_{seed}"] = seed_records.get(seed, {}).get(metric, "")
            row["mean"] = float(np.mean(values)) if values else ""
            row["std"] = float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else "")
            long_rows.append(row)
            wide[f"{metric}_mean"] = row["mean"]
            wide[f"{metric}_std"] = row["std"]
            for seed in SEEDS:
                wide[f"{metric}_seed_{seed}"] = row[f"seed_{seed}"]
        wide_rows.append(wide)
    _write_csv(results_root / "summary_metrics.csv", long_rows)
    _write_csv(results_root / "summary_metrics_wide.csv", wide_rows)
    return long_rows, wide_rows


def _ranks(values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(values, key=lambda model: (values[model], model))
    result: dict[str, float] = {}
    index = 0
    while index < len(ordered):
        stop = index + 1
        while stop < len(ordered) and values[ordered[stop]] == values[ordered[index]]:
            stop += 1
        rank = (index + 1 + stop) / 2.0
        for model in ordered[index:stop]:
            result[model] = rank
        index = stop
    return result


def _rank_comparison(a: dict[str, float], b: dict[str, float]) -> dict[str, Any]:
    models = sorted(set(a) & set(b))
    concordant = discordant = ties_a = ties_b = 0
    for i, left in enumerate(models):
        for right in models[i + 1 :]:
            sign_a = np.sign(a[left] - a[right])
            sign_b = np.sign(b[left] - b[right])
            if sign_a == 0:
                ties_a += 1
            if sign_b == 0:
                ties_b += 1
            if sign_a and sign_b:
                if sign_a == sign_b:
                    concordant += 1
                else:
                    discordant += 1
    denominator = np.sqrt((concordant + discordant + ties_a) * (concordant + discordant + ties_b))
    tau = (concordant - discordant) / denominator if denominator else float("nan")
    top_a = sorted(models, key=lambda model: (a[model], model))
    top_b = sorted(models, key=lambda model: (b[model], model))
    return {
        "kendall_tau": float(tau),
        "pairwise_ranking_flips": discordant,
        "num_model_pairs": len(models) * (len(models) - 1) // 2,
        "top1_consistency": int(bool(top_a) and top_a[0] == top_b[0]),
        "top3_consistency": int(set(top_a[:3]) == set(top_b[:3])),
        "top3_overlap": len(set(top_a[:3]) & set(top_b[:3])),
        "num_models": len(models),
    }


def ranking_analysis(wide_rows: list[dict[str, Any]], results_root: Path) -> list[dict[str, Any]]:
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in wide_rows:
        by_dataset[str(row["dataset"])].append(row)
    comparisons = (("obs", "global"), ("obs", "ct"), ("global", "ct"))
    output: list[dict[str, Any]] = []
    rank_cache: dict[tuple[str, str], dict[str, float]] = {}
    for dataset, rows in sorted(by_dataset.items()):
        for loss in ("mse", "mae"):
            values: dict[str, dict[str, float]] = {}
            for target in ("obs", "global", "ct"):
                key = f"{target}_{loss}_mean"
                values[target] = {str(row["model"]): float(row[key]) for row in rows if row.get(key) != ""}
                rank_cache[(dataset, f"{target}_{loss}")] = _ranks(values[target])
            for left, right in comparisons:
                output.append(
                    {
                        "dataset": dataset,
                        "loss": loss,
                        "metric_a": f"{left}_{loss}",
                        "metric_b": f"{right}_{loss}",
                        **_rank_comparison(values[left], values[right]),
                    }
                )
    _write_csv(results_root / "ranking_analysis.csv", output)
    _ranking_plots(output, rank_cache, results_root)
    return output


def gap_analysis(wide_rows: list[dict[str, Any]], results_root: Path) -> list[dict[str, Any]]:
    output = [
        {
            "dataset": row["dataset"],
            "model": row["model"],
            "gap_dep_mean": row["gap_dep_mean"],
            "gap_dep_std": row["gap_dep_std"],
            "gap_time_mean": row["gap_time_mean"],
            "gap_time_std": row["gap_time_std"],
            "total_gap": float(row["obs_mse_mean"]) - float(row["ct_mse_mean"]),
        }
        for row in wide_rows
    ]
    _write_csv(results_root / "gap_analysis.csv", output)
    _gap_plot(output, results_root)
    return output


def _ranking_plots(rows: list[dict[str, Any]], ranks: dict[tuple[str, str], dict[str, float]], results_root: Path) -> None:
    if not rows:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    figure_dir = results_root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    datasets = sorted({str(row["dataset"]) for row in rows})
    labels = ["obs-global MSE", "obs-ct MSE", "global-ct MSE", "obs-global MAE", "obs-ct MAE", "global-ct MAE"]
    matrix = np.full((len(datasets), len(labels)), np.nan)
    lookup = {(row["dataset"], row["metric_a"], row["metric_b"]): row["kendall_tau"] for row in rows}
    columns = [("obs_mse", "global_mse"), ("obs_mse", "ct_mse"), ("global_mse", "ct_mse"), ("obs_mae", "global_mae"), ("obs_mae", "ct_mae"), ("global_mae", "ct_mae")]
    for i, dataset in enumerate(datasets):
        for j, pair in enumerate(columns):
            matrix[i, j] = lookup.get((dataset, *pair), np.nan)
    fig, ax = plt.subplots(figsize=(11, max(4, 0.35 * len(datasets))))
    image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(datasets)), datasets)
    ax.set_title("Kendall tau across target time distributions")
    fig.colorbar(image, ax=ax, label="Kendall tau")
    fig.tight_layout()
    fig.savefig(figure_dir / "ranking_heatmap.png", dpi=180)
    plt.close(fig)

    models = sorted({model for (dataset, metric), mapping in ranks.items() if metric.endswith("mse") for model in mapping})
    mean_ranks: dict[str, list[float]] = {model: [] for model in models}
    fig, ax = plt.subplots(figsize=(max(8, len(models) * 0.45), 5))
    for model in models:
        points = []
        for metric in ("obs_mse", "global_mse", "ct_mse"):
            values = [mapping[model] for (dataset, name), mapping in ranks.items() if name == metric and model in mapping]
            points.append(float(np.mean(values)) if values else np.nan)
        mean_ranks[model] = points
        ax.plot(range(3), points, marker="o", alpha=0.75, label=model)
    ax.set_xticks(range(3), ["Observed", "Global-time", "Continuous-time"])
    ax.invert_yaxis()
    ax.set_ylabel("Mean rank across datasets (lower is better)")
    ax.set_title("MSE rank changes")
    ax.legend(ncol=max(1, min(4, len(models) // 4)), fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(figure_dir / "rank_change_plot.png", dpi=180)
    plt.close(fig)


def _gap_plot(rows: list[dict[str, Any]], results_root: Path) -> None:
    if not rows:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    datasets = sorted({str(row["dataset"]) for row in rows})
    models = sorted({str(row["model"]) for row in rows})
    lookup = {(str(row["model"]), str(row["dataset"])): row for row in rows}
    matrices = []
    for field in ("gap_dep_mean", "gap_time_mean"):
        matrices.append(np.array([[float(lookup.get((model, dataset), {}).get(field, np.nan)) for dataset in datasets] for model in models]))
    limit = max(np.nanmax(np.abs(matrix)) for matrix in matrices)
    limit = max(float(limit), 1e-12)
    fig, axes = plt.subplots(2, 1, figsize=(max(10, 0.65 * len(datasets)), max(7, 0.5 * len(models))), sharex=True)
    for ax, matrix, title in zip(axes, matrices, ["Sampling-dependence gap", "Temporal-distribution gap"]):
        image = ax.imshow(matrix, cmap="coolwarm", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_yticks(range(len(models)), models)
        ax.set_title(title)
        fig.colorbar(image, ax=ax, fraction=0.02)
    axes[-1].set_xticks(range(len(datasets)), datasets, rotation=45, ha="right")
    fig.tight_layout()
    figure_dir = results_root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / "gap_heatmap.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate temporal benchmark results")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--include-excluded-datasets", action="store_true")
    args = parser.parse_args()
    records = load_raw(args.results_root, include_excluded_datasets=args.include_excluded_datasets)
    _, wide = aggregate(records, args.results_root)
    ranking_analysis(wide, args.results_root)
    gap_analysis(wide, args.results_root)
    print(f"aggregated {len(records)} valid seed results across {len(wide)} model-dataset groups")


if __name__ == "__main__":
    main()
