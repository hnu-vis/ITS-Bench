"""Build the fixed seven-dataset review experiment matrix from run scripts."""

from __future__ import annotations

import argparse
import csv
import shlex
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (2024,)
MATRIX_FIELDS = (
    "model",
    "dataset",
    "seed",
    "train_required",
    "checkpoint_path",
    "evaluation_required",
    "status",
    "priority",
    "gpu",
    "start_time",
    "end_time",
    "runtime",
    "error_message",
    "script_path",
    "attempts",
    "estimated_runtime_seconds",
)


def _parse_script(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8").replace("\\\n", " ")
    tokens = shlex.split(text, comments=True, posix=True)
    try:
        start = tokens.index("run.py") + 1
    except ValueError:
        return {}

    result: dict[str, Any] = {}
    index = start
    while index < len(tokens):
        token = tokens[index]
        if not token.startswith("--"):
            index += 1
            continue
        key = token[2:].replace("-", "_")
        if index + 1 < len(tokens) and not tokens[index + 1].startswith("--"):
            result[key] = tokens[index + 1]
            index += 2
        else:
            result[key] = True
            index += 1
    return result


def scan_supported_combinations(root: Path = ROOT) -> list[dict[str, Any]]:
    """Return one parsed configuration for every packaged model-dataset pair."""

    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted((root / "scripts").glob("*/*.sh")):
        parsed = _parse_script(path)
        if not parsed.get("model") or not parsed.get("data"):
            continue
        parsed["script_path"] = str(path.relative_to(root))
        unique.setdefault((str(parsed["model"]), str(parsed["data"])), parsed)
    return list(unique.values())


def build_experiment_matrix(root: Path = ROOT) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in scan_supported_combinations(root):
        for seed in SEEDS:
            rows.append(
                {
                    "model": str(item["model"]),
                    "dataset": str(item["data"]),
                    "seed": seed,
                    "train_required": "true",
                    "checkpoint_path": "",
                    "evaluation_required": "true",
                    "status": "pending",
                    "priority": 1,
                    "gpu": "",
                    "start_time": "",
                    "end_time": "",
                    "runtime": "",
                    "error_message": "",
                    "script_path": item["script_path"],
                    "attempts": 0,
                    "estimated_runtime_seconds": "",
                }
            )
    rows.sort(key=lambda row: (row["dataset"], row["model"], int(row["seed"])))
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MATRIX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def generate(root: Path = ROOT) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Write the deterministic 9 × 7 × 1 review matrix.

    The first empty list preserves the full-repository function signature used
    by the launcher; checkpoint inventories are intentionally excluded from the
    compact review package.
    """

    matrix = build_experiment_matrix(root)
    _write_csv(root / "experiment_matrix.csv", matrix)
    return [], matrix


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the review experiment matrix")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    _, matrix = generate(args.root.resolve())
    print(f"experiment jobs: {len(matrix)}")


if __name__ == "__main__":
    main()
