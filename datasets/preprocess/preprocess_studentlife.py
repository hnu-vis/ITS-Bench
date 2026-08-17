"""Preprocess StudentLife into an ITSF-friendly Parquet file.

The input is expected to be the processed StudentLife layout:

    rawdata/StudentLife/processed/<record_id>/time_series.csv

Each input row is already daily. The output keeps day as the time unit by
converting dates to per-record relative day indices. Non-empty feature values
are standardized feature-wise with (x - mean) / std.

The default sparse parquet schema is:
record_id,time,variable,value

The optional wide schema is:
record_id,time,act_on_bike,act_in_vehicle,...
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any


FEATURES = [
    "act_on_bike",
    "act_in_vehicle",
    "act_still",
    "loc_home_duration",
    "loc_study_duration",
    "loc_workout_duration",
    "sleep_duration",
    "unlock_num_ep_0",
    "act_walking",
]
HEADER = ["date_time", "record_id", *FEATURES]
Stats = tuple[dict[str, float], dict[str, float]]


@dataclass(frozen=True)
class DayPoint:
    record_id: str
    time: int
    values: dict[str, float]


def default_raw_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "rawdata" / "StudentLife" / "processed"


def default_output_path(output_format: str) -> Path:
    stem = "StudentLife_sparse" if output_format == "sparse" else "StudentLife"
    return Path(__file__).resolve().parents[1] / "processed" / "StudentLife" / f"{stem}.parquet"


def time_series_paths(raw_dir: Path) -> list[Path]:
    paths = sorted(raw_dir.glob("*/time_series.csv"))
    if not paths:
        raise FileNotFoundError(f"No StudentLife time_series.csv files found under {raw_dir}")
    return paths


def parse_value(value: str) -> float | None:
    value = value.strip()
    if value == "":
        return None
    return float(value)


def read_record_points(path: Path) -> list[DayPoint]:
    sums: dict[date, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: dict[date, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    first_day: date | None = None
    record_id: str | None = None

    with path.open("r", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames != HEADER:
            raise ValueError(f"Unexpected StudentLife header in {path}: {reader.fieldnames}")

        for line_number, row in enumerate(reader, start=2):
            row_record_id = row["record_id"]
            if record_id is None:
                record_id = row_record_id
            elif row_record_id != record_id:
                raise ValueError(f"Expected one record_id per file in {path}, got {row_record_id!r} at line {line_number}")

            day = date.fromisoformat(row["date_time"])
            first_day = day if first_day is None else min(first_day, day)

            for feature in FEATURES:
                value = parse_value(row[feature])
                if value is None:
                    continue
                sums[day][feature] += value
                counts[day][feature] += 1

    if record_id is None or first_day is None:
        return []

    points: list[DayPoint] = []
    for day in sorted(sums):
        values = {
            feature: sums[day][feature] / counts[day][feature]
            for feature in FEATURES
            if counts[day].get(feature, 0) > 0
        }
        if values:
            points.append(DayPoint(record_id=record_id, time=(day - first_day).days, values=values))
    return points


def iter_day_points(paths: list[Path]) -> Iterator[DayPoint]:
    for path in paths:
        yield from read_record_points(path)


def fit_standardization(paths: list[Path]) -> Stats:
    sums = {feature: 0.0 for feature in FEATURES}
    squares = {feature: 0.0 for feature in FEATURES}
    ns = {feature: 0 for feature in FEATURES}
    found_value = False

    for point in iter_day_points(paths):
        for feature, value in point.values.items():
            found_value = True
            sums[feature] += value
            squares[feature] += value * value
            ns[feature] += 1

    if not found_value:
        raise ValueError("No StudentLife feature values found to standardize")

    means = {feature: sums[feature] / ns[feature] if ns[feature] else float("nan") for feature in FEATURES}
    stdvs = {
        feature: max(squares[feature] / ns[feature] - means[feature] * means[feature], 0.0) ** 0.5
        if ns[feature]
        else float("nan")
        for feature in FEATURES
    }
    return means, stdvs


def scale_value(feature: str, value: float, stats: Stats | None) -> float:
    if stats is None:
        return value
    means, stdvs = stats
    stdv = stdvs[feature]
    return (value - means[feature]) / stdv if stdv else 0.0


def header_for(output_format: str) -> list[str]:
    return ["record_id", "time", "variable", "value"] if output_format == "sparse" else ["record_id", "time", *FEATURES]


def rows_for_point(point: DayPoint, output_format: str, stats: Stats | None) -> Iterator[list[Any]]:
    if output_format == "sparse":
        for feature in FEATURES:
            if feature in point.values:
                yield [point.record_id, point.time, feature, scale_value(feature, point.values[feature], stats)]
    else:
        yield [
            point.record_id,
            point.time,
            *[
                None if feature not in point.values else scale_value(feature, point.values[feature], stats)
                for feature in FEATURES
            ],
        ]


def iter_rows(paths: list[Path], output_format: str, stats: Stats | None) -> Iterator[list[Any]]:
    for point in iter_day_points(paths):
        yield from rows_for_point(point, output_format, stats)


def parquet_schema(output_format: str):
    try:
        import pyarrow as pa
    except ImportError as error:
        raise RuntimeError("Writing parquet requires pyarrow. Install it in this environment.") from error

    if output_format == "sparse":
        return pa.schema(
            [
                ("record_id", pa.dictionary(pa.int32(), pa.string())),
                ("time", pa.int32()),
                ("variable", pa.dictionary(pa.int32(), pa.string())),
                ("value", pa.float32()),
            ]
        )

    return pa.schema(
        [("record_id", pa.dictionary(pa.int32(), pa.string())), ("time", pa.int32())]
        + [(feature, pa.float32()) for feature in FEATURES]
    )


def write_parquet(paths: list[Path], output_path: Path, output_format: str, stats: Stats | None) -> int:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("Writing parquet requires pyarrow. Install it in this environment.") from error

    schema = parquet_schema(output_format)
    total_rows = 0
    batch_size = 100_000
    columns: dict[str, list[Any]] = {name: [] for name in schema.names}

    def flush(writer: pq.ParquetWriter) -> None:
        nonlocal columns
        if not columns[schema.names[0]]:
            return
        arrays = [pa.array(columns[name], type=schema.field(name).type) for name in schema.names]
        writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
        columns = {name: [] for name in schema.names}

    with pq.ParquetWriter(output_path, schema=schema, compression="zstd", use_dictionary=True) as writer:
        for row in iter_rows(paths, output_format, stats):
            for name, value in zip(schema.names, row, strict=True):
                columns[name].append(value)
            total_rows += 1
            if len(columns[schema.names[0]]) >= batch_size:
                flush(writer)
        flush(writer)

    return total_rows


def preprocess_studentlife(
    raw_dir: Path,
    output_path: Path,
    output_format: str,
    standardize: bool = True,
) -> None:
    if output_format not in {"sparse", "wide"}:
        raise ValueError("output_format must be either 'sparse' or 'wide'")

    paths = time_series_paths(raw_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats = fit_standardization(paths) if standardize else None
    total_rows = write_parquet(paths, output_path, output_format, stats)
    print(f"Wrote {total_rows} rows to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=default_raw_dir())
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Output path. Defaults depend on --format.",
    )
    parser.add_argument(
        "--format",
        choices=["sparse", "wide"],
        default="sparse",
        help="Use sparse triplets by default, or write a wide table.",
    )
    parser.add_argument(
        "--standardize",
        dest="standardize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Standardize non-empty feature values; keep time and record_id unchanged.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output_path or default_output_path(args.format)
    preprocess_studentlife(args.raw_dir, output_path, args.format, args.standardize)


if __name__ == "__main__":
    main()
