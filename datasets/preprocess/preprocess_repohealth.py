"""Preprocess RepoHealth into an ITSF-friendly wide table.

The input is expected to be:

    rawdata/RepoHealth/<record_id>/time_series.csv

Timestamps are floored to day resolution and converted to per-record relative
integer day indices. Repeated rows on the same day are averaged. RepoHealth rows
are written as a wide table rather than sparse triplets:

record_id,time,open_issues,new_issues,closed_issues,avg_age_open_issues_hr,
issue_comment_volume,open_prs,new_prs,merged_prs,avg_age_open_prs_hr,
pr_comment_volume

Feature columns are read by name and always written in the fixed order above.
Feature columns are standardized feature-wise with z-score normalization.
"""

from __future__ import annotations

import argparse
import csv
import gzip
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path
from typing import Any


FEATURES = [
    "open_issues",
    "new_issues",
    "closed_issues",
    "avg_age_open_issues_hr",
    "issue_comment_volume",
    "open_prs",
    "new_prs",
    "merged_prs",
    "avg_age_open_prs_hr",
    "pr_comment_volume",
]
REQUIRED_COLUMNS = {"date_time", "record_id", *FEATURES}
Stats = tuple[list[float], list[float]]


@dataclass(frozen=True)
class DayPoint:
    record_id: str
    time: int
    values: list[float | None]


@dataclass(frozen=True)
class RecordSummary:
    record_id: str
    raw_rows: int
    unique_days: int
    duplicate_days: int
    span_days: int
    non_day_timestamps: int
    missing_feature_values: int
    incomplete_days: int


def default_raw_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "rawdata" / "RepoHealth"


def default_output_path(storage_format: str) -> Path:
    suffix = ".parquet" if storage_format == "parquet" else ".csv.gz"
    return Path(__file__).resolve().parents[1] / "processed" / "RepoHealth" / f"RepoHealth{suffix}"


def time_series_paths(raw_dir: Path) -> list[Path]:
    paths = sorted(raw_dir.glob("*/time_series.csv"))
    if not paths:
        raise FileNotFoundError(f"No RepoHealth time_series.csv files found under {raw_dir}")
    return paths


def validate_fieldnames(path: Path, fieldnames: list[str] | None) -> None:
    if fieldnames is None:
        raise ValueError(f"Missing RepoHealth header in {path}")
    missing = REQUIRED_COLUMNS.difference(fieldnames)
    if missing:
        raise ValueError(f"Unexpected RepoHealth header in {path}: missing columns {sorted(missing)} from {fieldnames}")


def parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.strip())


def day_bucket(timestamp: datetime):
    return timestamp.date()


def parse_value(value: str) -> float | None:
    value = value.strip()
    if value == "":
        return None
    return float(value)


def empty_feature_sums() -> list[float]:
    return [0.0] * len(FEATURES)


def empty_feature_counts() -> list[int]:
    return [0] * len(FEATURES)


def read_record_points(path: Path) -> list[DayPoint]:
    sums: dict[Any, list[float]] = defaultdict(empty_feature_sums)
    counts: dict[Any, list[int]] = defaultdict(empty_feature_counts)
    first_day = None
    record_id: str | None = None

    with path.open("r", newline="") as input_file:
        reader = csv.DictReader(input_file)
        validate_fieldnames(path, reader.fieldnames)

        for line_number, row in enumerate(reader, start=2):
            row_record_id = row["record_id"]
            if record_id is None:
                record_id = row_record_id
            elif row_record_id != record_id:
                raise ValueError(f"Expected one record_id per file in {path}, got {row_record_id!r} at line {line_number}")

            day = day_bucket(parse_timestamp(row["date_time"]))
            first_day = day if first_day is None else min(first_day, day)

            for idx, feature in enumerate(FEATURES):
                value = parse_value(row[feature])
                if value is None:
                    continue
                sums[day][idx] += value
                counts[day][idx] += 1

    if record_id is None or first_day is None:
        return []

    points: list[DayPoint] = []
    for day in sorted(sums):
        values = [
            sums[day][idx] / counts[day][idx] if counts[day][idx] else None
            for idx in range(len(FEATURES))
        ]
        points.append(DayPoint(record_id=record_id, time=(day - first_day).days, values=values))
    return points


def summarize_record(path: Path) -> RecordSummary:
    day_counts: Counter[Any] = Counter()
    value_counts: dict[Any, list[int]] = defaultdict(empty_feature_counts)
    non_day_timestamps = 0
    missing_feature_values = 0
    record_id: str | None = None

    with path.open("r", newline="") as input_file:
        reader = csv.DictReader(input_file)
        validate_fieldnames(path, reader.fieldnames)

        for line_number, row in enumerate(reader, start=2):
            row_record_id = row["record_id"]
            if record_id is None:
                record_id = row_record_id
            elif row_record_id != record_id:
                raise ValueError(f"Expected one record_id per file in {path}, got {row_record_id!r} at line {line_number}")

            timestamp = parse_timestamp(row["date_time"])
            day = day_bucket(timestamp)
            day_counts[day] += 1
            if timestamp.time() != time.min:
                non_day_timestamps += 1

            for idx, feature in enumerate(FEATURES):
                if parse_value(row[feature]) is None:
                    missing_feature_values += 1
                else:
                    value_counts[day][idx] += 1

    if record_id is None or not day_counts:
        return RecordSummary(path.parent.name, 0, 0, 0, 0, 0, 0, 0)

    first_day = min(day_counts)
    last_day = max(day_counts)
    span_days = (last_day - first_day).days + 1
    duplicate_days = sum(count - 1 for count in day_counts.values() if count > 1)
    incomplete_days = sum(
        1
        for day in day_counts
        if any(count == 0 for count in value_counts[day])
    )

    return RecordSummary(
        record_id=record_id,
        raw_rows=sum(day_counts.values()),
        unique_days=len(day_counts),
        duplicate_days=duplicate_days,
        span_days=span_days,
        non_day_timestamps=non_day_timestamps,
        missing_feature_values=missing_feature_values,
        incomplete_days=incomplete_days,
    )


def summarize_paths(paths: list[Path]) -> list[RecordSummary]:
    return [summarize_record(path) for path in paths]


def iter_day_points(paths: list[Path]) -> Iterator[DayPoint]:
    for path in paths:
        yield from read_record_points(path)


def fit_standardization(paths: list[Path]) -> Stats:
    sums = [0.0] * len(FEATURES)
    squares = [0.0] * len(FEATURES)
    ns = [0] * len(FEATURES)

    for point in iter_day_points(paths):
        for idx, value in enumerate(point.values):
            if value is None:
                continue
            sums[idx] += value
            squares[idx] += value * value
            ns[idx] += 1

    missing_features = [feature for feature, n in zip(FEATURES, ns, strict=True) if n == 0]
    if missing_features:
        raise ValueError(f"No RepoHealth values found for features: {missing_features}")

    means = [total / n for total, n in zip(sums, ns, strict=True)]
    stdvs = [
        max(square / n - mean * mean, 0.0) ** 0.5
        for square, n, mean in zip(squares, ns, means, strict=True)
    ]
    return means, stdvs


def scale_value(idx: int, value: float | None, stats: Stats | None) -> float | None:
    if value is None or stats is None:
        return value
    means, stdvs = stats
    stdv = stdvs[idx]
    return (value - means[idx]) / stdv if stdv else 0.0


def header() -> list[str]:
    return ["record_id", "time", *FEATURES]


def rows_for_point(point: DayPoint, stats: Stats | None) -> list[Any]:
    return [
        point.record_id,
        point.time,
        *[scale_value(idx, value, stats) for idx, value in enumerate(point.values)],
    ]


def iter_rows(paths: list[Path], stats: Stats | None) -> Iterator[list[Any]]:
    for point in iter_day_points(paths):
        yield rows_for_point(point, stats)


def write_csv(paths: list[Path], output_path: Path, stats: Stats | None) -> int:
    total_rows = 0
    open_fn = gzip.open if output_path.suffix == ".gz" else open

    with open_fn(output_path, "wt", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(header())
        for row in iter_rows(paths, stats):
            writer.writerow(["NaN" if value is None else value for value in row])
            total_rows += 1

    return total_rows


def parquet_schema():
    try:
        import pyarrow as pa
    except ImportError as error:
        raise RuntimeError("Writing parquet requires pyarrow. Install it in this environment, or run with --storage-format csv-gz.") from error

    return pa.schema(
        [("record_id", pa.dictionary(pa.int32(), pa.string())), ("time", pa.int32())]
        + [(feature, pa.float32()) for feature in FEATURES]
    )


def write_parquet(paths: list[Path], output_path: Path, stats: Stats | None) -> int:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("Writing parquet requires pyarrow. Install it in this environment, or run with --storage-format csv-gz.") from error

    schema = parquet_schema()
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
        for row in iter_rows(paths, stats):
            for name, value in zip(schema.names, row, strict=True):
                columns[name].append(value)
            total_rows += 1
            if len(columns[schema.names[0]]) >= batch_size:
                flush(writer)
        flush(writer)

    return total_rows


def validate_complete_observations(summaries: list[RecordSummary]) -> None:
    missing = sum(summary.missing_feature_values for summary in summaries)
    incomplete = sum(summary.incomplete_days for summary in summaries)
    if missing or incomplete:
        raise ValueError(
            "RepoHealth observations are not complete feature-wise: "
            f"missing_feature_values={missing}, incomplete_days={incomplete}"
        )


def print_report(summaries: list[RecordSummary], total_rows: int, output_path: Path) -> None:
    raw_rows = sum(summary.raw_rows for summary in summaries)
    unique_days = sum(summary.unique_days for summary in summaries)
    duplicate_days = sum(summary.duplicate_days for summary in summaries)
    span_days = sum(summary.span_days for summary in summaries)
    non_day_timestamps = sum(summary.non_day_timestamps for summary in summaries)
    missing = sum(summary.missing_feature_values for summary in summaries)
    incomplete = sum(summary.incomplete_days for summary in summaries)
    coverage = unique_days / span_days if span_days else 0.0

    print(f"Read {raw_rows} raw rows from {len(summaries)} RepoHealth records")
    print(f"Floored {non_day_timestamps} timestamps with sub-day precision to day buckets")
    print(f"Averaged {duplicate_days} duplicate rows after day bucketing")
    print(f"Observed day coverage: {unique_days}/{span_days} ({coverage:.4%}); missing calendar days are not materialized")
    print(f"Feature completeness: missing_values={missing}, incomplete_days={incomplete}")
    print(f"Column order: {header()}")
    print(f"Wrote {total_rows} wide rows to {output_path}")


def preprocess_repohealth(
    raw_dir: Path,
    output_path: Path,
    storage_format: str,
    standardize: bool = True,
    require_complete: bool = True,
) -> None:
    if storage_format not in {"parquet", "csv-gz"}:
        raise ValueError("storage_format must be either 'parquet' or 'csv-gz'")

    paths = time_series_paths(raw_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summaries = summarize_paths(paths)
    if require_complete:
        validate_complete_observations(summaries)

    stats = fit_standardization(paths) if standardize else None
    if storage_format == "parquet":
        total_rows = write_parquet(paths, output_path, stats)
    else:
        total_rows = write_csv(paths, output_path, stats)
    print_report(summaries, total_rows, output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=default_raw_dir())
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Output path. Defaults depend on --storage-format.",
    )
    parser.add_argument("--storage-format", choices=["parquet", "csv-gz"], default="parquet")
    parser.add_argument(
        "--standardize",
        dest="standardize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Standardize feature values with z-score normalization; keep time and record_id unchanged.",
    )
    parser.add_argument(
        "--require-complete",
        dest="require_complete",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require every observed day to contain every feature value before writing the wide table.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output_path or default_output_path(args.storage_format)
    preprocess_repohealth(args.raw_dir, output_path, args.storage_format, args.standardize, args.require_complete)


if __name__ == "__main__":
    main()
