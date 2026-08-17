"""Preprocess GDELT into an ITSF-friendly wide table.

The input is expected to be:

    rawdata/GDELT/<record_id>/time_series.csv

GDELT can contain multiple observations on the same calendar day. Unlike the
CESNET/FNSPID daily-style preprocessors, rows are not grouped by day and are not
averaged. Each timestamp is converted to a per-record relative day value with a
fractional day component, anchored at the first calendar day's midnight. For
example, 05:00 on the first day becomes roughly 0.21 days.

The output is a wide table:

record_id,time,GoldsteinScale,NumMentions,NumSources,NumArticles,AvgTone

Feature columns are read by name and always written in the fixed order above.
Feature columns are standardized feature-wise with z-score normalization.
"""

from __future__ import annotations

import argparse
import csv
import gzip
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path
from typing import Any


SECONDS_PER_DAY = 86_400.0
FEATURES = ["GoldsteinScale", "NumMentions", "NumSources", "NumArticles", "AvgTone"]
REQUIRED_COLUMNS = {"date_time", "record_id", *FEATURES}
Stats = tuple[list[float], list[float]]


@dataclass(frozen=True)
class EventPoint:
    record_id: str
    time: float
    values: list[float | None]


@dataclass(frozen=True)
class RawEvent:
    record_id: str
    timestamp: datetime
    values: list[float | None]


@dataclass(frozen=True)
class RecordSummary:
    record_id: str
    raw_rows: int
    output_rows: int
    unique_days: int
    extra_rows_same_day: int
    duplicate_timestamps: int
    span_days: int
    sub_day_timestamps: int
    missing_feature_values: int
    incomplete_rows: int
    all_empty_rows: int


def default_raw_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "rawdata" / "GDELT"


def default_output_path(storage_format: str) -> Path:
    suffix = ".parquet" if storage_format == "parquet" else ".csv.gz"
    return Path(__file__).resolve().parents[1] / "processed" / "GDELT" / f"GDELT{suffix}"


def time_series_paths(raw_dir: Path) -> list[Path]:
    paths = sorted(raw_dir.glob("*/time_series.csv"))
    if not paths:
        raise FileNotFoundError(f"No GDELT time_series.csv files found under {raw_dir}")
    return paths


def validate_fieldnames(path: Path, fieldnames: list[str] | None) -> None:
    if fieldnames is None:
        raise ValueError(f"Missing GDELT header in {path}")
    missing = REQUIRED_COLUMNS.difference(fieldnames)
    if missing:
        raise ValueError(f"Unexpected GDELT header in {path}: missing columns {sorted(missing)} from {fieldnames}")


def parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.strip())


def parse_value(value: str) -> float | None:
    value = value.strip()
    if value == "":
        return None
    return float(value)


def read_raw_events(path: Path) -> list[RawEvent]:
    events: list[RawEvent] = []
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

            values = [parse_value(row[feature]) for feature in FEATURES]
            if all(value is None for value in values):
                continue
            events.append(RawEvent(record_id=row_record_id, timestamp=parse_timestamp(row["date_time"]), values=values))

    return sorted(events, key=lambda event: event.timestamp)


def read_record_points(path: Path) -> list[EventPoint]:
    events = read_raw_events(path)
    if not events:
        return []

    first_day = events[0].timestamp.date()
    origin = datetime.combine(first_day, time.min)
    points: list[EventPoint] = []
    for event in events:
        elapsed = event.timestamp - origin
        points.append(EventPoint(record_id=event.record_id, time=elapsed.total_seconds() / SECONDS_PER_DAY, values=event.values))
    return points


def summarize_record(path: Path) -> RecordSummary:
    raw_rows = 0
    output_rows = 0
    timestamps: Counter[datetime] = Counter()
    day_counts: Counter[Any] = Counter()
    sub_day_timestamps = 0
    missing_feature_values = 0
    incomplete_rows = 0
    all_empty_rows = 0
    record_id: str | None = None

    with path.open("r", newline="") as input_file:
        reader = csv.DictReader(input_file)
        validate_fieldnames(path, reader.fieldnames)

        for line_number, row in enumerate(reader, start=2):
            raw_rows += 1
            row_record_id = row["record_id"]
            if record_id is None:
                record_id = row_record_id
            elif row_record_id != record_id:
                raise ValueError(f"Expected one record_id per file in {path}, got {row_record_id!r} at line {line_number}")

            timestamp = parse_timestamp(row["date_time"])
            timestamps[timestamp] += 1
            day_counts[timestamp.date()] += 1
            if timestamp.time() != time.min:
                sub_day_timestamps += 1

            values = [parse_value(row[feature]) for feature in FEATURES]
            missing_count = sum(value is None for value in values)
            missing_feature_values += missing_count
            if missing_count == len(FEATURES):
                all_empty_rows += 1
            else:
                output_rows += 1
                if missing_count:
                    incomplete_rows += 1

    if record_id is None or not day_counts:
        return RecordSummary(path.parent.name, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    first_day = min(day_counts)
    last_day = max(day_counts)
    span_days = (last_day - first_day).days + 1
    extra_rows_same_day = sum(count - 1 for count in day_counts.values() if count > 1)
    duplicate_timestamps = sum(count - 1 for count in timestamps.values() if count > 1)

    return RecordSummary(
        record_id=record_id,
        raw_rows=raw_rows,
        output_rows=output_rows,
        unique_days=len(day_counts),
        extra_rows_same_day=extra_rows_same_day,
        duplicate_timestamps=duplicate_timestamps,
        span_days=span_days,
        sub_day_timestamps=sub_day_timestamps,
        missing_feature_values=missing_feature_values,
        incomplete_rows=incomplete_rows,
        all_empty_rows=all_empty_rows,
    )


def summarize_paths(paths: list[Path]) -> list[RecordSummary]:
    return [summarize_record(path) for path in paths]


def iter_event_points(paths: list[Path]) -> Iterator[EventPoint]:
    for path in paths:
        yield from read_record_points(path)


def fit_standardization(paths: list[Path]) -> Stats:
    sums = [0.0] * len(FEATURES)
    squares = [0.0] * len(FEATURES)
    ns = [0] * len(FEATURES)

    for point in iter_event_points(paths):
        for idx, value in enumerate(point.values):
            if value is None:
                continue
            sums[idx] += value
            squares[idx] += value * value
            ns[idx] += 1

    missing_features = [feature for feature, n in zip(FEATURES, ns, strict=True) if n == 0]
    if missing_features:
        raise ValueError(f"No GDELT values found for features: {missing_features}")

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


def rows_for_point(point: EventPoint, stats: Stats | None) -> list[Any]:
    return [
        point.record_id,
        point.time,
        *[scale_value(idx, value, stats) for idx, value in enumerate(point.values)],
    ]


def iter_rows(paths: list[Path], stats: Stats | None) -> Iterator[list[Any]]:
    for point in iter_event_points(paths):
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
        [("record_id", pa.dictionary(pa.int32(), pa.string())), ("time", pa.float64())]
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
    incomplete = sum(summary.incomplete_rows for summary in summaries)
    if missing or incomplete:
        raise ValueError(
            "GDELT observations are not complete feature-wise: "
            f"missing_feature_values={missing}, incomplete_rows={incomplete}"
        )


def print_report(summaries: list[RecordSummary], total_rows: int, output_path: Path) -> None:
    raw_rows = sum(summary.raw_rows for summary in summaries)
    output_rows = sum(summary.output_rows for summary in summaries)
    unique_days = sum(summary.unique_days for summary in summaries)
    extra_rows_same_day = sum(summary.extra_rows_same_day for summary in summaries)
    duplicate_timestamps = sum(summary.duplicate_timestamps for summary in summaries)
    span_days = sum(summary.span_days for summary in summaries)
    sub_day_timestamps = sum(summary.sub_day_timestamps for summary in summaries)
    missing = sum(summary.missing_feature_values for summary in summaries)
    incomplete = sum(summary.incomplete_rows for summary in summaries)
    all_empty = sum(summary.all_empty_rows for summary in summaries)
    coverage = unique_days / span_days if span_days else 0.0

    print(f"Read {raw_rows} raw rows from {len(summaries)} GDELT records")
    print(f"Converted {sub_day_timestamps} sub-day timestamps to fractional relative days")
    print(f"Retained {extra_rows_same_day} additional same-day rows without day aggregation")
    print(f"Exact duplicate timestamps retained without averaging: {duplicate_timestamps}")
    print(f"Observed day coverage: {unique_days}/{span_days} ({coverage:.4%}); missing calendar days are not materialized")
    print(f"Feature completeness: missing_values={missing}, incomplete_rows={incomplete}, all_empty_rows_skipped={all_empty}")
    print(f"Column order: {header()}")
    print(f"Wrote {total_rows} wide rows to {output_path}; expected_output_rows={output_rows}")


def preprocess_gdelt(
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
        help="Require every retained row to contain every feature value before writing the wide table.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output_path or default_output_path(args.storage_format)
    preprocess_gdelt(args.raw_dir, output_path, args.storage_format, args.standardize, args.require_complete)


if __name__ == "__main__":
    main()
