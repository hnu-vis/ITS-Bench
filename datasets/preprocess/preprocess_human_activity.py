"""Preprocess HumanActivity into ITSF-friendly Parquet or CSV files.

The processing follows PyOmniTS/data/dependencies/HumanActivity/HumanActivity.py:
- timestamps are converted to per-record relative times with round((t - first_t) / 1e4)
- four sensor tags are kept, each with three values
- repeated observations for the same tag at the same quantized time are averaged by default

The default sparse parquet schema is:
record_id,time,variable,value

The optional wide schema is:
record_id,time,variable1,variable2,...,variable12
"""

from __future__ import annotations

import argparse
import csv
import gzip
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TAG_IDS = [
    "010-000-024-033",  # ANKLE_LEFT
    "010-000-030-096",  # ANKLE_RIGHT
    "020-000-033-111",  # CHEST
    "020-000-032-221",  # BELT
]
TAG_TO_INDEX = {tag_id: idx for idx, tag_id in enumerate(TAG_IDS)}
N_VALUES_PER_TAG = 3
N_VARIABLES = len(TAG_IDS) * N_VALUES_PER_TAG
VARIABLES = [f"variable{i}" for i in range(1, N_VARIABLES + 1)]


@dataclass
class TimePoint:
    """Aggregated values for one record at one quantized timestamp."""

    time: int
    values: list[float | None]
    counts: list[int]

    @classmethod
    def empty(cls, time: int) -> "TimePoint":
        return cls(time=time, values=[None] * N_VARIABLES, counts=[0] * len(TAG_IDS))


def default_raw_path() -> Path:
    return Path(__file__).resolve().parents[1] / "rawdata" / "HumanActivity" / "ConfLongDemo_JSI.txt"


def default_output_path(storage_format: str, output_format: str) -> Path:
    stem = "HumanActivity_sparse" if output_format == "sparse" else "HumanActivity"
    suffix = ".parquet" if storage_format == "parquet" else ".csv.gz"
    return Path(__file__).resolve().parents[1] / "processed" / "HumanActivity" / f"{stem}{suffix}"


def variable_offset(tag_id: str) -> int:
    return TAG_TO_INDEX[tag_id] * N_VALUES_PER_TAG


def update_time_point(time_point: TimePoint, tag_id: str, new_values: list[float], reduce: str) -> None:
    tag_index = TAG_TO_INDEX[tag_id]
    offset = variable_offset(tag_id)
    n_observations = time_point.counts[tag_index]

    if reduce == "average" and n_observations > 0:
        for idx, new_value in enumerate(new_values):
            current = time_point.values[offset + idx]
            if current is None:
                time_point.values[offset + idx] = new_value
            else:
                time_point.values[offset + idx] = (current * n_observations + new_value) / (n_observations + 1)
    else:
        for idx, new_value in enumerate(new_values):
            time_point.values[offset + idx] = new_value

    time_point.counts[tag_index] += 1


def iter_time_points(raw_path: Path, reduce: str) -> Iterator[tuple[str, TimePoint]]:
    record_id: str | None = None
    first_time: float | None = None
    previous_time: int | None = None
    current_time_point: TimePoint | None = None

    with raw_path.open("r", newline="") as file:
        reader = csv.reader(file)
        for line_number, parts in enumerate(reader, start=1):
            if len(parts) != 8:
                raise ValueError(f"Expected 8 comma-separated fields at line {line_number}, got {len(parts)}")

            cur_record_id, tag_id, raw_time, _date, val1, val2, val3, _label = parts

            if tag_id not in TAG_TO_INDEX:
                if tag_id != "RecordID":
                    raise ValueError(f"Unexpected tag id {tag_id!r} at line {line_number}")
                continue

            absolute_time = float(raw_time)
            if cur_record_id != record_id:
                if record_id is not None and current_time_point is not None:
                    yield record_id, current_time_point
                record_id = cur_record_id
                first_time = absolute_time
                previous_time = 0
                current_time_point = TimePoint.empty(time=0)

            if record_id is None or first_time is None or current_time_point is None:
                raise RuntimeError("Internal error while initializing a record")

            time = round((absolute_time - first_time) / 10**4)
            if time != previous_time:
                yield record_id, current_time_point
                current_time_point = TimePoint.empty(time=time)
                previous_time = time

            update_time_point(current_time_point, tag_id, [float(val1), float(val2), float(val3)], reduce)

    if record_id is not None and current_time_point is not None:
        yield record_id, current_time_point


def header_for(output_format: str) -> list[str]:
    return ["record_id", "time", "variable", "value"] if output_format == "sparse" else ["record_id", "time", *VARIABLES]


def rows_for_time_point(record_id: str, time_point: TimePoint, output_format: str) -> Iterator[list[Any]]:
    if output_format == "sparse":
        for variable, value in zip(VARIABLES, time_point.values, strict=True):
            if value is not None:
                yield [record_id, time_point.time, variable, value]
    else:
        yield [record_id, time_point.time, *time_point.values]


def iter_rows(raw_path: Path, reduce: str, output_format: str) -> Iterator[list[Any]]:
    for record_id, time_point in iter_time_points(raw_path, reduce):
        yield from rows_for_time_point(record_id, time_point, output_format)


def write_csv(raw_path: Path, output_path: Path, reduce: str, output_format: str) -> int:
    total_rows = 0
    open_fn = gzip.open if output_path.suffix == ".gz" else open

    with open_fn(output_path, "wt", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(header_for(output_format))
        for row in iter_rows(raw_path, reduce, output_format):
            writer.writerow(["NaN" if value is None else value for value in row])
            total_rows += 1

    return total_rows


def write_parquet(raw_path: Path, output_path: Path, reduce: str, output_format: str) -> int:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError(
            "Writing parquet requires pyarrow. Install it in this environment, or run with --storage-format csv-gz."
        ) from error

    if output_format == "sparse":
        schema = pa.schema(
            [
                ("record_id", pa.dictionary(pa.int32(), pa.string())),
                ("time", pa.int32()),
                ("variable", pa.dictionary(pa.int32(), pa.string())),
                ("value", pa.float32()),
            ]
        )
    else:
        schema = pa.schema(
            [("record_id", pa.dictionary(pa.int32(), pa.string())), ("time", pa.int32())]
            + [(variable, pa.float32()) for variable in VARIABLES]
        )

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
        for row in iter_rows(raw_path, reduce, output_format):
            for name, value in zip(schema.names, row, strict=True):
                columns[name].append(value)
            total_rows += 1
            if len(columns[schema.names[0]]) >= batch_size:
                flush(writer)
        flush(writer)

    return total_rows


def preprocess_human_activity(raw_path: Path, output_path: Path, reduce: str, output_format: str, storage_format: str) -> None:
    if reduce not in {"average", "last"}:
        raise ValueError("reduce must be either 'average' or 'last'")
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw HumanActivity file not found: {raw_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if storage_format == "parquet":
        total_rows = write_parquet(raw_path, output_path, reduce, output_format)
    else:
        total_rows = write_csv(raw_path, output_path, reduce, output_format)

    print(f"Wrote {total_rows} rows to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-path", type=Path, default=default_raw_path())
    parser.add_argument("--output-path", type=Path, default=None, help="Output path. Defaults depend on --storage-format and --format.")
    parser.add_argument("--format", choices=["sparse", "wide"], default="sparse")
    parser.add_argument("--storage-format", choices=["parquet", "csv-gz"], default="parquet")
    parser.add_argument("--reduce", choices=["average", "last"], default="average")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output_path or default_output_path(args.storage_format, args.format)
    preprocess_human_activity(args.raw_path, output_path, args.reduce, args.format, args.storage_format)


if __name__ == "__main__":
    main()
