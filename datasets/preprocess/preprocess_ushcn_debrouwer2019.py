"""Preprocess USHCN_DeBrouwer2019 into ITSF-friendly Parquet or CSV files.

The processing follows PyOmniTS/data/dependencies/tsdm/datasets/ushcn_debrouwer2019.py:
- read small_chunked_sporadic.csv
- keep Value_k only where Mask_k is true
- rename Value_0..Value_4 to CH_0..CH_4
- sort by record_id and time

The default sparse parquet schema is:
record_id,time,variable,value

The optional wide schema is:
record_id,time,CH_0,CH_1,CH_2,CH_3,CH_4
"""

from __future__ import annotations

import argparse
import csv
import gzip
from collections.abc import Iterator
from pathlib import Path
from typing import Any


VARIABLES = [f"CH_{idx}" for idx in range(5)]
VALUE_COLUMNS = [f"Value_{idx}" for idx in range(5)]
MASK_COLUMNS = [f"Mask_{idx}" for idx in range(5)]
EXPECTED_RAW_COLUMNS = ["ID", "Time", *VALUE_COLUMNS, *MASK_COLUMNS]


def default_raw_path() -> Path:
    return Path(__file__).resolve().parents[1] / "rawdata" / "USHCN_DeBrouwer2019" / "small_chunked_sporadic.csv"


def default_output_path(storage_format: str, output_format: str) -> Path:
    stem = "USHCN_DeBrouwer2019_sparse" if output_format == "sparse" else "USHCN_DeBrouwer2019"
    suffix = ".parquet" if storage_format == "parquet" else ".csv.gz"
    return Path(__file__).resolve().parents[1] / "processed" / "USHCN_DeBrouwer2019" / f"{stem}{suffix}"


def parse_bool(value: str) -> bool:
    return float(value) != 0.0


def read_clean_rows(raw_path: Path) -> list[tuple[int, float, list[float | None]]]:
    rows: list[tuple[int, float, list[float | None]]] = []

    with raw_path.open("r", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != EXPECTED_RAW_COLUMNS:
            raise ValueError(f"Unexpected raw columns: {reader.fieldnames}")

        for line_number, row in enumerate(reader, start=2):
            try:
                record_id = int(float(row["ID"]))
                time = float(row["Time"])
                values = [
                    float(row[value_column]) if parse_bool(row[mask_column]) else None
                    for value_column, mask_column in zip(VALUE_COLUMNS, MASK_COLUMNS, strict=True)
                ]
            except ValueError as error:
                raise ValueError(f"Failed to parse line {line_number}") from error

            rows.append((record_id, time, values))

    rows.sort(key=lambda item: (item[0], item[1]))
    return rows


def header_for(output_format: str) -> list[str]:
    return ["record_id", "time", "variable", "value"] if output_format == "sparse" else ["record_id", "time", *VARIABLES]


def iter_output_rows(clean_rows: list[tuple[int, float, list[float | None]]], output_format: str) -> Iterator[list[Any]]:
    for record_id, time, values in clean_rows:
        if output_format == "sparse":
            for variable, value in zip(VARIABLES, values, strict=True):
                if value is not None:
                    yield [record_id, time, variable, value]
        else:
            yield [record_id, time, *values]


def write_csv(clean_rows: list[tuple[int, float, list[float | None]]], output_path: Path, output_format: str) -> int:
    total_rows = 0
    open_fn = gzip.open if output_path.suffix == ".gz" else open

    with open_fn(output_path, "wt", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(header_for(output_format))
        for row in iter_output_rows(clean_rows, output_format):
            writer.writerow(["NaN" if value is None else value for value in row])
            total_rows += 1

    return total_rows


def write_parquet(clean_rows: list[tuple[int, float, list[float | None]]], output_path: Path, output_format: str) -> int:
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
                ("record_id", pa.int32()),
                ("time", pa.float32()),
                ("variable", pa.dictionary(pa.int32(), pa.string())),
                ("value", pa.float32()),
            ]
        )
    else:
        schema = pa.schema(
            [("record_id", pa.int32()), ("time", pa.float32())]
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
        for row in iter_output_rows(clean_rows, output_format):
            for name, value in zip(schema.names, row, strict=True):
                columns[name].append(value)
            total_rows += 1
            if len(columns[schema.names[0]]) >= batch_size:
                flush(writer)
        flush(writer)

    return total_rows


def preprocess_ushcn_debrouwer2019(raw_path: Path, output_path: Path, output_format: str, storage_format: str) -> None:
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw USHCN_DeBrouwer2019 file not found: {raw_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_rows = read_clean_rows(raw_path)

    if storage_format == "parquet":
        total_rows = write_parquet(clean_rows, output_path, output_format)
    else:
        total_rows = write_csv(clean_rows, output_path, output_format)

    print(f"Read {len(clean_rows)} raw time rows")
    print(f"Wrote {total_rows} rows to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-path", type=Path, default=default_raw_path())
    parser.add_argument("--output-path", type=Path, default=None, help="Output path. Defaults depend on --storage-format and --format.")
    parser.add_argument("--format", choices=["sparse", "wide"], default="sparse")
    parser.add_argument("--storage-format", choices=["parquet", "csv-gz"], default="parquet")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output_path or default_output_path(args.storage_format, args.format)
    preprocess_ushcn_debrouwer2019(args.raw_path, output_path, args.format, args.storage_format)


if __name__ == "__main__":
    main()
