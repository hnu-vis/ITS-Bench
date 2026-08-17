"""GDELT dataset loader for ITSF.

The loader reads the processed wide GDELT table and cuts each country-topic
record into forecasting windows. ``seq_len`` and ``pred_len`` are in days.
GDELT keeps multiple observations within the same day as fractional day times.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data_provider.datasets.base import BaseDataset, Flag, WindowSample


class GDELTDataset(BaseDataset):
    """Windowed GDELT dataset split by country-topic record."""

    dataset_name = "GDELT"
    variable_names = ["GoldsteinScale", "NumMentions", "NumSources", "NumArticles", "AvgTone"]
    n_variables = len(variable_names)

    def __init__(
        self,
        root_path: str | Path | None = None,
        data_path: str | Path | None = None,
        flag: Flag = "train",
        seq_len: int = 30,
        pred_len: int = 7,
        data_format: str = "wide",
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        drop_empty_y: bool = True,
    ) -> None:
        if data_format != "wide":
            raise ValueError("GDELT preprocessing writes a wide table; please use data_format='wide'.")

        super().__init__(
            root_path=root_path,
            data_path=data_path,
            flag=flag,
            seq_len=seq_len,
            pred_len=pred_len,
            data_format=data_format,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            drop_empty_y=drop_empty_y,
        )

    @classmethod
    def default_data_path(cls, root_path: Path, data_format: str) -> Path:
        if data_format != "wide":
            raise ValueError("GDELT preprocessing writes a wide table; please use data_format='wide'.")
        return root_path / "datasets" / "processed" / "GDELT" / "GDELT.parquet"

    def _load_records(self) -> dict[str, pd.DataFrame]:
        if not self.data_path.exists():
            raise FileNotFoundError(f"Processed GDELT file not found: {self.data_path}")

        if self.data_path.suffix == ".parquet":
            frame = pd.read_parquet(self.data_path)
        else:
            frame = pd.read_csv(self.data_path)

        required = {"record_id", "time", *self.variable_names}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Wide GDELT data is missing columns: {sorted(missing)}")

        frame = frame[["record_id", "time", *self.variable_names]].copy()
        frame["record_id"] = frame["record_id"].astype(str)
        frame["time"] = frame["time"].astype(np.float64)
        frame = frame.sort_values(["record_id", "time"], kind="mergesort")

        return {
            record_id: group.drop(columns="record_id").reset_index(drop=True)
            for record_id, group in frame.groupby("record_id", sort=False)
        }

    def _build_samples(self, records: dict[str, pd.DataFrame]) -> list[WindowSample]:
        samples: list[WindowSample] = []
        sample_id = 0

        for record_id, frame in records.items():
            times = frame["time"].to_numpy(dtype=np.float64)
            values = frame[self.variable_names].to_numpy(dtype=np.float32)
            mask = ~np.isnan(values)
            values = np.nan_to_num(values, nan=0.0)

            if len(times) == 0:
                continue

            t_max = int(np.floor(times.max()))
            for window_start in range(0, t_max - self.seq_len + 1, self.window_len):
                sample = self._make_sample(sample_id, record_id, window_start, times, values, mask)
                if sample is None:
                    continue
                samples.append(sample)
                sample_id += 1

        return samples


Data = GDELTDataset
