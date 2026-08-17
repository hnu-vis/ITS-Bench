"""USHCN_DeBrouwer2019 dataset loader for ITSF.

The loader reads the processed sparse/wide USHCN_DeBrouwer2019 file. Each
weather station is a single forecasting sample: the first ``seq_len`` time
units are used as context and the following ``pred_len`` time units are used as
targets. Time marks are normalized on the fixed USHCN scale of 0 to 200.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from data_provider.datasets.base import BaseDataset


Flag = Literal["train", "val", "test", "test_all"]
Format = Literal["sparse", "wide"]
CollateMode = Literal["standard", "patch", "fractal"]
TaskName = Literal["forecast", "imputation"]


@dataclass(frozen=True)
class WeatherStationSample:
    sample_id: int
    record_id: str
    x_time: np.ndarray
    y_time: np.ndarray
    x: np.ndarray
    y: np.ndarray
    x_mask: np.ndarray
    y_mask: np.ndarray


@dataclass(frozen=True)
class DatasetStats:
    seq_len_max_irr: int
    pred_len_max_irr: int
    n_samples: int


class USHCNDebrouwer2019Dataset(BaseDataset):
    """Per-weather-station USHCN_DeBrouwer2019 dataset."""

    time_scale = 200.0
    variable_names = [f"CH_{idx}" for idx in range(5)]
    n_variables = len(variable_names)

    def __init__(
        self,
        root_path: str | Path | None = None,
        data_path: str | Path | None = None,
        flag: Flag = "train",
        seq_len: int = 150,
        pred_len: int = 50,
        data_format: Format = "sparse",
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        drop_empty_y: bool = True,
    ) -> None:
        if flag not in {"train", "val", "test", "test_all"}:
            raise ValueError(f"Unexpected flag: {flag}")
        if seq_len <= 0 or pred_len <= 0:
            raise ValueError("seq_len and pred_len must be positive")
        if seq_len + pred_len > self.time_scale:
            raise ValueError(f"Expected seq_len + pred_len <= {int(self.time_scale)}")
        if data_format not in {"sparse", "wide"}:
            raise ValueError(f"Unexpected data_format: {data_format}")
        if not 0 < train_ratio < 1 or not 0 <= val_ratio < 1 or train_ratio + val_ratio >= 1:
            raise ValueError("Expected 0 < train_ratio, 0 <= val_ratio, and train_ratio + val_ratio < 1")

        self.root_path = Path(root_path) if root_path is not None else Path(__file__).resolve().parents[2]
        self.data_path = Path(data_path) if data_path is not None else self.default_data_path(self.root_path, data_format)
        self.flag = flag
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.data_format = data_format
        self.window_len = seq_len + pred_len
        self.drop_empty_y = drop_empty_y

        records = self._load_records()
        record_ids = list(records)
        selected_record_ids = set(self._split_record_ids(record_ids, flag, train_ratio, val_ratio))
        all_samples = self._build_samples(records)
        self.samples = all_samples if flag == "test_all" else [sample for sample in all_samples if sample.record_id in selected_record_ids]
        self.sample_index = [sample.sample_id for sample in self.samples]
        self.stats = DatasetStats(
            seq_len_max_irr=max((sample.x.shape[0] for sample in self.samples), default=0),
            pred_len_max_irr=max((sample.y.shape[0] for sample in self.samples), default=0),
            n_samples=len(self.samples),
        )

    @classmethod
    def default_data_path(cls, root_path: Path, data_format: Format) -> Path:
        filename = "USHCN_DeBrouwer2019_sparse.parquet" if data_format == "sparse" else "USHCN_DeBrouwer2019.parquet"
        return root_path / "datasets" / "processed" / "USHCN_DeBrouwer2019" / filename

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Tensor | int | str]:
        sample = self.samples[index]
        return {
            "sample_ID": sample.sample_id,
            "record_id": sample.record_id,
            "window_start": 0,
            "x": torch.as_tensor(sample.x, dtype=torch.float32),
            "y": torch.as_tensor(sample.y, dtype=torch.float32),
            "x_mask": torch.as_tensor(sample.x_mask, dtype=torch.float32),
            "y_mask": torch.as_tensor(sample.y_mask, dtype=torch.float32),
            "x_mark": torch.as_tensor(sample.x_time, dtype=torch.float32),
            "y_mark": torch.as_tensor(sample.y_time, dtype=torch.float32),
        }

    def _load_records(self) -> dict[str, pd.DataFrame]:
        if not self.data_path.exists():
            raise FileNotFoundError(f"Processed USHCN_DeBrouwer2019 file not found: {self.data_path}")

        if self.data_path.suffix == ".parquet":
            frame = pd.read_parquet(self.data_path)
        else:
            frame = pd.read_csv(self.data_path)

        if self.data_format == "sparse":
            required = {"record_id", "time", "variable", "value"}
            missing = required.difference(frame.columns)
            if missing:
                raise ValueError(f"Sparse USHCN_DeBrouwer2019 data is missing columns: {sorted(missing)}")
            frame = frame.pivot_table(
                index=["record_id", "time"],
                columns="variable",
                values="value",
                aggfunc="mean",
                observed=True,
            ).reset_index()
            frame.columns.name = None
        else:
            required = {"record_id", "time", *self.variable_names}
            missing = required.difference(frame.columns)
            if missing:
                raise ValueError(f"Wide USHCN_DeBrouwer2019 data is missing columns: {sorted(missing)}")

        for variable in self.variable_names:
            if variable not in frame.columns:
                frame[variable] = np.nan

        frame = frame[["record_id", "time", *self.variable_names]].copy()
        frame["record_id"] = frame["record_id"].astype(str)
        frame["time"] = frame["time"].astype(np.float32)
        frame = frame[(frame["time"] >= 0.0) & (frame["time"] <= self.time_scale)]
        frame = frame.sort_values(["record_id", "time"], kind="mergesort")

        return {
            record_id: group.drop(columns="record_id").reset_index(drop=True)
            for record_id, group in frame.groupby("record_id", sort=False)
        }

    def _build_samples(self, records: dict[str, pd.DataFrame]) -> list[WeatherStationSample]:
        samples: list[WeatherStationSample] = []
        sample_id = 0

        for record_id, frame in records.items():
            times = frame["time"].to_numpy(dtype=np.float32)
            values = frame[self.variable_names].to_numpy(dtype=np.float32)
            mask = ~np.isnan(values)
            values = np.nan_to_num(values, nan=0.0)

            if len(times) == 0:
                continue

            sample = self._make_sample(sample_id, record_id, times, values, mask)
            if sample is None:
                continue
            samples.append(sample)
            sample_id += 1

        return samples

    def _make_sample(
        self,
        sample_id: int,
        record_id: str,
        times: np.ndarray,
        values: np.ndarray,
        mask: np.ndarray,
    ) -> WeatherStationSample | None:
        x_idx = (times >= 0.0) & (times < self.seq_len)
        y_idx = (times >= self.seq_len) & (times <= self.window_len)

        if not x_idx.any():
            return None
        if self.drop_empty_y and not y_idx.any():
            return None

        return WeatherStationSample(
            sample_id=sample_id,
            record_id=record_id,
            x_time=(times[x_idx] / self.time_scale).astype(np.float32),
            y_time=(times[y_idx] / self.time_scale).astype(np.float32),
            x=values[x_idx],
            y=values[y_idx],
            x_mask=mask[x_idx].astype(np.float32),
            y_mask=mask[y_idx].astype(np.float32),
        )

    def _patch_len_max_irr(self, patch_len: int, patch_stride: int) -> int:
        patch_len_max = 1
        n_patch_x = _num_patches(self.seq_len, patch_len, patch_stride)
        n_patch_y = _num_patches(self.pred_len, patch_len, patch_stride)

        for sample in self.samples:
            for i in range(n_patch_x):
                start = i * patch_stride / self.time_scale
                end = (i * patch_stride + patch_len) / self.time_scale
                current = int(((sample.x_time >= start) & (sample.x_time < end)).sum())
                patch_len_max = max(patch_len_max, current)

            for j in range(n_patch_y):
                start = (self.seq_len + j * patch_stride) / self.time_scale
                end = (self.seq_len + j * patch_stride + patch_len) / self.time_scale
                current = int(((sample.y_time >= start) & (sample.y_time < end)).sum())
                patch_len_max = max(patch_len_max, current)

        return patch_len_max

    def _fractal_lengths(self, patch_len_list: tuple[int, ...]) -> tuple[int, int, int]:
        patch_len = patch_len_list[-1]
        n_patch = self.seq_len // patch_len
        n_patch_all = math.ceil(self.window_len / patch_len)
        seq_residual_len = 0
        patch_len_max = 1

        for sample in self.samples:
            xy_mark = np.concatenate([sample.x_time, sample.y_time], axis=0)
            left = int((xy_mark < (n_patch * patch_len / self.time_scale)).sum())
            right = int((xy_mark < (self.seq_len / self.time_scale)).sum())
            seq_residual_len = max(seq_residual_len, right - left)

        for sample in self.samples:
            xy_mark = np.concatenate([sample.x_time, sample.y_time], axis=0)
            left = int((xy_mark < (n_patch * patch_len / self.time_scale)).sum())
            right = int((xy_mark < (self.seq_len / self.time_scale)).sum())
            current_residual = right - left

            previous = 0
            for i in range(n_patch_all):
                boundary = (i + 1) * patch_len / self.time_scale
                if i == n_patch_all - 1:
                    current = int((xy_mark <= boundary).sum())
                else:
                    current = int((xy_mark < boundary).sum())
                current_len = current - previous
                if i == n_patch:
                    current_len = seq_residual_len + (current_len - current_residual)
                patch_len_max = max(patch_len_max, current_len)
                previous = current

        seq_max = max(self.stats.seq_len_max_irr, n_patch * patch_len_max + seq_residual_len)
        pred_max = n_patch_all * patch_len_max - seq_max

        n_patch_all_list: list[int] = []
        previous_n_patch_all = math.ceil(self.window_len / patch_len)
        for i, current_patch_len in enumerate(patch_len_list):
            if i == 0:
                n_patch_all_list.append(previous_n_patch_all)
            else:
                current_n_patch_all = math.ceil(previous_n_patch_all / (patch_len_list[i - 1] // current_patch_len))
                n_patch_all_list.append(current_n_patch_all)
                previous_n_patch_all = current_n_patch_all
        n_patch_all_list.reverse()

        length_list = [n_patch_count * current_len for n_patch_count, current_len in zip(n_patch_all_list, patch_len_list)]
        if length_list:
            n_patch_pad = (max(length_list) - length_list[-1]) / patch_len
            pred_max += int(n_patch_pad * patch_len_max)

        return seq_max, pred_max, patch_len_max


def _num_patches(length: int, patch_len: int, patch_stride: int) -> int:
    return max(1, math.ceil((length - patch_len) / patch_stride) + 1)


Data = USHCNDebrouwer2019Dataset
