"""Shared dataset implementations for ITSF tabular time-series data."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset

from data_provider.utils.collate import CollateConfig


Flag = Literal["train", "val", "test", "test_all"]
Format = Literal["sparse", "wide"]
CollateMode = Literal["standard", "patch", "fractal"]
TaskName = Literal["forecast", "imputation"]


@dataclass(frozen=True)
class WindowSample:
    sample_id: int
    record_id: str
    window_start: int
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


class BaseDataset(Dataset):
    """Base loader for processed sparse/wide record-time-feature tables.

    Subclasses define ``dataset_name``, ``variable_names``, and
    ``default_data_path``. The common implementation reads the processed table,
    groups it by ``record_id``, cuts each record into fixed time windows, and
    returns the standard ITSF sample dictionary used by the collate functions.
    """

    dataset_name = "BaseDataset"
    variable_names: list[str] = []
    n_variables = 0
    time_scale: float | None = None
    sparse_observed = True

    def __init__(
        self,
        root_path: str | Path | None = None,
        data_path: str | Path | None = None,
        flag: Flag = "train",
        seq_len: int = 30,
        pred_len: int = 7,
        data_format: Format = "sparse",
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        drop_empty_y: bool = True,
    ) -> None:
        if flag not in {"train", "val", "test", "test_all"}:
            raise ValueError(f"Unexpected flag: {flag}")
        if seq_len <= 0 or pred_len <= 0:
            raise ValueError("seq_len and pred_len must be positive")
        if data_format not in {"sparse", "wide"}:
            raise ValueError(f"Unexpected data_format: {data_format}")
        if not 0 < train_ratio < 1 or not 0 <= val_ratio < 1 or train_ratio + val_ratio >= 1:
            raise ValueError("Expected 0 < train_ratio, 0 <= val_ratio, and train_ratio + val_ratio < 1")
        if not self.variable_names:
            raise ValueError(f"{self.__class__.__name__} must define variable_names")

        self.root_path = Path(root_path) if root_path is not None else Path(__file__).resolve().parents[2]
        self.data_path = Path(data_path) if data_path is not None else self.default_data_path(self.root_path, data_format)
        self.flag = flag
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.data_format = data_format
        self.window_len = seq_len + pred_len
        self.drop_empty_y = drop_empty_y
        self.n_variables = len(self.variable_names)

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
        raise NotImplementedError(f"{cls.__name__} must implement default_data_path")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Tensor | int | str]:
        sample = self.samples[index]
        return {
            "sample_ID": sample.sample_id,
            "record_id": sample.record_id,
            "window_start": sample.window_start,
            "x": torch.as_tensor(sample.x, dtype=torch.float32),
            "y": torch.as_tensor(sample.y, dtype=torch.float32),
            "x_mask": torch.as_tensor(sample.x_mask, dtype=torch.float32),
            "y_mask": torch.as_tensor(sample.y_mask, dtype=torch.float32),
            "x_mark": torch.as_tensor(sample.x_time, dtype=torch.float32),
            "y_mark": torch.as_tensor(sample.y_time, dtype=torch.float32),
        }

    def make_collate_config(
        self,
        mode: CollateMode = "standard",
        patch_len: int | None = None,
        patch_len_list: list[int] | tuple[int, ...] | None = None,
        patch_stride: int | None = None,
        task_name: TaskName = "forecast",
        missing_rate: float = 0.0,
    ) -> CollateConfig:
        if mode == "standard":
            return CollateConfig(
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                seq_len_max_irr=self.stats.seq_len_max_irr,
                pred_len_max_irr=self.stats.pred_len_max_irr,
                task_name=task_name,
                missing_rate=missing_rate,
                time_scale=self.time_scale,
            )

        if mode == "patch":
            if patch_len is None or patch_len <= 0:
                raise ValueError("patch mode requires a positive patch_len")
            patch_stride = patch_stride if patch_stride is not None else patch_len
            if patch_stride <= 0:
                raise ValueError("patch mode requires a positive patch_stride")
            patch_len_max_irr = self._patch_len_max_irr(patch_len, patch_stride)
            return CollateConfig(
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                seq_len_max_irr=max(self.stats.seq_len_max_irr, patch_len_max_irr * _num_patches(self.seq_len, patch_len, patch_stride)),
                pred_len_max_irr=max(self.stats.pred_len_max_irr, patch_len_max_irr * _num_patches(self.pred_len, patch_len, patch_stride)),
                task_name=task_name,
                missing_rate=missing_rate,
                patch_len=patch_len,
                patch_len_max_irr=patch_len_max_irr,
                patch_stride=patch_stride,
                time_scale=self.time_scale,
            )

        if mode == "fractal":
            if patch_len_list is None:
                if patch_len is None:
                    raise ValueError("fractal mode requires patch_len_list or patch_len")
                patch_len_list = (patch_len,)
            patch_len_tuple = tuple(patch_len_list)
            if not patch_len_tuple or any(length <= 0 for length in patch_len_tuple):
                raise ValueError("patch_len_list must contain positive lengths")
            seq_max, pred_max, patch_max = self._fractal_lengths(patch_len_tuple)
            return CollateConfig(
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                seq_len_max_irr=seq_max,
                pred_len_max_irr=pred_max,
                task_name=task_name,
                missing_rate=missing_rate,
                patch_len=patch_len_tuple[-1],
                patch_len_max_irr=patch_max,
                patch_len_list=patch_len_tuple,
                time_scale=self.time_scale,
            )

        raise ValueError(f"Unknown collate mode: {mode}")

    def _load_records(self) -> dict[str, pd.DataFrame]:
        if not self.data_path.exists():
            raise FileNotFoundError(f"Processed {self.dataset_name} file not found: {self.data_path}")

        if self.data_path.suffix == ".parquet":
            frame = pd.read_parquet(self.data_path)
        else:
            frame = pd.read_csv(self.data_path)

        if self.data_format == "sparse":
            required = {"record_id", "time", "variable", "value"}
            missing = required.difference(frame.columns)
            if missing:
                raise ValueError(f"Sparse {self.dataset_name} data is missing columns: {sorted(missing)}")
            frame = frame.pivot_table(
                index=["record_id", "time"],
                columns="variable",
                values="value",
                aggfunc="mean",
                observed=self.sparse_observed,
            ).reset_index()
            frame.columns.name = None
        else:
            required = {"record_id", "time", *self.variable_names}
            missing = required.difference(frame.columns)
            if missing:
                raise ValueError(f"Wide {self.dataset_name} data is missing columns: {sorted(missing)}")

        for variable in self.variable_names:
            if variable not in frame.columns:
                frame[variable] = np.nan

        frame = frame[["record_id", "time", *self.variable_names]].copy()
        frame["record_id"] = frame["record_id"].astype(str)
        frame["time"] = frame["time"].astype(np.int64)
        frame = frame.sort_values(["record_id", "time"], kind="mergesort")

        return {
            record_id: group.drop(columns="record_id").reset_index(drop=True)
            for record_id, group in frame.groupby("record_id", sort=False)
        }

    @staticmethod
    def _split_record_ids(record_ids: list[str], flag: Flag, train_ratio: float, val_ratio: float) -> list[str]:
        if flag == "test_all":
            return record_ids
        n_records = len(record_ids)
        n_train = int(n_records * train_ratio)
        n_val = int(n_records * val_ratio)
        if flag == "train":
            return record_ids[:n_train]
        if flag == "val":
            return record_ids[n_train : n_train + n_val]
        return record_ids[n_train + n_val :]

    def _build_samples(self, records: dict[str, pd.DataFrame]) -> list[WindowSample]:
        samples: list[WindowSample] = []
        sample_id = 0

        for record_id, frame in records.items():
            times = frame["time"].to_numpy(dtype=np.int64)
            values = frame[self.variable_names].to_numpy(dtype=np.float32)
            mask = ~np.isnan(values)
            values = np.nan_to_num(values, nan=0.0)

            if len(times) == 0:
                continue

            t_max = int(times.max())
            for window_start in range(0, t_max - self.seq_len + 1, self.window_len):
                sample = self._make_sample(sample_id, record_id, window_start, times, values, mask)
                if sample is None:
                    continue
                samples.append(sample)
                sample_id += 1

        return samples

    def _make_sample(
        self,
        sample_id: int,
        record_id: str,
        window_start: int,
        times: np.ndarray,
        values: np.ndarray,
        mask: np.ndarray,
    ) -> WindowSample | None:
        x_end = window_start + self.seq_len
        y_end = window_start + self.window_len

        x_idx = (times >= window_start) & (times < x_end)
        y_idx = (times >= x_end) & (times < y_end)

        if not x_idx.any():
            return None
        if self.drop_empty_y and not y_idx.any():
            return None

        return WindowSample(
            sample_id=sample_id,
            record_id=record_id,
            window_start=window_start,
            x_time=((times[x_idx] - window_start) / self.window_len).astype(np.float32),
            y_time=((times[y_idx] - window_start) / self.window_len).astype(np.float32),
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
                start = i * patch_stride / self.window_len
                end = (i * patch_stride + patch_len) / self.window_len
                current = int(((sample.x_time >= start) & (sample.x_time < end)).sum())
                patch_len_max = max(patch_len_max, current)

            for j in range(n_patch_y):
                start = (self.seq_len + j * patch_stride) / self.window_len
                end = (self.seq_len + j * patch_stride + patch_len) / self.window_len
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
            left = int((xy_mark < (n_patch * patch_len / self.window_len)).sum())
            right = int((xy_mark < (self.seq_len / self.window_len)).sum())
            seq_residual_len = max(seq_residual_len, right - left)

        for sample in self.samples:
            xy_mark = np.concatenate([sample.x_time, sample.y_time], axis=0)
            left = int((xy_mark < (n_patch * patch_len / self.window_len)).sum())
            right = int((xy_mark < (self.seq_len / self.window_len)).sum())
            current_residual = right - left

            previous = 0
            for i in range(n_patch_all):
                current = int((xy_mark < ((i + 1) * patch_len / self.window_len)).sum())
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
