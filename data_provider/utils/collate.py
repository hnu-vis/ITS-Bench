"""Batch collation utilities for ITSF irregular time series."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Literal

import torch
from torch import Tensor


TaskName = Literal["forecast", "imputation"]
CollateMode = Literal["standard", "patch", "fractal"]


@dataclass(frozen=True)
class CollateConfig:
    """Explicit configuration for ITSF collate functions.

    ``seq_len`` and ``pred_len`` are measured in the same time units as the
    normalized marks' source window. By default, marks are expected to be
    normalized by ``seq_len + pred_len`` before collation. Datasets whose
    prediction length counts observations instead of time units can set
    ``time_scale`` to the denominator used by their marks.
    """

    seq_len: int
    pred_len: int
    seq_len_max_irr: int
    pred_len_max_irr: int
    task_name: TaskName = "forecast"
    missing_rate: float = 0.0
    patch_len: int | None = None
    patch_len_max_irr: int | None = None
    patch_stride: int | None = None
    patch_len_list: tuple[int, ...] | None = None
    time_scale: float | None = None

    @property
    def total_len(self) -> float:
        return float(self.time_scale) if self.time_scale is not None else float(self.seq_len + self.pred_len)


def make_collate_fn(config: CollateConfig, mode: CollateMode = "standard") -> Callable[[list[dict[str, Any]]], dict[str, Tensor]]:
    if mode == "standard":
        return lambda batch: collate_standard(batch, config)
    if mode == "patch":
        return lambda batch: collate_patch(batch, config)
    if mode == "fractal":
        return lambda batch: collate_fractal(batch, config)
    raise ValueError(f"Unknown collate mode: {mode}")


def collate_standard(batch: list[dict[str, Any]], config: CollateConfig) -> dict[str, Tensor]:
    xs = _pad_3d([sample["x"] for sample in batch], config.seq_len_max_irr, padding_value=float("nan"))
    ys = _pad_3d([sample["y"] for sample in batch], config.pred_len_max_irr, padding_value=float("nan"))
    x_masks = _pad_3d([sample["x_mask"] for sample in batch], config.seq_len_max_irr, padding_value=0.0)
    y_masks = _pad_3d([sample["y_mask"] for sample in batch], config.pred_len_max_irr, padding_value=0.0)
    x_marks = _pad_marks([sample["x_mark"] for sample in batch], config.seq_len_max_irr)
    y_marks = _pad_marks([sample["y_mark"] for sample in batch], config.pred_len_max_irr)

    xs, x_masks, ys, y_masks = _apply_missingness(xs, x_masks, ys, y_masks, config)

    return {
        "x": torch.nan_to_num(xs),
        "x_mark": _fill_missing_x_marks(x_marks, config),
        "x_mask": x_masks.float(),
        "y": torch.nan_to_num(ys),
        "y_mark": _fill_missing_y_marks(y_marks),
        "y_mask": y_masks.float(),
        "sample_ID": torch.as_tensor([sample["sample_ID"] for sample in batch], dtype=torch.float32),
    }



def collate_fractal(batch: list[dict[str, Any]], config: CollateConfig) -> dict[str, Tensor]:
    """Fractal patch collation, matching the ReIMTS-style split.

    Samples are first concatenated along time as ``[x, y]``, split into equal
    time patches over the full ``seq_len + pred_len`` window, padded per patch,
    and finally split back into x/y by the precomputed irregular split length.
    """

    if config.task_name == "imputation":
        raise NotImplementedError("fractal collate is only implemented for forecasting")
    if not config.patch_len_list:
        raise ValueError("fractal collate requires patch_len_list")
    if config.patch_len_max_irr is None or config.patch_len_max_irr <= 0:
        raise ValueError("fractal collate requires a positive patch_len_max_irr")

    patch_len = config.patch_len_list[-1]
    n_patch_all = math.ceil(config.total_len / patch_len)
    patch_len_max = config.patch_len_max_irr

    xy_patches: list[Tensor] = []
    xy_mask_patches: list[Tensor] = []
    xy_mark_patches: list[Tensor] = []

    for sample in batch:
        xy = torch.cat([sample["x"], sample["y"]], dim=0)
        xy_mask = torch.cat([sample["x_mask"], sample["y_mask"]], dim=0)
        xy_mark = torch.cat([sample["x_mark"], sample["y_mark"]], dim=0)

        previous = 0
        for i in range(n_patch_all):
            boundary = (i + 1) * patch_len / config.total_len
            current = int((xy_mark < boundary).sum().item())
            xy_patches.append(xy[previous:current])
            xy_mask_patches.append(xy_mask[previous:current])
            xy_mark_patches.append(xy_mark[previous:current])
            previous = current

    xy_values = _pad_3d(xy_patches, patch_len_max, padding_value=float("nan")).reshape(len(batch), n_patch_all * patch_len_max, -1)
    xy_masks = _pad_3d(xy_mask_patches, patch_len_max, padding_value=0.0).reshape(len(batch), n_patch_all * patch_len_max, -1)
    xy_marks = _pad_marks(xy_mark_patches, patch_len_max).reshape(len(batch), n_patch_all * patch_len_max, 1)

    xs = xy_values[:, : config.seq_len_max_irr]
    x_masks = xy_masks[:, : config.seq_len_max_irr]
    x_marks = xy_marks[:, : config.seq_len_max_irr]
    ys = xy_values[:, config.seq_len_max_irr : config.seq_len_max_irr + config.pred_len_max_irr]
    y_masks = xy_masks[:, config.seq_len_max_irr : config.seq_len_max_irr + config.pred_len_max_irr]
    y_marks = xy_marks[:, config.seq_len_max_irr : config.seq_len_max_irr + config.pred_len_max_irr]

    xs, x_masks, ys, y_masks = _apply_missingness(xs, x_masks, ys, y_masks, config)

    return {
        "x": torch.nan_to_num(xs),
        "x_mark": _fill_missing_x_marks(x_marks, config),
        "x_mask": x_masks.float(),
        "y": torch.nan_to_num(ys),
        "y_mark": _fill_missing_y_marks(y_marks),
        "y_mask": y_masks.float(),
        "sample_ID": torch.as_tensor([sample["sample_ID"] for sample in batch], dtype=torch.float32),
    }

def collate_patch(batch: list[dict[str, Any]], config: CollateConfig) -> dict[str, Tensor]:
    if config.patch_len is None or config.patch_len <= 0:
        raise ValueError("patch collate requires a positive patch_len")
    if config.patch_len_max_irr is None or config.patch_len_max_irr <= 0:
        raise ValueError("patch collate requires a positive patch_len_max_irr")
    patch_stride = config.patch_stride if config.patch_stride is not None else config.patch_len
    if patch_stride <= 0:
        raise ValueError("patch collate requires a positive patch_stride")

    n_patch_x = _num_patches(config.seq_len, config.patch_len, patch_stride)
    n_patch_y = _num_patches(config.pred_len, config.patch_len, patch_stride)
    patch_len_max = config.patch_len_max_irr

    x_patches: list[Tensor] = []
    y_patches: list[Tensor] = []
    x_mask_patches: list[Tensor] = []
    y_mask_patches: list[Tensor] = []
    x_mark_patches: list[Tensor] = []
    y_mark_patches: list[Tensor] = []

    for sample in batch:
        x = sample["x"]
        y = sample["y"]
        x_mask = sample["x_mask"]
        y_mask = sample["y_mask"]
        x_mark = sample["x_mark"]
        y_mark = sample["y_mark"]

        for i in range(n_patch_x):
            start = i * patch_stride / config.total_len
            end = (i * patch_stride + config.patch_len) / config.total_len
            patch_mask = (x_mark >= start) & (x_mark < end)
            x_patches.append(x[patch_mask])
            x_mask_patches.append(x_mask[patch_mask])
            x_mark_patches.append(x_mark[patch_mask])

        for j in range(n_patch_y):
            start = (config.seq_len + j * patch_stride) / config.total_len
            end = (config.seq_len + j * patch_stride + config.patch_len) / config.total_len
            patch_mask = (y_mark >= start) & (y_mark < end)
            y_patches.append(y[patch_mask])
            y_mask_patches.append(y_mask[patch_mask])
            y_mark_patches.append(y_mark[patch_mask])

    xs = _pad_3d(x_patches, patch_len_max, padding_value=float("nan")).reshape(len(batch), n_patch_x * patch_len_max, -1)
    ys = _pad_3d(y_patches, patch_len_max, padding_value=float("nan")).reshape(len(batch), n_patch_y * patch_len_max, -1)
    x_masks = _pad_3d(x_mask_patches, patch_len_max, padding_value=0.0).reshape(len(batch), n_patch_x * patch_len_max, -1)
    y_masks = _pad_3d(y_mask_patches, patch_len_max, padding_value=0.0).reshape(len(batch), n_patch_y * patch_len_max, -1)
    x_marks = _pad_marks(x_mark_patches, patch_len_max).reshape(len(batch), n_patch_x * patch_len_max, 1)
    y_marks = _pad_marks(y_mark_patches, patch_len_max).reshape(len(batch), n_patch_y * patch_len_max, 1)

    xs, x_masks, ys, y_masks = _apply_missingness(xs, x_masks, ys, y_masks, config)

    return {
        "x": torch.nan_to_num(xs),
        "x_mark": _fill_missing_x_marks(x_marks, config),
        "x_mask": x_masks.float(),
        "y": torch.nan_to_num(ys),
        "y_mark": _fill_missing_y_marks(y_marks),
        "y_mask": y_masks.float(),
        "sample_ID": torch.as_tensor([sample["sample_ID"] for sample in batch], dtype=torch.float32),
    }


def _num_patches(length: int, patch_len: int, patch_stride: int) -> int:
    return max(1, math.ceil((length - patch_len) / patch_stride) + 1)


def _pad_3d(sequences: list[Tensor], target_len: int, padding_value: float) -> Tensor:
    if not sequences:
        raise ValueError("Cannot collate an empty batch")
    feature_dim = sequences[0].shape[-1]
    output = torch.full((len(sequences), target_len, feature_dim), padding_value, dtype=torch.float32)
    for idx, sequence in enumerate(sequences):
        length = min(sequence.shape[0], target_len)
        if length > 0:
            output[idx, :length] = sequence[:length].float()
    return output


def _pad_marks(sequences: list[Tensor], target_len: int) -> Tensor:
    output = torch.full((len(sequences), target_len, 1), float("nan"), dtype=torch.float32)
    for idx, sequence in enumerate(sequences):
        length = min(sequence.shape[0], target_len)
        if length > 0:
            output[idx, :length, 0] = sequence[:length].float()
    return output


def _fill_missing_x_marks(x_marks: Tensor, config: CollateConfig) -> Tensor:
    if not torch.isnan(x_marks).any():
        return x_marks.float()
    fallback = torch.linspace(
        start=config.seq_len / config.total_len - 0.02,
        end=config.seq_len / config.total_len - 0.001,
        steps=x_marks.shape[1],
        device=x_marks.device,
    ).view(1, -1, 1)
    return torch.where(torch.isnan(x_marks), fallback, x_marks).float()


def _fill_missing_y_marks(y_marks: Tensor) -> Tensor:
    if not torch.isnan(y_marks).any():
        return y_marks.float()
    fallback = torch.linspace(
        start=0.98,
        end=0.999,
        steps=y_marks.shape[1],
        device=y_marks.device,
    ).view(1, -1, 1)
    return torch.where(torch.isnan(y_marks), fallback, y_marks).float()


def _apply_missingness(xs: Tensor, x_masks: Tensor, ys: Tensor, y_masks: Tensor, config: CollateConfig) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if config.missing_rate <= 0:
        return xs, x_masks, ys, y_masks

    available = torch.where(x_masks.reshape(-1) > 0)[0]
    n_mask = int(config.missing_rate * available.numel())
    if n_mask > 0:
        selected = available[torch.randperm(available.numel(), device=available.device)[:n_mask]]
        xs.reshape(-1)[selected] = torch.nan
        x_masks.reshape(-1)[selected] = 0

    if config.task_name == "imputation":
        y_masks = y_masks.int().sub(x_masks.int()).clamp_min(0).float()
        ys = ys - xs

    return xs, x_masks, ys, y_masks
