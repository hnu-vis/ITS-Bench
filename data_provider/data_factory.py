"""Dataset and dataloader factory entry points."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any

import torch
from torch.utils.data import DataLoader

from data_provider.datasets.cesnet import CESNETDataset
from data_provider.datasets.fnspid import FNSPIDDataset
from data_provider.datasets.gdelt import GDELTDataset
from data_provider.datasets.human_activity import HumanActivityDataset
from data_provider.datasets.repohealth import RepoHealthDataset
from data_provider.datasets.studentlife import StudentLifeDataset
from data_provider.datasets.ushcn_debrouwer2019 import USHCNDebrouwer2019Dataset
from data_provider.utils.collate import CollateConfig, make_collate_fn
from utils.tools import seed_worker


DATASET_REGISTRY: dict[str, type] = {
    "CESNET": CESNETDataset,
    "FNSPID": FNSPIDDataset,
    "GDELT": GDELTDataset,
    "HumanActivity": HumanActivityDataset,
    "RepoHealth": RepoHealthDataset,
    "StudentLife": StudentLifeDataset,
    "USHCN_DeBrouwer2019": USHCNDebrouwer2019Dataset,
}


def register_dataset(name: str, dataset_cls: type) -> None:
    if name in DATASET_REGISTRY:
        raise ValueError(f"Dataset already registered: {name}")
    DATASET_REGISTRY[name] = dataset_cls


def prepare_data_args(args: Any, flags: Iterable[str] = ("train", "val", "test")) -> Any:
    """Populate args with irregular sequence lengths before model building."""

    max_seq_len = 0
    max_pred_len = 0
    max_patch_len = 0

    for flag in flags:
        dataset = _build_dataset(args, flag, context="prepare")
        collate_config = _make_collate_config(args, dataset, use_global=False)
        _write_split_data_args(args, flag, dataset, collate_config)
        max_seq_len = max(max_seq_len, collate_config.seq_len_max_irr)
        max_pred_len = max(max_pred_len, collate_config.pred_len_max_irr)
        if collate_config.patch_len_max_irr is not None:
            max_patch_len = max(max_patch_len, collate_config.patch_len_max_irr)

    args.seq_len_max_irr = max_seq_len
    args.pred_len_max_irr = max_pred_len
    args.patch_len_max_irr = max_patch_len or None
    return args


def data_provider(args: Any, flag: str) -> tuple[Any, DataLoader]:
    """Build a dataset and dataloader from argparse-style args."""

    shuffle = flag == "train"
    drop_last = flag == "train" and bool(getattr(args, "drop_last", False))
    batch_size = int(getattr(args, "batch_size", 32))
    if flag in {"val", "test", "test_all"}:
        batch_size = int(getattr(args, "eval_batch_size", batch_size))

    dataset = _build_dataset(args, flag, context="loader")
    split_collate_config = _make_collate_config(args, dataset, use_global=False)
    _write_split_data_args(args, flag, dataset, split_collate_config)
    collate_config = _make_collate_config(args, dataset, use_global=True)
    _write_global_data_args(args, collate_config)
    collate_fn: Callable = make_collate_fn(collate_config, mode=getattr(args, "collate_mode", "standard"))

    split_offset = {"train": 0, "val": 1, "test": 2, "test_all": 3}.get(flag, 4)
    generator = torch.Generator()
    generator.manual_seed(int(getattr(args, "seed", 2024)) + split_offset)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=int(getattr(args, "num_workers", 0)),
        drop_last=drop_last,
        collate_fn=collate_fn,
        pin_memory=bool(getattr(args, "pin_memory", False)),
        worker_init_fn=seed_worker,
        generator=generator,
    )
    return dataset, loader


def _build_dataset(args: Any, flag: str, context: str = "loader") -> Any:
    data_name = getattr(args, "data", None)
    dataset_cls = _get_dataset_cls(data_name)
    root_path = getattr(args, "root_path", None)
    data_path = getattr(args, "data_path", None)
    stage = "Preparing" if context == "prepare" else "Loading"
    print(f"[{stage} dataset] data={data_name}, split={flag}, root_path={root_path}, data_path={data_path}", flush=True)
    dataset = dataset_cls(
        root_path=root_path,
        data_path=data_path,
        flag=flag,
        seq_len=int(getattr(args, "seq_len")),
        pred_len=int(getattr(args, "pred_len")),
        data_format=getattr(args, "data_format", "sparse"),
        train_ratio=float(getattr(args, "train_ratio", 0.6)),
        val_ratio=float(getattr(args, "val_ratio", 0.2)),
        drop_empty_y=bool(getattr(args, "drop_empty_y", True)),
    )
    print(f"[{stage} dataset] data={data_name}, split={flag}, samples={len(dataset)}", flush=True)
    return dataset


def _make_collate_config(args: Any, dataset: Any, use_global: bool = True) -> CollateConfig:
    config = dataset.make_collate_config(
        mode=getattr(args, "collate_mode", "standard"),
        patch_len=getattr(args, "patch_len", None),
        patch_len_list=_parse_int_list(getattr(args, "patch_len_list", None)),
        patch_stride=getattr(args, "patch_stride", None),
        task_name=getattr(args, "task_name", "forecast"),
        missing_rate=float(getattr(args, "missing_rate", 0.0)),
    )
    if not use_global:
        return config

    updates: dict[str, int] = {}
    global_seq_len = int(getattr(args, "seq_len_max_irr", 0) or 0)
    global_pred_len = int(getattr(args, "pred_len_max_irr", 0) or 0)
    if global_seq_len > 0:
        updates["seq_len_max_irr"] = max(global_seq_len, config.seq_len_max_irr)
    if global_pred_len > 0:
        updates["pred_len_max_irr"] = max(global_pred_len, config.pred_len_max_irr)

    global_patch_len = getattr(args, "patch_len_max_irr", None)
    if config.patch_len_max_irr is not None and global_patch_len is not None:
        updates["patch_len_max_irr"] = max(int(global_patch_len), config.patch_len_max_irr)

    return replace(config, **updates) if updates else config


def _write_split_data_args(args: Any, flag: str, dataset: Any, collate_config: CollateConfig) -> None:
    prefix = "test_all" if flag == "test_all" else flag
    setattr(args, f"{prefix}_seq_len_max_irr", collate_config.seq_len_max_irr)
    setattr(args, f"{prefix}_pred_len_max_irr", collate_config.pred_len_max_irr)
    setattr(args, f"{prefix}_patch_len_max_irr", collate_config.patch_len_max_irr)
    setattr(args, f"{prefix}_n_samples", len(dataset))


def _write_global_data_args(args: Any, collate_config: CollateConfig) -> None:
    args.seq_len_max_irr = max(int(getattr(args, "seq_len_max_irr", 0) or 0), collate_config.seq_len_max_irr)
    args.pred_len_max_irr = max(int(getattr(args, "pred_len_max_irr", 0) or 0), collate_config.pred_len_max_irr)
    current_patch_len = getattr(args, "patch_len_max_irr", None)
    if collate_config.patch_len_max_irr is not None:
        args.patch_len_max_irr = max(int(current_patch_len or 0), collate_config.patch_len_max_irr)
    elif current_patch_len is None:
        args.patch_len_max_irr = None


def _get_dataset_cls(name: str | None) -> type:
    if name is None:
        raise ValueError("Please set --data.")
    if name not in DATASET_REGISTRY:
        available = ", ".join(sorted(DATASET_REGISTRY))
        raise ValueError(f"Unknown dataset '{name}'. Available datasets: {available}.")
    return DATASET_REGISTRY[name]


def _parse_int_list(value: Any) -> tuple[int, ...] | None:
    if value is None or value == "":
        return None
    if isinstance(value, (list, tuple)):
        return tuple(int(item) for item in value)
    return tuple(int(item.strip()) for item in str(value).split(",") if item.strip())


__all__ = ["DATASET_REGISTRY", "data_provider", "prepare_data_args", "register_dataset"]
