"""General training helpers."""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


class EarlyStopping:
    """Stop training when validation loss has not improved for a while."""

    def __init__(self, patience: int = 7, delta: float = 0.0) -> None:
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_score: float | None = None
        self.early_stop = False

    def step(self, value: float) -> bool:
        score = -value
        if self.best_score is None:
            self.best_score = score
            return True
        if score < self.best_score + self.delta:
            self.counter += 1
            self.early_stop = self.counter >= self.patience
            return False
        self.best_score = score
        self.counter = 0
        return True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy from the deterministic PyTorch worker seed."""

    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_json(payload: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=target.parent, prefix=f".{target.name}.", delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    temporary.replace(target)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ExperimentLogger:
    """Small console-and-file logger for experiment runs."""

    def __init__(self, log_dir: str | Path, reset: bool = False) -> None:
        self.log_dir = ensure_dir(log_dir)
        self.log_path = self.log_dir / "log.txt"
        if reset:
            self.log_path.write_text("", encoding="utf-8")

    def log(self, message: str) -> None:
        print(message)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{message}\n")

    def save_json(self, payload: dict[str, Any], filename: str) -> None:
        save_json(payload, self.log_dir / filename)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
