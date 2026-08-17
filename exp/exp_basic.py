"""Base experiment class."""

from __future__ import annotations

from typing import Any

import torch

from models import build_model


class ExpBasic:
    def __init__(self, args: Any) -> None:
        self.args = args
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self) -> torch.nn.Module:
        return build_model(self.args)

    def _acquire_device(self) -> torch.device:
        use_gpu = bool(getattr(self.args, "use_gpu", True)) and torch.cuda.is_available()
        if use_gpu:
            gpu = int(getattr(self.args, "gpu", 0))
            return torch.device(f"cuda:{gpu}")
        return torch.device("cpu")

    def train(self, setting: str) -> torch.nn.Module:
        raise NotImplementedError

    def test(self, setting: str, test: int = 0) -> dict[str, float]:
        raise NotImplementedError
