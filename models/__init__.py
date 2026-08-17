"""Model registry for ITSF."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any

import torch.nn as nn


ModelBuilder = Callable[[Any], nn.Module]
MODEL_REGISTRY: dict[str, ModelBuilder] = {}


def register_model(name: str, builder: ModelBuilder) -> None:
    key = name.lower()
    if key in MODEL_REGISTRY:
        raise ValueError(f"Model already registered: {name}")
    MODEL_REGISTRY[key] = builder


def build_model(args: Any) -> nn.Module:
    model_name = getattr(args, "model", None)
    if not model_name:
        raise ValueError("Please set --model before building a model.")

    builder = MODEL_REGISTRY.get(str(model_name).lower())
    if builder is None:
        available = ", ".join(sorted(MODEL_REGISTRY)) or "none"
        raise NotImplementedError(
            f"Model '{model_name}' is not implemented yet. "
            f"Register it in ITSF.models before training. Available models: {available}."
        )
    return builder(args)


_EXPORTS = {
    "HyperIMTS": ("HyperIMTS", "HyperIMTS"),
    "APN": ("APN", "APN"),
    "tPatchGNN": ("tPatchGNN", "tPatchGNN"),
    "GraFITi": ("GraFITi", "GraFITi"),
    "ASTGI": ("ASTGI", "ASTGI"),
    "KAFNet": ("KAFNet", "KAFNet"),
    "GRU_D": ("GRU_D", "GRU_D"),
    "mTAN": ("mTAN", "mTAN"),
    "SeFT": ("SeFT", "SeFT"),
}


def _load(module_name: str, class_name: str) -> type[nn.Module]:
    return getattr(import_module(f"{__name__}.{module_name}"), class_name)


def _lazy_builder(module_name: str, class_name: str) -> ModelBuilder:
    def builder(args: Any) -> nn.Module:
        return _load(module_name, class_name)(args)

    return builder


for registered_name, export_name in (
    ("HyperIMTS", "HyperIMTS"), ("APN", "APN"), ("tPatchGNN", "tPatchGNN"),
    ("GraFITi", "GraFITi"), ("ASTGI", "ASTGI"),
    ("KAFNet", "KAFNet"), ("GRU_D", "GRU_D"),
    ("mTAN", "mTAN"), ("SeFT", "SeFT"),
):
    module_name, class_name = _EXPORTS[export_name]
    register_model(registered_name, _lazy_builder(module_name, class_name))


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, class_name = _EXPORTS[name]
        value = _load(module_name, class_name)
        globals()[name] = value
        return value
    raise AttributeError(name)


__all__ = [
    "MODEL_REGISTRY", "HyperIMTS", "APN", "tPatchGNN", "GraFITi",
    "ASTGI", "KAFNet", "GRU_D",
    "mTAN", "SeFT", "build_model", "register_model",
]
