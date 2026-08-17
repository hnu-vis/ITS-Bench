"""Configuration helpers for ITSF runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ITSF_ROOT = Path(__file__).resolve().parents[1]
DATASET_CONFIG_DIR = ITSF_ROOT / "configs" / "datasets"


def load_dataset_config(data_name: str, config_dir: str | Path | None = None) -> dict[str, Any]:
    """Load dataset defaults by name.

    The lookup first tries an exact file name such as ``HumanActivity.json`` and
    then falls back to case-insensitive matching inside the config directory.
    """

    directory = Path(config_dir) if config_dir is not None else DATASET_CONFIG_DIR
    path = _resolve_config_path(data_name, directory)
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Dataset config must be a JSON object: {path}")
    return _expand_dataset_paths(config)


def _resolve_config_path(data_name: str, directory: Path) -> Path:
    candidates = [directory / f"{data_name}.json", directory / f"{data_name.lower()}.json"]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    if directory.exists():
        lower_name = data_name.lower()
        for candidate in directory.glob("*.json"):
            if candidate.stem.lower() == lower_name:
                return candidate

    available = []
    if directory.exists():
        available = sorted(path.stem for path in directory.glob("*.json"))
    available_text = ", ".join(available) or "none"
    raise FileNotFoundError(
        f"Dataset config for '{data_name}' was not found in {directory}. "
        f"Available configs: {available_text}."
    )


def _expand_dataset_paths(config: dict[str, Any]) -> dict[str, Any]:
    expanded = dict(config)
    root_path = expanded.get("root_path")
    if isinstance(root_path, str):
        root_path = root_path.replace("${ITSF_ROOT}", str(ITSF_ROOT))
        expanded["root_path"] = str(Path(root_path).expanduser())

    data_path = expanded.get("data_path")
    if isinstance(data_path, str):
        data_path = data_path.replace("${ITSF_ROOT}", str(ITSF_ROOT))
        path = Path(data_path).expanduser()
        if not path.is_absolute():
            base = Path(expanded.get("root_path") or ITSF_ROOT)
            path = base / path
        expanded["data_path"] = str(path)
    return expanded
