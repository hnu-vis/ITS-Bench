"""StudentLife dataset loader for ITSF."""

from __future__ import annotations

from pathlib import Path

from data_provider.datasets.base import BaseDataset, Format


class StudentLifeDataset(BaseDataset):
    """Windowed StudentLife dataset split by student record."""

    dataset_name = "StudentLife"
    variable_names = [
        "act_on_bike",
        "act_in_vehicle",
        "act_still",
        "loc_home_duration",
        "loc_study_duration",
        "loc_workout_duration",
        "sleep_duration",
        "unlock_num_ep_0",
        "act_walking",
    ]
    n_variables = len(variable_names)

    @classmethod
    def default_data_path(cls, root_path: Path, data_format: Format) -> Path:
        filename = "StudentLife_sparse.parquet" if data_format == "sparse" else "StudentLife.parquet"
        return root_path / "datasets" / "processed" / "StudentLife" / filename


Data = StudentLifeDataset
