"""FNSPID dataset loader for ITSF.

The loader reads the processed wide FNSPID table and cuts each stock symbol into
forecasting windows. ``seq_len`` and ``pred_len`` are in days.
"""

from __future__ import annotations

from pathlib import Path

from data_provider.datasets.base import BaseDataset, Flag


class FNSPIDDataset(BaseDataset):
    """Windowed FNSPID dataset split by stock symbol record."""

    dataset_name = "FNSPID"
    variable_names = ["open", "high", "low", "close", "adj_close", "volume"]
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
            raise ValueError("FNSPID preprocessing writes a wide table; please use data_format='wide'.")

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
            raise ValueError("FNSPID preprocessing writes a wide table; please use data_format='wide'.")
        return root_path / "datasets" / "processed" / "FNSPID" / "FNSPID.parquet"


Data = FNSPIDDataset
