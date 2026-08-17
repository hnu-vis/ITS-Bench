"""HumanActivity dataset loader for ITSF.

The loader reads the processed sparse/wide HumanActivity file and cuts each
record into forecasting windows. Windows advance by ``seq_len + pred_len`` and
marks are normalized by the fixed window size:

    normalized_time = (time - window_start) / (seq_len + pred_len)
"""

from __future__ import annotations

from pathlib import Path

from data_provider.datasets.base import BaseDataset, Flag, Format


class HumanActivityDataset(BaseDataset):
    """Windowed HumanActivity dataset."""

    dataset_name = "HumanActivity"
    n_variables = 12
    variable_names = [f"variable{i}" for i in range(1, n_variables + 1)]
    sparse_observed = False

    def __init__(
        self,
        root_path: str | Path | None = None,
        data_path: str | Path | None = None,
        flag: Flag = "train",
        seq_len: int = 3000,
        pred_len: int = 300,
        data_format: Format = "sparse",
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        drop_empty_y: bool = True,
    ) -> None:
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
    def default_data_path(cls, root_path: Path, data_format: Format) -> Path:
        filename = "HumanActivity_sparse.parquet" if data_format == "sparse" else "HumanActivity.csv"
        return root_path / "datasets" / "processed" / "HumanActivity" / filename


Data = HumanActivityDataset
