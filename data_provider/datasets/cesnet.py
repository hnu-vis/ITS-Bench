"""CESNET dataset loader for ITSF.

The loader reads the processed wide CESNET table and cuts each network entity
into forecasting windows. ``seq_len`` and ``pred_len`` are in minutes.
"""

from __future__ import annotations

from pathlib import Path

from data_provider.datasets.base import BaseDataset, Flag


class CESNETDataset(BaseDataset):
    """Windowed CESNET dataset split by network entity record."""

    dataset_name = "CESNET"
    variable_names = [
        "n_flows",
        "n_packets",
        "n_bytes",
        "n_dest_ip",
        "tcp_udp_ratio",
        "dir_ratio_packets",
        "avg_duration",
        "avg_ttl",
        "connection_count",
        "error_rate",
    ]
    n_variables = len(variable_names)

    def __init__(
        self,
        root_path: str | Path | None = None,
        data_path: str | Path | None = None,
        flag: Flag = "train",
        seq_len: int = 1440,
        pred_len: int = 240,
        data_format: str = "wide",
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        drop_empty_y: bool = True,
    ) -> None:
        if data_format != "wide":
            raise ValueError("CESNET preprocessing writes a wide table; please use data_format='wide'.")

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
            raise ValueError("CESNET preprocessing writes a wide table; please use data_format='wide'.")
        return root_path / "datasets" / "processed" / "CESNET" / "CESNET.parquet"


Data = CESNETDataset
