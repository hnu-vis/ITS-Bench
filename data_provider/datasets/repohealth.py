"""RepoHealth dataset loader for ITSF.

The loader reads the processed wide RepoHealth table and cuts each repository
into forecasting windows. ``seq_len`` and ``pred_len`` are in days.
"""

from __future__ import annotations

from pathlib import Path

from data_provider.datasets.base import BaseDataset, Flag


class RepoHealthDataset(BaseDataset):
    """Windowed RepoHealth dataset split by repository record."""

    dataset_name = "RepoHealth"
    variable_names = [
        "open_issues",
        "new_issues",
        "closed_issues",
        "avg_age_open_issues_hr",
        "issue_comment_volume",
        "open_prs",
        "new_prs",
        "merged_prs",
        "avg_age_open_prs_hr",
        "pr_comment_volume",
    ]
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
            raise ValueError("RepoHealth preprocessing writes a wide table; please use data_format='wide'.")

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
            raise ValueError("RepoHealth preprocessing writes a wide table; please use data_format='wide'.")
        return root_path / "datasets" / "processed" / "RepoHealth" / "RepoHealth.parquet"

    def _split_record_ids(self, record_ids: list[str], flag: Flag, train_ratio: float, val_ratio: float) -> list[str]:
        if flag == "test_all":
            return record_ids

        n_records = len(record_ids)
        n_train = int(n_records * train_ratio)
        n_val = int(n_records * val_ratio)
        if val_ratio > 0 and n_val == 0 and n_records - n_train >= 2:
            n_val = 1
        if n_train + n_val >= n_records:
            n_train = max(1, n_records - n_val - 1)

        if flag == "train":
            return record_ids[:n_train]
        if flag == "val":
            return record_ids[n_train : n_train + n_val]
        return record_ids[n_train + n_val :]


Data = RepoHealthDataset
