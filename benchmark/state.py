"""SQLite-backed persistent benchmark job state."""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Iterable

from utils.tools import utc_now


SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    model TEXT NOT NULL,
    dataset TEXT NOT NULL,
    seed INTEGER NOT NULL,
    train_required INTEGER NOT NULL,
    checkpoint_path TEXT NOT NULL DEFAULT '',
    result_path TEXT NOT NULL,
    evaluation_required INTEGER NOT NULL,
    status TEXT NOT NULL,
    priority INTEGER NOT NULL,
    gpu TEXT NOT NULL DEFAULT '',
    start_time TEXT NOT NULL DEFAULT '',
    end_time TEXT NOT NULL DEFAULT '',
    runtime REAL,
    error_message TEXT NOT NULL DEFAULT '',
    script_path TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    estimated_runtime_seconds REAL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (model, dataset, seed)
);
"""


class JobState:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=30)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.executescript(SCHEMA)
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def initialize(self, matrix_path: str | Path, results_root: str | Path) -> None:
        results_root = Path(results_root)
        with Path(matrix_path).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        now = utc_now()
        with self.connection:
            for row in rows:
                result_path = results_root / "raw" / row["dataset"] / row["model"] / f"seed_{row['seed']}.json"
                estimated = row.get("estimated_runtime_seconds") or None
                self.connection.execute(
                    """
                    INSERT INTO jobs (
                        model,dataset,seed,train_required,checkpoint_path,result_path,evaluation_required,
                        status,priority,script_path,attempts,estimated_runtime_seconds,updated_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(model,dataset,seed) DO UPDATE SET
                        train_required=excluded.train_required,
                        checkpoint_path=CASE WHEN jobs.checkpoint_path='' THEN excluded.checkpoint_path ELSE jobs.checkpoint_path END,
                        result_path=excluded.result_path,
                        evaluation_required=excluded.evaluation_required,
                        priority=excluded.priority,
                        script_path=excluded.script_path,
                        estimated_runtime_seconds=excluded.estimated_runtime_seconds,
                        updated_at=excluded.updated_at
                    """,
                    (
                        row["model"], row["dataset"], int(row["seed"]), row["train_required"] == "true",
                        row.get("checkpoint_path", ""), str(result_path), row["evaluation_required"] == "true",
                        row.get("status", "pending"), int(row["priority"]), row["script_path"],
                        int(row.get("attempts") or 0), None if estimated is None else float(estimated), now,
                    ),
                )

    def reset_stale_running(self) -> int:
        with self.connection:
            cursor = self.connection.execute(
                "UPDATE jobs SET status='pending', gpu='', error_message='reset stale running job after launcher restart', updated_at=? WHERE status='running'",
                (utc_now(),),
            )
        return cursor.rowcount

    def exclude_datasets(self, datasets: Iterable[str], reason: str) -> int:
        selected = sorted(set(datasets))
        if not selected:
            return 0
        placeholders = ",".join("?" for _ in selected)
        with self.connection:
            cursor = self.connection.execute(
                f"""
                UPDATE jobs
                SET status='excluded', gpu='', error_message=?, updated_at=?
                WHERE dataset IN ({placeholders}) AND status != 'excluded'
                """,
                (reason, utc_now(), *selected),
            )
        return cursor.rowcount

    def rows(self, where: str = "", parameters: Iterable[Any] = ()) -> list[dict[str, Any]]:
        query = "SELECT * FROM jobs"
        if where:
            query += " WHERE " + where
        query += " ORDER BY priority, COALESCE(estimated_runtime_seconds, 1e30), dataset, model, seed"
        return [dict(row) for row in self.connection.execute(query, tuple(parameters)).fetchall()]

    def update(self, model: str, dataset: str, seed: int, **fields: Any) -> None:
        allowed = {
            "train_required", "checkpoint_path", "result_path", "evaluation_required", "status", "priority",
            "gpu", "start_time", "end_time", "runtime", "error_message", "script_path", "attempts",
            "estimated_runtime_seconds",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"unknown job fields: {sorted(unknown)}")
        fields["updated_at"] = utc_now()
        assignments = ", ".join(f"{key}=?" for key in fields)
        with self.connection:
            self.connection.execute(
                f"UPDATE jobs SET {assignments} WHERE model=? AND dataset=? AND seed=?",
                (*fields.values(), model, dataset, seed),
            )

    def export(self, csv_path: str | Path, json_path: str | Path) -> None:
        rows = self.rows()
        csv_path, json_path = Path(csv_path), Path(json_path)
        for path in (csv_path, json_path):
            path.parent.mkdir(parents=True, exist_ok=True)
        fields = list(rows[0]) if rows else ["model", "dataset", "seed", "status"]
        csv_tmp = csv_path.with_name(f".{csv_path.name}.tmp")
        with csv_tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            writer.writerows(rows)
        csv_tmp.replace(csv_path)
        payload = {"updated_at": utc_now(), "jobs": rows}
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=json_path.parent, prefix=f".{json_path.name}.", delete=False
        ) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        temporary.replace(json_path)


__all__ = ["JobState"]
