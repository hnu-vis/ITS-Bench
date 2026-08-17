"""Resumable one-process-per-GPU temporal benchmark launcher."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from benchmark.inventory import ROOT, generate, scan_supported_combinations
from benchmark.policy import EXCLUDED_REGULAR_DERIVED_DATASETS
from benchmark.state import JobState
from benchmark.temporal_risk import complete_metric_result
from utils.tools import ensure_dir, utc_now


@dataclass
class RunningJob:
    row: dict[str, Any]
    gpu: str
    process: subprocess.Popen
    output: IO[str]
    output_path: Path
    started_monotonic: float


def _csv_values(value: str | None, cast=str) -> set[Any] | None:
    if value is None:
        return None
    return {cast(part.strip()) for part in value.split(",") if part.strip()}


def _result_complete(path: str | Path) -> bool:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return complete_metric_result(payload)


def _command(row: dict[str, Any], gpu: str, root: Path, run_root: Path) -> tuple[list[str], str, Path]:
    combinations = {
        (str(item["model"]), str(item["data"])): item for item in scan_supported_combinations(root)
    }
    source = combinations[(row["model"], row["dataset"])]
    excluded = {
        "script_path", "gpu", "is_training", "train_epochs", "patience", "loss", "seed", "model_id",
        "checkpoints", "results", "logs", "resume", "benchmark_eval", "benchmark_result_path",
    }
    setting_id = f"benchmark_{row['model']}_{row['dataset']}_seed{row['seed']}".replace("/", "_")
    command = [sys.executable, str(root / "run.py")]
    for key, value in source.items():
        if key in excluded:
            continue
        flag = f"--{key}"
        if value is True:
            command.append(flag)
        elif value not in {False, None, ""}:
            command.extend([flag, str(value)])
    command.extend(
        [
            "--is_training", "1" if row["train_required"] else "0",
            "--model_id", setting_id,
            "--train_epochs", "50",
            "--patience", "10",
            "--loss", "mse",
            "--seed", str(row["seed"]),
            "--gpu", "0",
            "--checkpoints", str(run_root / "checkpoints"),
            "--results", str(run_root / "legacy_results"),
            "--logs", str(run_root / "logs"),
            "--benchmark_eval",
            "--benchmark_result_path", row["result_path"],
            "--resume", "auto",
        ]
    )
    if not row["train_required"] and row.get("checkpoint_path"):
        command.extend(["--evaluation_checkpoint", str(row["checkpoint_path"])])
    setting = "_".join(
        [setting_id, row["model"], row["dataset"], f"sl{source['seq_len']}", f"pl{source['pred_len']}", str(source.get("collate_mode", "standard"))]
    )
    checkpoint = run_root / "checkpoints" / setting / "checkpoint.pth"
    return command, setting, checkpoint


def _format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "unknown"
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {secs:02d}s"


def _last_epoch(path: Path) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(max(0, path.stat().st_size - 8192))
            tail = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return "running"
    matches = re.findall(r"(?:Train\s+|Epoch\s+)(\d+)(?:/50|:)", tail)
    if matches:
        return f"epoch {matches[-1]}/50"
    if "Temporal benchmark evaluation" in tail or "benchmark" in tail.lower():
        return "evaluating"
    return "running"


def render_status(rows: list[dict[str, Any]], running: list[RunningJob], elapsed: float, gpus: list[str]) -> str:
    counts = {status: sum(row["status"] == status for row in rows) for status in ("completed", "running", "pending", "failed", "excluded")}
    total = len(rows) - counts["excluded"]
    completed = counts["completed"]
    percentage = 100.0 * completed / max(total, 1)
    width = 32
    filled = int(width * completed / max(total, 1))
    completed_runtimes = [float(row["runtime"]) for row in rows if row["status"] == "completed" and row["runtime"]]
    eta = None
    if completed_runtimes and completed < total:
        eta = sum(completed_runtimes) / len(completed_runtimes) * (total - completed) / max(len(gpus), 1)
    lines = [
        f"[{('█' * filled).ljust(width, '-')}] {percentage:5.1f}%",
        f"Active total {total} | Completed {completed} | Running {counts['running']} | Pending {counts['pending']} | Failed {counts['failed']} | Excluded {counts['excluded']}",
        f"Elapsed {_format_duration(elapsed)} | ETA {_format_duration(eta)}",
    ]
    by_gpu: dict[str, list[RunningJob]] = {gpu: [] for gpu in gpus}
    for job in running:
        by_gpu.setdefault(job.gpu, []).append(job)
    for gpu in gpus:
        jobs = by_gpu.get(gpu, [])
        if not jobs:
            lines.append(f"GPU {gpu} | idle")
        for job in jobs:
            row = job.row
            lines.append(
                f"GPU {gpu} | {row['model']:<12} | {row['dataset']:<28} | seed {row['seed']} | {_last_epoch(job.output_path)}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the resumable temporal-risk benchmark")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--max-jobs-per-gpu", type=int, default=1)
    parser.add_argument("--models")
    parser.add_argument("--datasets")
    parser.add_argument("--seeds")
    parser.add_argument("--priority-mode", choices=["priority", "fifo"], default="priority")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-root", type=Path, default=Path("benchmark_runs"))
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    if args.max_jobs_per_gpu <= 0 or args.max_retries < 0:
        parser.error("job limits and retries must be non-negative, with at least one job per GPU")

    root = args.root.resolve()
    run_root = (root / args.run_root).resolve() if not args.run_root.is_absolute() else args.run_root
    results_root = (root / args.results_root).resolve() if not args.results_root.is_absolute() else args.results_root
    ensure_dir(run_root / "launcher_logs")
    if not (root / "experiment_matrix.csv").exists():
        generate(root)
    state = JobState(run_root / "benchmark_state.sqlite")
    state.initialize(root / "experiment_matrix.csv", results_root)
    state.exclude_datasets(
        EXCLUDED_REGULAR_DERIVED_DATASETS,
        "excluded by benchmark policy: regular dataset made artificially irregular",
    )

    models = _csv_values(args.models)
    datasets = _csv_values(args.datasets)
    seeds = _csv_values(args.seeds, int)
    where, parameters = [], []
    for column, selected in (("model", models), ("dataset", datasets), ("seed", seeds)):
        if selected:
            placeholders = ",".join("?" for _ in selected)
            where.append(f"{column} IN ({placeholders})")
            parameters.extend(sorted(selected))
    selection = " AND ".join(where)

    # Validate completed files and make default retry semantics persistent.
    for row in state.rows(selection, parameters):
        key = (row["model"], row["dataset"], int(row["seed"]))
        if row["status"] == "completed" and not _result_complete(row["result_path"]):
            state.update(*key, status="pending", error_message="completed result failed integrity check")
        elif row["status"] == "failed" and (args.retry_failed or row["attempts"] <= args.max_retries):
            state.update(
                *key,
                status="pending",
                error_message="",
                attempts=0 if args.retry_failed else row["attempts"],
            )

    all_rows = state.rows(selection, parameters)
    gpus = [part.strip() for part in args.gpus.split(",") if part.strip()]
    if not gpus:
        parser.error("--gpus must contain at least one GPU id")
    if args.dry_run:
        print(render_status(all_rows, [], 0.0, gpus))
        for row in all_rows[:50]:
            print(f"P{row['priority']} {row['model']} {row['dataset']} seed={row['seed']} status={row['status']}")
        state.export(root / "experiment_status.csv", root / "experiment_status.json")
        state.close()
        return 0

    lock_path = run_root / "launcher.lock"
    lock_handle = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        state.close()
        lock_handle.close()
        raise SystemExit(f"another benchmark launcher holds {lock_path}")
    # With the exclusive launcher lock held, any running rows necessarily came
    # from an exited launcher and are safe to requeue on every restart.
    state.reset_stale_running()

    running: list[RunningJob] = []
    launcher_start = time.monotonic()
    interrupted = False
    try:
        while True:
            for job in list(running):
                return_code = job.process.poll()
                if return_code is None:
                    continue
                job.output.close()
                running.remove(job)
                row = job.row
                key = (row["model"], row["dataset"], int(row["seed"]))
                runtime = time.monotonic() - job.started_monotonic
                if return_code == 0 and _result_complete(row["result_path"]):
                    state.update(*key, status="completed", gpu="", end_time=utc_now(), runtime=runtime, error_message="")
                else:
                    message = f"process exit code {return_code}; log={job.output_path}"
                    current = state.rows("model=? AND dataset=? AND seed=?", key)[0]
                    next_status = "pending" if current["attempts"] <= args.max_retries else "failed"
                    state.update(*key, status=next_status, gpu="", end_time=utc_now(), runtime=runtime, error_message=message)

            capacity = {gpu: args.max_jobs_per_gpu - sum(job.gpu == gpu for job in running) for gpu in gpus}
            candidates = [row for row in state.rows(selection, parameters) if row["status"] == "pending"]
            if args.priority_mode == "fifo":
                candidates.sort(key=lambda row: (row["dataset"], row["model"], row["seed"]))
            for gpu in gpus:
                while capacity[gpu] > 0 and candidates:
                    row = candidates.pop(0)
                    command, _, checkpoint = _command(row, gpu, root, run_root)
                    log_path = run_root / "launcher_logs" / row["dataset"] / row["model"] / f"seed_{row['seed']}.log"
                    ensure_dir(log_path.parent)
                    output = log_path.open("a", encoding="utf-8")
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = gpu
                    process = subprocess.Popen(command, cwd=root, env=env, stdout=output, stderr=subprocess.STDOUT, text=True)
                    attempts = int(row["attempts"]) + 1
                    state.update(
                        row["model"], row["dataset"], int(row["seed"]), status="running", gpu=gpu,
                        start_time=utc_now(), end_time="", error_message="", attempts=attempts,
                        checkpoint_path=str(checkpoint),
                    )
                    row.update({"status": "running", "gpu": gpu, "attempts": attempts, "checkpoint_path": str(checkpoint)})
                    running.append(RunningJob(row, gpu, process, output, log_path, time.monotonic()))
                    capacity[gpu] -= 1

            rows = state.rows(selection, parameters)
            state.export(root / "experiment_status.csv", root / "experiment_status.json")
            print("\033[2J\033[H" + render_status(rows, running, time.monotonic() - launcher_start, gpus), flush=True)
            if not running and not any(row["status"] == "pending" for row in rows):
                break
            time.sleep(2)
    except KeyboardInterrupt:
        interrupted = True
        for job in running:
            job.process.send_signal(signal.SIGINT)
        deadline = time.monotonic() + 10
        for job in running:
            try:
                job.process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                job.process.terminate()
            job.output.close()
            row = job.row
            state.update(
                row["model"], row["dataset"], int(row["seed"]), status="pending", gpu="",
                error_message="launcher interrupted; safe to resume with --resume",
            )
    finally:
        state.export(root / "experiment_status.csv", root / "experiment_status.json")
        state.close()
        fcntl.flock(lock_handle, fcntl.LOCK_UN)
        lock_handle.close()
    return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
