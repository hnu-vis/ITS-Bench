"""Training loop for irregular time-series forecasting."""

from __future__ import annotations

import inspect
import json
import platform
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LRScheduler, MultiStepLR, StepLR

from data_provider.data_factory import data_provider, prepare_data_args
from exp.exp_basic import ExpBasic
from utils.losses import LossFn, get_loss, is_model_loss
from utils.args import parse_kde_bandwidth
from utils.tools import EarlyStopping, ExperimentLogger, count_parameters, ensure_dir, save_json, utc_now


def _atomic_torch_save(payload: Any, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


class ExpLongTermForecasting(ExpBasic):
    def __init__(self, args: Any) -> None:
        prepare_data_args(args)
        super().__init__(args)

    def _get_data(self, flag: str) -> tuple[Any, torch.utils.data.DataLoader]:
        return data_provider(self.args, flag)

    def _select_optimizer(self) -> torch.optim.Optimizer:
        return Adam(
            self.model.parameters(),
            lr=float(getattr(self.args, "learning_rate", 1e-3)),
            weight_decay=float(getattr(self.args, "weight_decay", 0.0)),
        )

    def _select_lr_scheduler(self, optimizer: torch.optim.Optimizer) -> LRScheduler | None:
        scheduler_name = str(getattr(self.args, "lr_scheduler", "none"))
        train_epochs = int(getattr(self.args, "train_epochs", 10))
        gamma = float(getattr(self.args, "lr_scheduler_gamma", 0.1))

        if scheduler_name == "none":
            return None
        if scheduler_name == "ExponentialDecayLR":
            return LambdaLR(optimizer, lr_lambda=lambda epoch: 0.5 ** epoch)
        if scheduler_name == "ManualMilestonesLR":
            milestones = {1: 5e-5, 3: 1e-5, 5: 5e-6, 7: 1e-6, 9: 5e-7, 14: 1e-7, 19: 5e-8}
            base_lr = float(getattr(self.args, "learning_rate", 1e-3))

            def manual_milestone_factor(epoch: int) -> float:
                active_epochs = [milestone for milestone in milestones if milestone <= epoch]
                if not active_epochs:
                    return 1.0
                return milestones[max(active_epochs)] / base_lr

            return LambdaLR(optimizer, lr_lambda=manual_milestone_factor)
        if scheduler_name == "DelayedStepDecayLR":
            return LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0 if epoch < 2 else (0.8 ** (epoch - 2)))
        if scheduler_name == "CosineAnnealingLR":
            return CosineAnnealingLR(optimizer, T_max=train_epochs, eta_min=0.0)
        if scheduler_name == "MultiStepLR":
            milestones = sorted({max(1, int(0.75 * train_epochs)), max(1, int(0.9 * train_epochs))})
            return MultiStepLR(optimizer, milestones=milestones, gamma=gamma)
        if scheduler_name == "StepLR":
            step_size = int(getattr(self.args, "lr_scheduler_step_size", 1))
            if step_size <= 0:
                raise ValueError("--lr_scheduler_step_size must be positive for StepLR")
            return StepLR(optimizer, step_size=step_size, gamma=gamma)
        raise ValueError(f"Unknown lr_scheduler: {scheduler_name}")

    def _move_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        return {key: value.to(self.device) if torch.is_tensor(value) else value for key, value in batch.items()}

    def _model_forward_kwargs(self, model_inputs: dict[str, Any]) -> dict[str, Any]:
        signature = inspect.signature(self.model.forward)
        parameters = signature.parameters
        accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values())
        if accepts_kwargs:
            return model_inputs
        return {key: value for key, value in model_inputs.items() if key in parameters}

    def _call_model(self, model_inputs: dict[str, Any]) -> Any:
        return self.model(**self._model_forward_kwargs(model_inputs))

    def _forward(self, batch: dict[str, Tensor], exp_stage: str, current_epoch: int = 0) -> dict[str, Tensor]:
        model_inputs = {
            "batch": batch,
            "x": batch["x"],
            "x_mark": batch["x_mark"],
            "x_mask": batch["x_mask"],
            "y": batch["y"],
            "y_mark": batch["y_mark"],
            "y_mask": batch["y_mask"],
            "exp_stage": exp_stage,
            "current_epoch": current_epoch,
        }
        output = self._call_model(model_inputs)

        if not isinstance(output, dict):
            raise RuntimeError("Model forward must return a dict containing 'pred', 'true', and 'mask'.")
        missing_keys = {"pred", "true", "mask"} - set(output)
        if missing_keys:
            missing = ", ".join(sorted(missing_keys))
            raise RuntimeError(f"Model forward output is missing required keys: {missing}.")
        return output

    def _select_criterion(self) -> LossFn | None:
        loss_name = getattr(self.args, "loss", "mse")
        if is_model_loss(loss_name):
            return None
        return get_loss(loss_name)

    def _progress(self, iterable: Any, desc: str) -> Any:
        if tqdm is None:
            return iterable
        return tqdm(iterable, desc=desc, leave=False)

    def _compute_loss(self, outputs: dict[str, Tensor], criterion: LossFn | None) -> Tensor:
        loss_name = getattr(self.args, "loss", "mse")
        if is_model_loss(loss_name):
            if "loss" not in outputs:
                raise RuntimeError("--loss model requires model forward output to contain a 'loss' tensor.")
            loss = outputs["loss"]
            if not torch.is_tensor(loss):
                raise RuntimeError("Model-defined outputs['loss'] must be a torch.Tensor.")
            return loss
        if criterion is None:
            raise RuntimeError(f"No criterion is available for loss: {loss_name}")
        return criterion(outputs["pred"], outputs["true"], outputs["mask"])

    def train(self, setting: str) -> torch.nn.Module:
        train_data, train_loader = self._get_data("train")
        _, vali_loader = self._get_data("val")
        checkpoint_dir = ensure_dir(Path(getattr(self.args, "checkpoints", "./checkpoints")) / setting)
        checkpoint_path = checkpoint_dir / "checkpoint.pth"
        latest_path = checkpoint_dir / "latest.pth"
        log_dir = ensure_dir(Path(getattr(self.args, "logs", "./logs")) / setting)
        resume_arg = getattr(self.args, "resume", None)
        resume_path = latest_path if resume_arg in {"auto", "latest", "1", "true"} else (
            Path(resume_arg) if resume_arg else None
        )
        will_resume = resume_path is not None and resume_path.exists()
        logger = ExperimentLogger(log_dir, reset=not will_resume)
        history: list[dict[str, float | int]] = []

        optimizer = self._select_optimizer()
        scheduler = self._select_lr_scheduler(optimizer)
        criterion = self._select_criterion()
        early_stopping = EarlyStopping(patience=int(getattr(self.args, "patience", 3)))
        amp_enabled = bool(getattr(self.args, "use_amp", False)) and self.device.type == "cuda"
        scaler = torch.amp.GradScaler(self.device.type, enabled=amp_enabled)
        start_epoch = 0

        if will_resume:
            state = torch.load(resume_path, map_location=self.device, weights_only=False)
            required = {"model_state_dict", "optimizer_state_dict", "epoch"}
            if not isinstance(state, dict) or not required.issubset(state):
                raise RuntimeError(f"Resume checkpoint is incomplete: {resume_path}")
            self.model.load_state_dict(state["model_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            if scheduler is not None and state.get("scheduler_state_dict") is not None:
                scheduler.load_state_dict(state["scheduler_state_dict"])
            if state.get("scaler_state_dict"):
                scaler.load_state_dict(state["scaler_state_dict"])
            start_epoch = int(state["epoch"])
            history = list(state.get("history", []))
            early_stopping.best_score = state.get("best_score")
            early_stopping.counter = int(state.get("early_stopping_counter", 0))
            early_stopping.early_stop = bool(state.get("early_stop", False))
            if state.get("python_rng_state") is not None:
                random.setstate(state["python_rng_state"])
            if state.get("numpy_rng_state") is not None:
                np.random.set_state(state["numpy_rng_state"])
            if state.get("torch_rng_state") is not None:
                torch.set_rng_state(state["torch_rng_state"].cpu())
            if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
                torch.cuda.set_rng_state_all(state["cuda_rng_state"])
            if state.get("dataloader_generator_state") is not None and train_loader.generator is not None:
                train_loader.generator.set_state(state["dataloader_generator_state"].cpu())
            logger.log(f"Resumed training from {resume_path} after epoch {start_epoch}")

        save_json(vars(self.args), checkpoint_dir / "args.json")
        logger.save_json(vars(self.args), "args.json")
        logger.log(f"Setting: {setting}")
        logger.log(f"Device: {self.device}")
        logger.log(f"Train samples: {len(train_data)}")
        logger.log(f"seq_len_max_irr={self.args.seq_len_max_irr}, pred_len_max_irr={self.args.pred_len_max_irr}")
        logger.log(f"Trainable parameters: {count_parameters(self.model)}")
        logger.log(f"LR scheduler: {getattr(self.args, 'lr_scheduler', 'none')}")

        train_epochs = int(getattr(self.args, "train_epochs", 10))
        if early_stopping.early_stop:
            logger.log("Resume checkpoint had already reached early stopping; skipping training")
            start_epoch = train_epochs
        for epoch in range(start_epoch, train_epochs):
            start_time = time.time()
            self.model.train()
            self._current_epoch = epoch + 1
            train_losses: list[float] = []

            train_desc = f"Train {epoch + 1}/{train_epochs}"
            for batch in self._progress(train_loader, train_desc):
                batch = self._move_batch(batch)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(self.device.type, enabled=scaler.is_enabled()):
                    outputs = self._forward(batch, exp_stage="train", current_epoch=epoch + 1)
                    loss = self._compute_loss(outputs, criterion)
                scaler.scale(loss).backward()
                grad_clip = float(getattr(self.args, "grad_clip", 0.0))
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                train_losses.append(loss.item())

            vali_loss = self.vali(vali_loader, criterion)
            train_loss = sum(train_losses) / max(1, len(train_losses))
            elapsed = time.time() - start_time
            current_lr = optimizer.param_groups[0]["lr"]
            epoch_record = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": vali_loss,
                "lr": current_lr,
                "time": elapsed,
            }
            history.append(epoch_record)
            logger.log(
                f"Epoch {epoch + 1}: train_loss={train_loss:.6f}, "
                f"val_loss={vali_loss:.6f}, lr={current_lr:.6e}, time={elapsed:.2f}s"
            )
            logger.save_json({"history": history}, "train_history.json")

            if early_stopping.step(vali_loss):
                _atomic_torch_save(self.model.state_dict(), checkpoint_path)
                logger.log(f"Saved checkpoint: {checkpoint_path}")
            if scheduler is not None:
                scheduler.step()

            latest_state = {
                "format_version": 1,
                "epoch": epoch + 1,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_score": early_stopping.best_score,
                "best_validation_metric": None if early_stopping.best_score is None else -early_stopping.best_score,
                "early_stopping_counter": early_stopping.counter,
                "early_stop": early_stopping.early_stop,
                "seed": int(getattr(self.args, "seed", 2024)),
                "config": vars(self.args),
                "history": history,
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "dataloader_generator_state": (
                    train_loader.generator.get_state() if train_loader.generator is not None else None
                ),
            }
            _atomic_torch_save(latest_state, latest_path)
            if early_stopping.early_stop:
                logger.log("Early stopping")
                break

        if checkpoint_path.exists():
            self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
            logger.log(f"Loaded best checkpoint: {checkpoint_path}")
        return self.model

    def _load_best_checkpoint(self, setting: str) -> Path:
        explicit = getattr(self.args, "evaluation_checkpoint", None)
        checkpoint_path = (
            Path(explicit)
            if explicit
            else Path(getattr(self.args, "checkpoints", "./checkpoints")) / setting / "checkpoint.pth"
        )
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Best checkpoint does not exist: {checkpoint_path}")
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device, weights_only=True))
        return checkpoint_path

    @torch.no_grad()
    def vali(self, vali_loader: torch.utils.data.DataLoader, criterion: LossFn | None) -> float:
        self.model.eval()
        losses: list[float] = []
        for batch in self._progress(vali_loader, "Val"):
            batch = self._move_batch(batch)
            outputs = self._forward(batch, exp_stage="val", current_epoch=int(getattr(self, "_current_epoch", 0)))
            losses.append(self._compute_loss(outputs, criterion).item())
        self.model.train()
        return sum(losses) / max(1, len(losses))

    @torch.no_grad()
    def test(self, setting: str, test: int = 0) -> dict[str, float]:
        _, test_loader = self._get_data("test")
        checkpoint_path = Path(getattr(self.args, "checkpoints", "./checkpoints")) / setting / "checkpoint.pth"
        if test and checkpoint_path.exists():
            self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))

        self.model.eval()
        total_abs = 0.0
        total_sq = 0.0
        total_count = 0.0
        for batch in self._progress(test_loader, "Test"):
            batch = self._move_batch(batch)
            outputs = self._forward(batch, exp_stage="test", current_epoch=0)
            mask = outputs["mask"]
            diff = (outputs["pred"] - outputs["true"]) * mask
            total_abs += diff.abs().sum().item()
            total_sq += diff.square().sum().item()
            total_count += mask.sum().item()

        denom = max(total_count, 1.0)
        metrics = {
            "mae": total_abs / denom,
            "mse": total_sq / denom,
            "rmse": (total_sq / denom) ** 0.5,
        }
        result_dir = ensure_dir(Path(getattr(self.args, "results", "./results")) / setting)
        log_dir = ensure_dir(Path(getattr(self.args, "logs", "./logs")) / setting)
        logger = ExperimentLogger(log_dir)
        save_json(metrics, result_dir / "metrics.json")
        logger.save_json(metrics, "metrics.json")
        logger.log(f"Test metrics: {metrics}")
        return metrics

    @torch.no_grad()
    def benchmark_test(self, setting: str, test: int = 0) -> dict[str, object]:
        """Independent sample-wise temporal-risk evaluator; legacy test stays intact."""

        from benchmark.temporal_density import normalize_forecast_times
        from benchmark.temporal_risk import (
            ForecastSample,
            TemporalRiskConfig,
            complete_metric_result,
            evaluate_temporal_risks,
        )

        result_path_arg = getattr(self.args, "benchmark_result_path", None)
        result_path = (
            Path(result_path_arg)
            if result_path_arg
            else Path(getattr(self.args, "results", "./results")) / setting / "benchmark_metrics.json"
        )
        if result_path.exists():
            try:
                existing = json.loads(result_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                existing = None
            if complete_metric_result(existing):
                return existing

        test_data, test_loader = self._get_data("test")
        checkpoint_path = None
        if test:
            checkpoint_path = self._load_best_checkpoint(setting)

        scale = float(getattr(test_data, "time_scale", 0.0) or (self.args.seq_len + self.args.pred_len))
        interval_start = float(self.args.seq_len) / scale
        is_observation_protocol = test_data.__class__.__name__ == "USHCNDebrouwer2019ObservationDataset"
        interval_end = 1.0 if is_observation_protocol else float(self.args.seq_len + self.args.pred_len) / scale
        forecast_interval = (interval_start, interval_end)

        self.model.eval()
        samples: list[ForecastSample] = []
        for batch in self._progress(test_loader, "Temporal benchmark evaluation"):
            batch = self._move_batch(batch)
            outputs = self._forward(batch, exp_stage="test", current_epoch=0)
            pred = outputs["pred"].detach().cpu().numpy()
            true = outputs["true"].detach().cpu().numpy()
            mask = outputs["mask"].detach().cpu().numpy().astype(bool)
            marks = batch["y_mark"].detach().cpu().numpy()
            if marks.ndim == 3:
                marks = marks[..., 0]
            if pred.shape[:2] != marks.shape:
                raise RuntimeError(
                    f"model output time shape {pred.shape[:2]} does not match y_mark shape {marks.shape}"
                )
            sample_ids = batch["sample_ID"].detach().cpu().numpy()
            for index in range(pred.shape[0]):
                row_valid = mask[index].any(axis=-1)
                normalized_marks = np.full(marks[index].shape, np.nan, dtype=np.float64)
                normalized_marks[row_valid] = normalize_forecast_times(
                    marks[index][row_valid], forecast_interval
                )
                samples.append(
                    ForecastSample(
                        normalized_marks,
                        pred[index],
                        true[index],
                        mask[index],
                        str(sample_ids[index]),
                    )
                )

        config = TemporalRiskConfig(
            bandwidth=parse_kde_bandwidth(getattr(self.args, "kde_bandwidth", "silverman")),
            density_epsilon=float(getattr(self.args, "density_epsilon", 1e-8)),
            density_grid_size=int(getattr(self.args, "density_grid_size", 512)),
            weight_clip=str(getattr(self.args, "weight_clip", "none")),
            weight_clip_value=getattr(self.args, "weight_clip_value", None),
            weight_clip_quantile=getattr(self.args, "weight_clip_quantile", None),
        )
        result = evaluate_temporal_risks(samples, config)
        result.pop("per_sample", None)
        try:
            git_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            git_commit = "unknown"
        result.update(
            {
                "dataset": str(self.args.data),
                "model": str(self.args.model),
                "seed": int(self.args.seed),
                "checkpoint_path": None if checkpoint_path is None else str(checkpoint_path.resolve()),
                "forecast_interval_before_mapping": list(forecast_interval),
                "time_normalization": "shared protocol future interval mapped to [0,1]",
                "full_config": vars(self.args),
                "reproducibility": {
                    "git_commit": git_commit,
                    "python_version": platform.python_version(),
                    "pytorch_version": torch.__version__,
                    "cuda_version": torch.version.cuda,
                    "gpu_name": (
                        torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "cpu"
                    ),
                    "timestamp_utc": utc_now(),
                },
            }
        )
        save_json(result, result_path)
        return result
