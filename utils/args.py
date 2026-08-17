"""Command line arguments for ITSF benchmark runs."""

from __future__ import annotations

import argparse
from typing import Any

from utils.config import load_dataset_config


STATIC_DATASET_KEYS = {"root_path", "data_path", "data_format", "n_variables"}
STATIC_DATASET_DEFAULTS: dict[str, Any] = {
    "root_path": None,
    "data_path": None,
    "data_format": "sparse",
    "n_variables": None,
}


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ITSF benchmark runner")

    parser.add_argument("--task_name", type=str, default="long_term_forecast", choices=["long_term_forecast", "imputation"])
    parser.add_argument("--is_training", type=int, default=1)
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--model_id", type=str, default="debug")

    parser.add_argument("--data", type=str, default="GDELT")
    parser.add_argument("--dataset_config_dir", type=str, default=None)
    parser.add_argument("--root_path", type=str, default=argparse.SUPPRESS)
    parser.add_argument("--data_path", type=str, default=argparse.SUPPRESS)
    parser.add_argument("--data_format", type=str, default=argparse.SUPPRESS, choices=["sparse", "wide"])
    parser.add_argument("--seq_len", type=int, default=3000)
    parser.add_argument("--pred_len", type=int, default=300)
    parser.add_argument("--train_ratio", type=float, default=0.6)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--drop_empty_y", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--collate_mode", type=str, default="standard", choices=["standard", "patch", "fractal"])
    parser.add_argument("--patch_len", type=int, default=None)
    parser.add_argument("--patch_stride", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--patch_len_list", type=str, default=None)
    parser.add_argument("--missing_rate", type=float, default=0.0)

    parser.add_argument("--enc_in", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--c_out", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--e_layers", type=int, default=1)
    parser.add_argument("--n_layers", type=int, default=1)
    parser.add_argument("--n_heads", type=int, default=1)
    parser.add_argument("--te_dim", type=int, default=10)
    parser.add_argument("--n_pathches", type=int, default=2)
    parser.add_argument("--node_dim", type=int, default=10)
    parser.add_argument("--tf_layer", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--hop", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--outlayer", type=str, default=argparse.SUPPRESS)
    parser.add_argument("--warp_num", type=str, default=argparse.SUPPRESS)
    parser.add_argument("--d_inner_hid", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--d_k", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--d_v", type=int, default=argparse.SUPPRESS)
    parser.add_argument('--full_attn', action='store_true')
    parser.add_argument('--hourly', action='store_true')
    parser.add_argument('--k_neighbors', type=int, default=argparse.SUPPRESS)
    parser.add_argument('--channel_dim', type=int, default=argparse.SUPPRESS)
    parser.add_argument('--mlp_ratio', type=float, default=argparse.SUPPRESS)
    parser.add_argument('--channel_dist_weight', type=float, default=argparse.SUPPRESS)
    parser.add_argument('--gaussion_kernels', type=int, default=argparse.SUPPRESS)
    parser.add_argument('--preconvdim', type=int, default=argparse.SUPPRESS)
    parser.add_argument('--temporal_decay', type=float, default=argparse.SUPPRESS)
    parser.add_argument('--residual_weight', type=float, default=argparse.SUPPRESS)
    parser.add_argument("--enc_var_activation", type=str, default=argparse.SUPPRESS)
    parser.add_argument("--dec_var_activation", type=str, default=argparse.SUPPRESS)
    parser.add_argument("--trans_var_activation", type=str, default=argparse.SUPPRESS)
    parser.add_argument("--trans_covar", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--cru_num_basis", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--cru_bandwidth", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--dropout", type=float, default=0.0)

    # mTAN options. Most dimensions reuse d_model, n_heads, and latents when omitted.
    parser.add_argument("--latents", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--k_iwae", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--mtan_std", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--mtan_num_ref_points", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--mtan_eval_samples", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--mtan_learn_emb", action="store_true")
    parser.add_argument("--mtan_norm", action="store_true")
    parser.add_argument("--mtan_kl_warmup", action="store_true")

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--drop_last", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--pin_memory", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--features", type=str, default="M", choices=["S", "M", "MS"])

    parser.add_argument("--train_epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="none",
        choices=[
            "none",
            "ExponentialDecayLR",
            "ManualMilestonesLR",
            "DelayedStepDecayLR",
            "CosineAnnealingLR",
            "MultiStepLR",
            "StepLR",
        ],
    )
    parser.add_argument("--lr_scheduler_gamma", type=float, default=0.1)
    parser.add_argument("--lr_scheduler_step_size", type=int, default=1)
    parser.add_argument("--loss", type=str, default="mse", choices=["mse", "mae", "model"])
    parser.add_argument("--grad_clip", type=float, default=0.0)

    parser.add_argument("--use_gpu", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--use_amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=2024)

    parser.add_argument("--checkpoints", type=str, default="./checkpoints")
    parser.add_argument("--results", type=str, default="./results")
    parser.add_argument("--logs", type=str, default="./logs")
    parser.add_argument("--resume", type=str, default=None)

    # Evaluation-distribution benchmark. These options do not alter the legacy
    # evaluator unless --benchmark_eval is supplied.
    parser.add_argument("--benchmark_eval", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--kde_bandwidth", type=str, default="silverman")
    parser.add_argument("--density_epsilon", type=float, default=1e-8)
    parser.add_argument("--density_grid_size", type=int, default=512)
    parser.add_argument("--weight_clip", choices=["none", "value", "quantile"], default="none")
    parser.add_argument("--weight_clip_value", type=float, default=None)
    parser.add_argument("--weight_clip_quantile", type=float, default=None)
    parser.add_argument("--benchmark_result_path", type=str, default=None)
    parser.add_argument("--evaluation_checkpoint", type=str, default=None)

    args = parser.parse_args()
    _apply_static_dataset_config(args)
    _apply_model_shape_defaults(args)
    if args.eval_batch_size is None:
        args.eval_batch_size = args.batch_size
    return args


def parse_kde_bandwidth(value: str | float) -> str | float:
    if isinstance(value, (float, int)):
        if float(value) <= 0:
            raise ValueError("fixed KDE bandwidth must be positive")
        return float(value)
    lowered = value.lower()
    if lowered in {"silverman", "scott"}:
        return lowered
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError("--kde_bandwidth must be silverman, scott, or a positive float") from exc
    if parsed <= 0:
        raise ValueError("fixed KDE bandwidth must be positive")
    return parsed


def _apply_static_dataset_config(args: argparse.Namespace) -> None:
    provided = vars(args)
    dataset_config = load_dataset_config(args.data, getattr(args, "dataset_config_dir", None))
    dynamic_keys = sorted(set(dataset_config) - STATIC_DATASET_KEYS)
    if dynamic_keys:
        raise ValueError(
            "Dataset config should only contain static dataset keys "
            f"{sorted(STATIC_DATASET_KEYS)}; dynamic keys are CLI args: {dynamic_keys}."
        )

    for key, fallback in STATIC_DATASET_DEFAULTS.items():
        if key not in provided:
            setattr(args, key, dataset_config.get(key, fallback))
    setattr(args, "dataset_config", dataset_config)


def _apply_model_shape_defaults(args: argparse.Namespace) -> None:
    n_variables = getattr(args, "n_variables", None)
    if not hasattr(args, "enc_in"):
        if n_variables is None:
            raise ValueError("Please set --enc_in or add n_variables to the dataset config.")
        args.enc_in = int(n_variables)
    if not hasattr(args, "c_out"):
        args.c_out = int(args.enc_in)
