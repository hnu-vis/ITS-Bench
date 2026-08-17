import pdb
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from layers.GraFITi import grafiti_layers, grafiti_utils


class Batch(NamedTuple):
    r"""A single sample of the data."""

    x_time: Tensor  # B×(N+K):   the input timestamps.
    x_vals: Tensor  # B×(N+K)×D: the input values.
    x_mask: Tensor  # B×(N+K)×D: the input mask.

    y_vals: Tensor  # B×(N+K)×D: the target values.
    y_mask: Tensor  # B×(N+K)×D: teh target mask.


class Inputs(NamedTuple):
    r"""A single sample of the data."""

    t: Tensor
    x: Tensor
    t_target: Tensor


class Sample(NamedTuple):
    r"""A single sample of the data."""

    key: int
    inputs: Inputs
    targets: Tensor


def tsdm_collate(batch: list[Sample]) -> Batch:
    r"""Collate tensors into batch.

    Transform the data slightly: t, x, t_target → T, X where X[t_target:] = NAN
    """
    x_vals: list[Tensor] = []
    y_vals: list[Tensor] = []
    x_time: list[Tensor] = []
    x_mask: list[Tensor] = []
    y_mask: list[Tensor] = []

    context_x: list[Tensor] = []
    context_vals: list[Tensor] = []
    context_mask: list[Tensor] = []
    target_vals: list[Tensor] = []
    target_mask: list[Tensor] = []

    for sample in batch:
        t, x, t_target = sample.inputs
        y = sample.targets

        # get whole time interval
        sorted_idx = torch.argsort(t)

        # create a mask for looking up the target values
        mask_y = y.isfinite()
        mask_x = x.isfinite()

        # nan to zeros
        x = torch.nan_to_num(x)
        y = torch.nan_to_num(y)

        x_vals.append(x[sorted_idx])
        x_time.append(t[sorted_idx])
        x_mask.append(mask_x[sorted_idx])

        y_vals.append(y)
        y_mask.append(mask_y)
        context_x.append(torch.cat([t, t_target], dim=0))

        x_vals_temp = torch.zeros_like(x)
        y_vals_temp = torch.zeros_like(y)
        context_vals.append(torch.cat([x, y_vals_temp], dim=0))
        context_mask.append(torch.cat([mask_x, y_vals_temp], dim=0))
        # context_y = torch.cat([context_vals, context_mask], dim=2)

        target_vals.append(torch.cat([x_vals_temp, y], dim=0))
        target_mask.append(torch.cat([x_vals_temp, mask_y], dim=0))
        # target_y = torch.cat([target_vals, target_mask], dim=2)

    return Batch(
        x_time=pad_sequence(context_x, batch_first=True),
        x_vals=pad_sequence(context_vals, batch_first=True, padding_value=0),
        x_mask=pad_sequence(context_mask, batch_first=True),
        y_vals=pad_sequence(target_vals, batch_first=True, padding_value=0),
        y_mask=pad_sequence(target_mask, batch_first=True),
    )


class GraFITi(nn.Module):

    def __init__(
        self, args
    ):
        super().__init__()
        self.dim = args.enc_in  # input dimensions
        self.attn_head = args.n_heads  # no. of attention heads
        self.latent_dim = args.d_model  # latend dimension
        self.n_layers = args.n_layers  # number of grafiti layers
        # self.device = device  # cpu or gpu
        self.grafiti_ = grafiti_layers.grafiti_(
            self.dim, self.latent_dim, self.n_layers, self.attn_head
        )  # applying grafiti

    # def forward(self, x_time, x_vals, x_mask, y_mask):
    #     yhat = self.grafiti_(x_time, x_vals, x_mask, y_mask)
    #     return yhat
    
    def forward(self, x: torch.Tensor, x_mark: torch.Tensor, x_mask: torch.Tensor, y: torch.Tensor, y_mark: torch.Tensor, y_mask: torch.Tensor, **kwargs) -> dict:
        
        x_y_mark = torch.cat([x_mark, y_mark], dim=1)  # (B, L_in+L_pred, F_mark)
        if x_y_mark.ndim == 3:
            if x_y_mark.shape[-1] != 1:
                raise ValueError("GraFITi expects scalar time marks with shape (B, L) or (B, L, 1).")
            x_y_mark = x_y_mark.squeeze(-1)  # (B, L_in+L_pred)

        x_padding = torch.zeros_like(y)  # (B, L_pred, F)
        y_padding = torch.zeros_like(x)  # (B, L_in, F)
        x_new = torch.cat([x, x_padding], dim=1)  # (B, L_in+L_pred, F)

        x_new_mask = torch.cat([x_mask, x_padding], dim=1)  # (B, L_in+L_pred, F)
        y_new_mask = torch.cat([y_padding, y_mask], dim=1)  # (B, L_in+L_pred, F)

        yhat = self.grafiti_(x_y_mark, x_new, x_new_mask, y_new_mask)  # (B, L_in+L_pred, F)
        pred = yhat[:, x.shape[1]:, :]  # (B, L_pred, F)

        return {
                  "pred": pred,
                  "true": y,
                  "mask": y_mask if y_mask is not None else None
                }

    def forecasting_with_targets(self, batch_dict):
        x_time, x_vals, x_mask, y_time, y_vals, y_mask = (
            grafiti_utils.transform_data_for_grafiti(batch_dict, device=self.device)
        )
        yhat = self.forward(
            x_time=x_time,
            x_vals=x_vals,
            x_mask=x_mask,
            y_mask=y_mask,
        )
        return yhat, y_vals, y_mask