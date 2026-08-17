from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor

from layers.mTAN.models import dec_mtan_rnn, enc_mtan_rnn


class mTAN(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.input_dim = int(args.enc_in)
        self.latent_dim = int(getattr(args, "latents", getattr(args, "d_model", 128)))
        self.hidden_dim = int(getattr(args, "d_model", 128))
        self.embed_time = int(getattr(args, "te_dim", getattr(args, "d_model", 128)))
        self.num_heads = int(getattr(args, "n_heads", 1))
        self.num_ref_points = int(getattr(args, "mtan_num_ref_points", 128))
        self.k_iwae = int(getattr(args, "k_iwae", 1))
        self.std = float(getattr(args, "mtan_std", 0.01))
        self.norm = bool(getattr(args, "mtan_norm", False))
        self.learn_emb = bool(getattr(args, "mtan_learn_emb", False))
        self.kl_warmup = bool(getattr(args, "mtan_kl_warmup", False))

        if self.embed_time % self.num_heads != 0:
            raise ValueError("--te_dim must be divisible by --n_heads for mTAN.")

        use_gpu = bool(getattr(args, "use_gpu", True)) and torch.cuda.is_available()
        gpu = int(getattr(args, "gpu", 0))
        device = torch.device(f"cuda:{gpu}" if use_gpu else "cpu")
        query = torch.linspace(0, 1.0, self.num_ref_points)

        self.encoder = enc_mtan_rnn(
            self.input_dim,
            query,
            latent_dim=self.latent_dim,
            nhidden=self.hidden_dim,
            embed_time=self.embed_time,
            num_heads=self.num_heads,
            learn_emb=self.learn_emb,
            device=device,
        )
        self.decoder = dec_mtan_rnn(
            self.input_dim,
            query,
            latent_dim=self.latent_dim,
            nhidden=self.hidden_dim,
            embed_time=self.embed_time,
            num_heads=self.num_heads,
            learn_emb=self.learn_emb,
            device=device,
        )

    def _time_vector(self, time_mark: Tensor) -> Tensor:
        if time_mark.ndim == 3:
            if time_mark.shape[-1] != 1:
                raise ValueError("mTAN expects scalar time marks with shape (B, L) or (B, L, 1).")
            time_mark = time_mark.squeeze(-1)
        return time_mark.float()

    def _sample_latent(self, qz0_mean: Tensor, qz0_logvar: Tensor, num_samples: int) -> Tensor:
        epsilon = torch.randn(
            num_samples,
            qz0_mean.shape[0],
            qz0_mean.shape[1],
            qz0_mean.shape[2],
            device=qz0_mean.device,
            dtype=qz0_mean.dtype,
        )
        z0 = epsilon * torch.exp(0.5 * qz0_logvar).unsqueeze(0) + qz0_mean.unsqueeze(0)
        return z0.reshape(-1, qz0_mean.shape[1], qz0_mean.shape[2])

    def _decode(self, z0: Tensor, y_mark: Tensor, num_samples: int) -> Tensor:
        batch_size, pred_len = y_mark.shape
        repeated_y_mark = y_mark.unsqueeze(0).repeat(num_samples, 1, 1).reshape(-1, pred_len)
        pred = self.decoder(z0, repeated_y_mark)
        return pred.view(num_samples, batch_size, pred.shape[1], pred.shape[2])

    def _kl_coef(self, current_epoch: int) -> float:
        if not self.kl_warmup:
            return 1.0
        wait_until_kl_inc = 10
        if current_epoch < wait_until_kl_inc:
            return 0.0
        return 1.0 - 0.99 ** (current_epoch - wait_until_kl_inc)

    def _log_normal_pdf(self, x: Tensor, mean: Tensor, logvar: Tensor, mask: Tensor) -> Tensor:
        const = torch.log(torch.tensor(2.0 * math.pi, device=x.device, dtype=x.dtype))
        return -0.5 * (const + logvar + (x - mean).pow(2) / torch.exp(logvar)) * mask

    def _normal_kl(self, mu1: Tensor, lv1: Tensor, mu2: Tensor, lv2: Tensor) -> Tensor:
        v1 = torch.exp(lv1)
        v2 = torch.exp(lv2)
        lstd1 = lv1 / 2.0
        lstd2 = lv2 / 2.0
        return lstd2 - lstd1 + ((v1 + (mu1 - mu2).pow(2)) / (2.0 * v2)) - 0.5

    def _model_loss(
        self,
        y: Tensor,
        y_mask: Tensor,
        qz0_mean: Tensor,
        qz0_logvar: Tensor,
        pred_samples: Tensor,
        current_epoch: int = 0,
    ) -> Tensor:
        noise_std = torch.zeros_like(pred_samples) + self.std
        noise_logvar = 2.0 * torch.log(noise_std)
        logpx = self._log_normal_pdf(
            y.unsqueeze(0),
            pred_samples,
            noise_logvar,
            y_mask.unsqueeze(0),
        ).sum(dim=-1).sum(dim=-1)

        pz0_mean = torch.zeros_like(qz0_mean)
        pz0_logvar = torch.zeros_like(qz0_logvar)
        analytic_kl = self._normal_kl(qz0_mean, qz0_logvar, pz0_mean, pz0_logvar).sum(dim=-1).sum(dim=-1)

        if self.norm:
            denom = y_mask.sum(dim=-1).sum(dim=-1) + 1e-8
            logpx = logpx / denom.unsqueeze(0)
            analytic_kl = analytic_kl / denom

        kl_coef = self._kl_coef(current_epoch)
        return -(torch.logsumexp(logpx - kl_coef * analytic_kl.unsqueeze(0), dim=0).mean(0) - math.log(pred_samples.shape[0]))

    def forward(
        self,
        x: Tensor,
        x_mark: Tensor | None = None,
        x_mask: Tensor | None = None,
        y: Tensor | None = None,
        y_mark: Tensor | None = None,
        y_mask: Tensor | None = None,
        **kwargs,
    ) -> dict[str, Tensor]:
        if x_mark is None or y is None or y_mark is None:
            raise ValueError("mTAN requires x_mark, y, and y_mark from the benchmark batch.")

        x_mask = torch.ones_like(x) if x_mask is None else x_mask.float()
        y_mask = torch.ones_like(y) if y_mask is None else y_mask.float()
        x = torch.nan_to_num(x.float()) * x_mask
        y = torch.nan_to_num(y.float()) * y_mask
        x_mark = self._time_vector(x_mark)
        y_mark = self._time_vector(y_mark)

        out = self.encoder(torch.cat((x, x_mask), dim=-1), x_mark)
        qz0_mean = out[:, :, : self.latent_dim]
        qz0_logvar = out[:, :, self.latent_dim :]

        train_samples = max(1, self.k_iwae if self.training else int(getattr(self.args, "mtan_eval_samples", 1)))
        z0 = self._sample_latent(qz0_mean, qz0_logvar, train_samples)
        pred_samples = self._decode(z0, y_mark, train_samples)
        pred = pred_samples.mean(dim=0)

        outputs = {
            "pred": pred,
            "true": y,
            "mask": y_mask,
        }
        if getattr(self.args, "loss", "mse") == "model":
            current_epoch = int(kwargs.get("current_epoch", 0))
            outputs["loss"] = self._model_loss(y, y_mask, qz0_mean, qz0_logvar, pred_samples, current_epoch)
        return outputs


MTAN = mTAN
