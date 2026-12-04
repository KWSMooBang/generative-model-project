from __future__ import annotations

import torch

from .base import Prior


class LearnedPrior(Prior):
    """Wrap a trained network so that methods see the same x_hat interface.

    prediction = "x0"       : the network outputs x_hat directly
    prediction = "velocity" : the network outputs v = (x_hat - x_t) / (1 - t)  (Lecture 06)
    cond                    : optional conditioning (e.g. the observation o for a Diffusion Policy)
    """

    def __init__(self, model: torch.nn.Module, dim: int, prediction: str = "x0", cond=None,
                 dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu"):
        if prediction not in ("x0", "velocity"):
            raise ValueError(f"unknown prediction type {prediction!r}")
        self.model, self.dim, self.prediction, self.cond = model, dim, prediction, cond
        self.dtype, self.device = dtype, torch.device(device)

    def x_hat(self, x_t: torch.Tensor, t: float) -> torch.Tensor:
        tt = torch.full((x_t.shape[0],), t, dtype=x_t.dtype, device=x_t.device)
        out = self.model(x_t, tt) if self.cond is None else self.model(x_t, tt, self.cond)
        return out if self.prediction == "x0" else x_t + (1 - t) * out
